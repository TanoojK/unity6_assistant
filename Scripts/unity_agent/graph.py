import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .retrieval import RULE_PREFIX, editor_like
from .validation import autofix, check_answer, code_blocks, replace_block

GROUNDED = (
    "Use the Unity documentation below as the source of truth for API names and editor steps. "
    "If it conflicts with what you remember, trust the documentation. "
    "Do not invent class names, components or menu items. If something is not covered, say you are not sure."
)
NO_DOCS = (
    "No matching Unity documentation was found for this question. Write the answer from your own knowledge, "
    "use only APIs you are sure exist in Unity 6, and say clearly which parts you are unsure about."
)
EDITOR_SYSTEM = (
    "You are a Unity 6 expert helping a developer use the Unity Editor. Answer with short numbered steps. "
    "Use the exact menu paths, window names, component names and field names from the documentation below. "
    "Do not write C# code unless the question asks for a script. "
    "If the documentation does not cover something, say you are not sure instead of guessing."
)
NOT_COVERED_REPLY = (
    "I could not find this in the Unity documentation I have indexed, so I will not guess. "
    "Try the Unity Manual (docs.unity3d.com), or rephrase the question with the exact API or window name."
)
DOCS_URL = "https://docs.unity3d.com/6000.3/Documentation/"
RULES_FILE = Path(__file__).resolve().parents[2] / "rules" / "api_changes.json"


def rules_reminder(rules_path=None):
    """Unity 6 renames and coding rules, placed last in the prompt so a long docs context cannot bury them.
    Only used for coding questions: it is left out when the question is about the editor."""
    try:
        data = json.loads(Path(rules_path or RULES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    parts = []
    renames = [f"- {c['old']} is obsolete. Use {c['new']}." for c in data.get("changes", [])]
    if renames:
        parts.append("Unity 6 renames. Always use the new names in the code you write:\n" + "\n".join(renames))
    rules = [f"- {p['reminder']}" for p in data.get("patterns", []) if p.get("reminder")]
    if rules:
        parts.append("Unity coding rules to follow:\n" + "\n".join(rules))
    return "\n\n".join(parts)


rename_reminder = rules_reminder          # the old name, kept so existing code still works


class State(TypedDict, total=False):
    question: str
    docs: list
    draft: str          # the first answer from the model
    answer: str         # the current answer (after any fixes)
    issues: list        # problems that must be fixed
    soft: list          # warnings only
    notes: list         # things to tell the user at the end
    retries: int
    final: str
    footer: str
    code_changed: bool


def build_system(system_prompt, docs, reminder=""):
    if not docs:
        text = f"{system_prompt}\n\n{NO_DOCS}"
    else:
        chunks = "\n\n---\n\n".join(f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs)
        text = f"{system_prompt}\n\n{GROUNDED}\n\nUnity documentation:\n{chunks}"
    return f"{text}\n\n{reminder}" if reminder else text


def source_links(docs):
    seen, out = set(), []
    for d in docs:
        src = d.metadata.get("source", "")
        if src.startswith(RULE_PREFIX):
            label = "Unity 6 API change notes (rules/api_changes.json)"
        elif src.startswith(("Manual/", "ScriptReference/")):
            label = DOCS_URL + src
        else:
            label = src
        if label and label not in seen:
            seen.add(label)
            out.append(label)
    return out


def _issue_text(issue):
    if issue["kind"] == "legacy":
        return f"line {issue['line']}: `{issue['text'][:80]}` uses {issue['old']}. Use {issue['new']}."
    return f"line {issue['line']}: {issue['message']}."


def build_graph(llm, retriever, system_prompt, strict_docs=False, max_retries=2, k=4, log=print, reminder=None,
                editor_prompt=None):
    """llm(system, user) -> text. strict_docs=True stops with 'not covered' when nothing relevant is found.
    reminder: text added last in the prompt. None = the rename list from rules/api_changes.json, "" = none."""
    reminder = rules_reminder() if reminder is None else reminder
    editor_prompt = EDITOR_SYSTEM if editor_prompt is None else editor_prompt      # "" = use system_prompt for everything

    def retrieve_node(state):
        log("[retrieve] searching the docs ...")
        docs = retriever.retrieve(state["question"], k=k)
        log(f"[retrieve] {len(docs)} chunks" if docs else "[retrieve] nothing relevant found")
        return {"docs": docs, "retries": 0, "issues": [], "soft": [], "notes": []}

    def after_retrieve(state):
        return "generate" if state["docs"] or not strict_docs else "not_covered"

    def not_covered_node(state):
        return {"final": NOT_COVERED_REPLY, "footer": "", "answer": NOT_COVERED_REPLY, "code_changed": False}

    def generate_node(state):
        log("[generate] writing the answer ...")
        editing = editor_like(state["question"])
        text = llm(build_system(editor_prompt if (editing and editor_prompt) else system_prompt,
                                state["docs"], "" if editing else reminder), state["question"])
        notes = list(state["notes"])
        if not state["docs"]:
            notes.append("No matching Unity documentation was found, so this answer comes from the model's own knowledge.")
        return {"draft": text, "answer": text, "notes": notes}

    def validate_node(state):
        blocking, soft = check_answer(state["answer"])
        log(f"[validate] {len(blocking)} problems, {len(soft)} warnings" if (blocking or soft) else "[validate] clean")
        return {"issues": blocking, "soft": soft}

    def after_validate(state):
        if state["issues"] and state["retries"] < max_retries:
            return "repair"
        return "finish"

    def repair_node(state):
        answer, notes = state["answer"], list(state["notes"])
        # 1) deterministic fixes for known renames, no model call
        for i, (_, _, code) in enumerate(code_blocks(answer)):
            fixed, changes = autofix(code)
            if changes:
                answer = replace_block(answer, i, fixed)
                notes.append("Auto-fixed: " + ", ".join(changes))
        blocking, _ = check_answer(answer)
        if blocking:
            # 2) ask the model to fix what is left, one block at a time
            block = blocking[0]["block"]
            code = code_blocks(answer)[block][2]
            problems = "\n".join(f"- {_issue_text(x)}" for x in blocking if x["block"] == block)
            log(f"[repair] asking the model to fix {len(problems.splitlines())} problem(s) ...")
            reply = llm(
                system_prompt,
                "This Unity 6 script has problems. Fix only these problems and change nothing else.\n\n"
                f"Problems:\n{problems}\n\nScript:\n```csharp\n{code}```\n\n"
                "Return the full corrected script in one ```csharp block and nothing else.",
            )
            new_blocks = code_blocks(reply)
            if new_blocks:
                answer = replace_block(answer, block, new_blocks[0][2])
            else:
                notes.append("The repair attempt did not return a script, so the original was kept.")
        else:
            log("[repair] fixed without calling the model")
        return {"answer": answer, "notes": notes, "retries": state["retries"] + 1}

    def finish_node(state):
        notes = list(state["notes"])
        if state["issues"]:
            notes.append("Problems that could not be fixed automatically: "
                         + "; ".join(_issue_text(x) for x in state["issues"][:3]))
        notes += state["soft"]
        parts = []
        if notes:
            parts.append("Notes:\n" + "\n".join(f"- {n}" for n in notes))
        links = source_links(state["docs"])
        if links:
            parts.append("Sources:\n" + "\n".join(f"- {s}" for s in links))
        footer = "\n\n".join(parts)
        answer = state["answer"]
        return {
            "final": answer + (f"\n\n---\n{footer}" if footer else ""),
            "footer": footer,
            "code_changed": answer != state["draft"],
        }

    g = StateGraph(State)
    g.add_node("retrieve", retrieve_node)
    g.add_node("not_covered", not_covered_node)
    g.add_node("generate", generate_node)
    g.add_node("validate", validate_node)
    g.add_node("repair", repair_node)
    g.add_node("finish", finish_node)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "not_covered": "not_covered"})
    g.add_edge("generate", "validate")
    g.add_conditional_edges("validate", after_validate, {"repair": "repair", "finish": "finish"})
    g.add_edge("repair", "validate")
    g.add_edge("finish", END)
    g.add_edge("not_covered", END)
    return g.compile()


def run(graph, question):
    return graph.invoke({"question": question})


def show(state, streamed=True):
    """Print the result. If the model streamed its draft already, print only what the checks added."""
    if not streamed:
        print(state["final"])
        return
    if state.get("code_changed"):
        print("\n=== Corrected script (the checks changed the draft above) ===")
        for _, _, code in code_blocks(state["answer"]):
            print("```csharp\n" + code.rstrip("\n") + "\n```")
    if state.get("footer"):
        print("\n---\n" + state["footer"])


def simple_answer(llm, retriever, system_prompt, question, use_rag=True, k=4, reminder=None, editor_prompt=None):
    """No graph: optional retrieval, one model call. Useful as a baseline in the evals.
    With use_rag=True the prompt is identical to the graph's first draft (same docs, same reminder)."""
    reminder = rules_reminder() if reminder is None else reminder
    docs = retriever.retrieve(question, k=k) if use_rag else []
    editor_prompt = EDITOR_SYSTEM if editor_prompt is None else editor_prompt
    editing = editor_like(question)
    system = (build_system(editor_prompt if (editing and editor_prompt) else system_prompt, docs, "" if editing else reminder)
              if use_rag else system_prompt)
    text = llm(system, question)
    links = source_links(docs)
    footer = ("Sources:\n" + "\n".join(f"- {s}" for s in links)) if links else ""
    return {"question": question, "docs": docs, "answer": text, "footer": footer,
            "final": text + (f"\n\n---\n{footer}" if footer else ""), "code_changed": False}