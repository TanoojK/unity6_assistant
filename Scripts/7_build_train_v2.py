"""Build training set v2: scripts (+ setup steps), Editor steps, "not in the docs", a few error fixes.

python Scripts/7_build_train_v2.py --scripts mistral_finetune.jsonl --docs unity_docs_local --out train_v2.jsonl
Keep the output private: it contains Unity Manual text.
"""
import argparse
import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))

from prompts import SYSTEM_PROMPT  # noqa: E402
from unity_agent.graph import EDITOR_SYSTEM, build_system  # noqa: E402
from unity_agent.retrieval import editor_like  # noqa: E402
from unity_agent.validation import check_answer  # noqa: E402

N_EDITOR, N_UNSURE, N_ERRORS = 300, 40, 80
# same chunking as Scripts/5_build_rag.py, so training docs look like the docs the app retrieves
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, separators=["\n\n", "\n", ".", " "])
VERBS = ("Add", "Adjust", "Apply", "Assign", "Attach", "Bake", "Build", "Change", "Configure", "Connect", "Control",
         "Create", "Customize", "Define", "Delete", "Disable", "Display", "Edit", "Enable", "Export", "Find", "Import",
         "Install", "Make", "Manage", "Modify", "Open", "Optimize", "Preview", "Remove", "Rename", "Save", "Select",
         "Set", "Use", "View")


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def eval_guard():
    """Returns (is_too_close(question), manual pages used as answer keys), so the test stays unseen."""
    data = json.loads((ROOT / "evals" / "prompts.json").read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("prompts") or data.get("items")
    prompts = [norm(i["prompt"]) for i in items]
    pages = {i["source"].rsplit("/", 1)[-1] for i in items if i.get("source")}
    return (lambda q: any(difflib.SequenceMatcher(None, norm(q), p).ratio() > 0.75 for p in prompts)), pages


def row(kind, system, user, assistant):
    return {"type": kind, "system": system, "user": user, "assistant": assistant.strip()}


def doc(source, text):
    return SimpleNamespace(metadata={"source": source}, page_content=text[:1200])


# ---------- Manual pages -> Editor steps ----------
_NEEDS_CONTEXT = re.compile(r"[{};]|</|\bfollowing\b|\bexample\b|\.(cs|uss|uxml)\b|\(\)|#!|chmod|:$", re.I)


def stands_alone(ol, steps):
    """False for tutorial lists: code, files or "the following" that only make sense on the page."""
    return not ol.find(["pre", "ol", "table"]) and not any(_NEEDS_CONTEXT.search(x) for x in steps)


def read_manual(docs_dir):
    pages = []
    for path in sorted(Path(docs_dir).rglob("Manual/**/*.html")):
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        main = soup.find("div", id="content-wrap") or soup.find("article") or soup.find("main")
        if not main:
            continue
        for tag in main(["script", "style", "noscript", "figure", "figcaption", "img"]):
            tag.decompose()
        for tag in main.select("span.tooltiptext, div.breadcrumbs, div.feedback, div.footer"):
            tag.decompose()
        text = re.sub(r"\s+", " ", main.get_text(" ", strip=True))
        if len(text) < 200:
            continue
        tasks = []
        for ol in main.find_all("ol"):
            if ol.find_parent(["ol", "ul"]):
                continue
            head = ol.find_previous(["h1", "h2", "h3"])
            steps = [re.sub(r"\s+([.,:;])", r"\1", re.sub(r"\s+", " ", li.get_text(" ", strip=True)))
                     for li in ol.find_all("li", recursive=False)]
            if head and 3 <= len(steps) <= 10 and sum(map(len, steps)) <= 1500 and stands_alone(ol, steps):
                tasks.append((head.get_text(" ", strip=True), steps))
        pages.append({"name": path.name, "chunks": SPLITTER.split_text(main.get_text("\n", strip=True)), "tasks": tasks})
    return pages


def as_question(heading):
    words = heading.split()
    if len(words) < 3 or words[0] not in VERBS:
        return None
    return f"How do I {words[0].lower()} {' '.join(words[1:])}?"


def other_pages(pages, name, n, rng):
    """Pages from a different area of the Manual (first few letters of the file name differ)."""
    pool = [p for p in pages if p["name"][:4].lower() != name[:4].lower()]
    return [doc("Manual/" + p["name"], rng.choice(p["chunks"])) for p in rng.sample(pool, min(n, len(pool)))]


def squash(text):
    return re.sub(r"\s+", "", text)


def answer_chunks(chunks, steps):
    """The real chunks that hold the steps, or [] when some step is missing or they span too many."""
    keys = [squash(x)[:25] for x in steps]
    picked = [c for c in chunks if any(k in squash(c) for k in keys)]
    joined = squash("".join(picked))
    return picked if len(picked) <= 3 and all(k in joined for k in keys) else []


def editor_rows(pages, too_close, key_pages, rng):
    found, seen = [], set()
    for page in pages:
        if page["name"] in key_pages:
            continue
        for heading, steps in page["tasks"]:
            q = as_question(heading)
            chunks = answer_chunks(page["chunks"], steps)
            if q and chunks and q not in seen and editor_like(q) and not too_close(q):
                seen.add(q)
                found.append((q, steps, page["name"], chunks))
    rng.shuffle(found)
    rows = []
    for q, steps, name, chunks in found[:N_EDITOR]:
        answer = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        docs = [doc("Manual/" + name, c) for c in chunks] + other_pages(pages, name, 6 - len(chunks), rng)
        rng.shuffle(docs)                       # the right chunk is not always first
        rows.append(row("editor", build_system(EDITOR_SYSTEM, docs), q, answer))
    unused = [f[0] for f in found[N_EDITOR:]] or [f[0] for f in found]
    return rows, unused, found


def unsure_rows(pages, questions, found, rng):
    source = {f[0]: f[2] for f in found}
    replies = ("I am not sure. The documentation I have here does not explain how to {task}. "
               "Check the Unity Manual for that topic before changing your project.",
               "The documentation provided does not cover how to {task}, so I am not sure of the steps. "
               "Search the Unity Manual for the exact window or component name.",
               "I could not find steps to {task} in this documentation, and I would rather not guess. "
               "Please verify it in the Unity Manual.")
    rows = []
    for q in rng.sample(questions, min(N_UNSURE, len(questions))):
        docs = other_pages(pages, source[q], 4, rng)
        rows.append(row("unsure", build_system(EDITOR_SYSTEM, docs), q, rng.choice(replies).format(task=q[9:-1])))
    return rows


# ---------- Scripts ----------
def weak_script(answer):
    """Why a script should not be taught, or "". Text checks only: it does not prove the rest compiles."""
    code = code_of(answer)
    if not code:
        return "no code found"
    if re.search(r"async\s+\w+\s+(Update|FixedUpdate|LateUpdate)\s*\(", code):
        return "async Update"
    if re.search(r"\.(FirstOrDefault|Where|Select|ToList|ToArray|OrderBy)\s*[(<]", code) and "System.Linq" not in code:
        return "LINQ without using System.Linq"
    if re.search(r"//\s*(Handle|Trigger|Update|Add|Implement|Use|Your|TODO)\b[^\n]*\n\s*}", code):
        return "empty placeholder"
    if re.search(r"(uses?|using) the new Input System", answer) and "InputSystem" not in code and "InputAction" not in code:
        return "explanation claims Input System"
    if any(x.startswith("Tip") for x in check_answer(answer)[1]):
        return "slow pattern"
    return ""


def close_fence(answer):
    if answer.count("```") % 2 == 0:
        return answer
    head, sep, tail = answer.partition("\n## Why")
    return head.rstrip() + "\n```\n" + sep + tail


def read_scripts(path, too_close):
    out, dropped = [], collections.Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = {x["role"]: x["content"] for x in json.loads(line)["messages"]}
        if too_close(m["user"]):
            dropped["too close to a test question"] += 1
        elif check_answer(m["assistant"])[0]:
            dropped["old API or broken brackets"] += 1
        elif weak_script(m["assistant"]):
            dropped[weak_script(m["assistant"])] += 1
        else:
            out.append((m["user"], close_fence(m["assistant"])))
    print("scripts kept:", len(out), "| dropped:", dict(dropped))
    return out


def code_of(answer):
    m = re.search(r"```(?:csharp|cs|c#)?\s*\n(.*?)```", answer, re.S)
    if m:
        return m.group(1)
    start = re.search(r"^using [\w.]+;", answer, re.M)
    return answer[start.start():answer.rfind("}") + 1] if start else ""


def nice(field):
    name = re.sub(r"^(m_|_)", "", field)
    name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[0-9])(?=[A-Z][a-z])", " ", name)
    return name[:1].upper() + name[1:]


def setup_steps(code):
    """Editor steps read straight from the code, so they cannot disagree with it."""
    classes = re.findall(r"\bclass\s+(\w+)\s*:\s*MonoBehaviour\b", code)
    if len(classes) != 1:                       # skip unclear cases
        return ""
    body = code[re.search(rf"\bclass\s+{classes[0]}\b", code).start():]
    fields = re.findall(r"\[SerializeField[^\]]*\]\s*(?:\[[^\]]*\]\s*)*(?:private\s+)?[\w.<>\[\]]+\s+(\w+)\s*[=;]", body)
    fields += re.findall(r"^\s*(?:\[[^\]]*\]\s*)*public\s+(?!static|const|readonly|event|class)[\w.<>\[\]]+\s+(\w+)\s*(?:=[^;>]*)?;", body, re.M)
    steps = [f"Save the script as `{classes[0]}.cs` in your Assets folder.",
             "Select the GameObject in the Hierarchy.",
             f"In the Inspector, click **Add Component** and choose **{nice(classes[0])}**."]
    for comp in re.findall(r"RequireComponent\s*\(\s*typeof\s*\(\s*(\w+)", code):
        steps.append(f"Unity adds the required **{nice(comp)}** component with it.")
    if fields:
        names = ", ".join(f"**{nice(f)}**" for f in dict.fromkeys(fields))
        steps.append(f"In the Inspector, set these fields: {names}.")
    return "\n\n## Setup in the Unity Editor\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def break_code(code, rng):
    """(broken code, compiler message, explanation) or None. Messages are not checked with a compiler."""
    lines, options = code.split("\n"), []
    if "using System.Collections;\n" in code and re.search(r"\bIEnumerator\b", code):
        options.append((code.replace("using System.Collections;\n", "", 1),
                        "error CS0246: The type or namespace name 'IEnumerator' could not be found",
                        "`IEnumerator` lives in `System.Collections`. Add this line at the top:\n\n`using System.Collections;`"))
    ends = [i for i, l in enumerate(lines) if re.match(r"\s+[\w.]+\s*(=|\().*\);\s*$", l)]
    if ends:
        i = rng.choice(ends)
        options.append(("\n".join(lines[:i] + [lines[i].rstrip()[:-1]] + lines[i + 1:]),
                        "error CS1002: ; expected",
                        f"A semicolon is missing. The line should be:\n\n`{lines[i].strip()}`"))
    for name in re.findall(r"private\s+[\w.<>\[\]]+\s+(\w{5,})\s*[=;]", code):
        uses = [i for i, l in enumerate(lines) if re.search(rf"\b{name}\b", l) and "private" not in l
                and "//" not in l and '"' not in l]
        if uses:
            i, typo = rng.choice(uses), name[:-1]
            bad = re.sub(rf"\b{name}\b", typo, lines[i], count=1)
            options.append(("\n".join(lines[:i] + [bad] + lines[i + 1:]),
                            f"error CS0103: The name '{typo}' does not exist in the current context",
                            f"`{typo}` is a typo for the field `{name}`. The line should be:\n\n`{lines[i].strip()}`"))
            break
    return rng.choice(options) if options else None


def script_rows(scripts, rng):
    rows = [row("script", SYSTEM_PROMPT, user, answer + setup_steps(code_of(answer))) for user, answer in scripts]
    errors = []
    for _, answer in rng.sample(scripts, len(scripts)):
        code = code_of(answer)
        broken = break_code(code, rng) if 0 < len(code) < 3500 else None
        if broken:
            bad, message, fix = broken
            errors.append(row("error", SYSTEM_PROMPT, f"Fix this compile error.\n{message}\n\n```csharp\n{bad}\n```", fix))
        if len(errors) == N_ERRORS:
            break
    return rows + errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", default="train_v3.jsonl")
    args = ap.parse_args()
    rng = random.Random(42)
    too_close, key_pages = eval_guard()

    pages = read_manual(args.docs)
    assert pages, f"No Manual pages found under {args.docs}"
    editor, unused, found = editor_rows(pages, too_close, key_pages, rng)
    rows = editor + unsure_rows(pages, unused, found, rng) + script_rows(read_scripts(args.scripts, too_close), rng)
    rng.shuffle(rows)

    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = collections.Counter(r["type"] for r in rows)
    setup = sum("## Setup in the Unity Editor" in r["assistant"] for r in rows)
    print("rows:", len(rows), dict(counts), "| scripts with setup steps:", setup)

    sample = ["# Check these before training\n"]
    for kind, n in (("editor", 30), ("script", 5), ("unsure", 5), ("error", 5)):
        for i, r in enumerate([r for r in rows if r["type"] == kind][:n], 1):
            sample.append(f"## {kind} {i}\n**Q:** {r['user']}\n\n{r['assistant']}\n")
    out.with_name("samples_to_check.md").write_text("\n".join(sample), encoding="utf-8")


if __name__ == "__main__":
    main()