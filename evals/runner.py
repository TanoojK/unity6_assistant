"""Run the eval set through plain, rag and graph, saving every result as one JSON line (resumable)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "evals"))

from scoring import score_item  # noqa: E402
from unity_agent import run, simple_answer  # noqa: E402

PROMPTS_FILE = ROOT / "evals" / "prompts.json"
GROUPS = ("legacy", "pattern", "editor", "uncovered")
MODES = ("plain", "rag", "graph")


def load_items(groups=None, limit=None, path=PROMPTS_FILE):
    items = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    if groups:
        items = [i for i in items if i["group"] in groups]
    return items[:limit] if limit else items


def load_results(out_path):
    p = Path(out_path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_eval(llm, retriever, system_prompt, graph, items, out_path, modes=MODES, log=print):
    """Use a model built with temperature=0. Then 'rag' is exactly the graph's first draft, so it costs nothing extra."""
    done = {(r["id"], r["mode"]) for r in load_results(out_path)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    new = []
    for item in items:
        need = [m for m in modes if (item["id"], m) not in done]
        if not need:
            continue
        log(f"[{item['id']}] {item['prompt'][:70]}")
        state = run(graph, item["prompt"]) if ("graph" in need or "rag" in need) else None
        for mode in need:
            if mode == "plain":
                st = simple_answer(llm, retriever, system_prompt, item["prompt"], use_rag=False)
                answer, final, docs, draft, retries, notes = st["answer"], st["final"], [], None, 0, ""
            elif mode == "rag":
                answer = final = state["draft"]
                docs, draft, retries, notes = state["docs"], None, 0, ""
            else:
                answer, final, docs = state["answer"], state["final"], state["docs"]
                draft, retries, notes = state["draft"], state["retries"], state["footer"]
            rec = {"id": item["id"], "group": item["group"], "mode": mode, "prompt": item["prompt"],
                   "answer": answer, "draft": draft, "retries": retries, "notes": notes,
                   "docs": [d.metadata.get("source", "?") for d in docs],
                   "score": score_item(item, answer, final=final, docs=docs, draft=draft)}
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            new.append(rec)
    return new


def rescore(results, items):
    """Score saved answers again with the current scorer and prompt file. No model needed."""
    by_id = {i["id"]: i for i in items}
    return [{**r, "score": score_item(by_id[r["id"]], r["answer"], final=r["answer"] + "\n" + (r.get("notes") or ""),
                                       docs=r["docs"], draft=r.get("draft"))} for r in results]


def summarize(results):
    """A plain-text table: pass rate and the headline number for each group and mode."""
    lines = [f"{'group':<10}{'mode':<7}{'n':>3}{'pass':>7}   detail"]
    for group in GROUPS:
        for mode in MODES:
            rs = [r for r in results if r["group"] == group and r["mode"] == mode]
            if not rs:
                continue
            passed = sum(r["score"]["pass"] for r in rs)
            if group == "legacy":
                detail = f"old-API issues {sum(r['score']['issues'] for r in rs)}, modern API used {sum(r['score'].get('modern', False) for r in rs)}/{len(rs)}"
                if mode == "graph":
                    detail += f" (first draft had {sum(r['score'].get('draft_issues', 0) for r in rs)})"
            elif group == "pattern":
                detail = f"tips {sum(r['score']['tips'] for r in rs)}"
            elif group == "editor":
                cov = sum(r["score"]["coverage"] for r in rs) / len(rs)
                detail = f"mean coverage {cov:.2f}, forbidden terms {sum(len(r['score']['forbidden']) for r in rs)}"
            else:
                guesses = sum(r["score"]["outcome"] == "confident_guess" for r in rs)
                detail = f"confident guesses {guesses}, grounded {sum(r['score']['outcome'] == 'grounded' for r in rs)}"
            lines.append(f"{group:<10}{mode:<7}{len(rs):>3}{f'{passed}/{len(rs)}':>7}   {detail}")
    return "\n".join(lines)