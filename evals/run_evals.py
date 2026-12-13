import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "evals"))

from prompts import SYSTEM_PROMPT  # noqa: E402
from runner import load_items, load_results, run_eval, summarize  # noqa: E402
from unity_agent import build_graph  # noqa: E402
from unity_agent.backends import ollama_llm  # noqa: E402
from unity_agent.retrieval import Retriever, ensure_rule_notes, load_vectordb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="evals/results.jsonl")
    ap.add_argument("--groups", default="", help="comma list: legacy,pattern,editor,uncovered")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="unity-assistant")
    ap.add_argument("--db", default="./unity_rag_db")
    args = ap.parse_args()

    db = load_vectordb(args.db)
    if db._collection.count() == 0:
        sys.exit(f"The index in {args.db} is empty. Build it first: python Scripts/5_build_rag.py")
    ensure_rule_notes(db)
    llm = ollama_llm(args.model, stream=False, temperature=0, num_predict=800)
    retriever = Retriever(db)
    graph = build_graph(llm, retriever, SYSTEM_PROMPT, log=lambda *_: None)

    items = load_items(groups=[g for g in args.groups.split(",") if g], limit=args.limit or None)
    run_eval(llm, retriever, SYSTEM_PROMPT, graph, items, args.out)
    print("\n" + summarize(load_results(args.out)))


if __name__ == "__main__":
    main()