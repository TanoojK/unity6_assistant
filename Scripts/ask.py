import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompts import SYSTEM_PROMPT  # noqa: E402
from unity_agent import build_graph, run, show, simple_answer  # noqa: E402
from unity_agent.backends import ollama_llm  # noqa: E402
from unity_agent.retrieval import Retriever, ensure_rule_notes, load_vectordb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*", help="leave empty for interactive mode")
    ap.add_argument("--mode", choices=["graph", "rag", "plain"], default="graph")
    ap.add_argument("--model", default="unity-assistant", help="Ollama model name")
    ap.add_argument("--db", default="./unity_rag_db", help="folder of the Chroma index")
    ap.add_argument("--num-ctx", type=int, default=4096, help="context window passed to Ollama")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--strict-docs", action="store_true", help="stop with 'not covered' when no docs match")
    args = ap.parse_args()

    print("Loading embedding model and index ...", end=" ", flush=True)
    db = load_vectordb(args.db)
    if db._collection.count() == 0:
        sys.exit(f"\nThe index in {args.db} is empty. Build it first: python Scripts/5_build_rag.py")
    ensure_rule_notes(db)
    print("ready.")

    llm = ollama_llm(args.model, num_ctx=args.num_ctx)
    retriever = Retriever(db)
    graph = build_graph(llm, retriever, SYSTEM_PROMPT, strict_docs=args.strict_docs,
                        max_retries=args.max_retries) if args.mode == "graph" else None

    def answer(question):
        print()
        if graph:
            show(run(graph, question))
        else:
            state = simple_answer(llm, retriever, SYSTEM_PROMPT, question, use_rag=(args.mode == "rag"))
            if state["footer"]:
                print("\n---\n" + state["footer"])

    if args.question:
        answer(" ".join(args.question))
        return
    print("\nUnity 6 assistant. Type 'quit' to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            answer(q)
            print()


if __name__ == "__main__":
    main()
