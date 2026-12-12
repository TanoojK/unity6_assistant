import argparse
from collections import Counter
from pathlib import Path

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

TOPICS = ["BlendTree", "Animator", "AnimationClip", "Cinemachine", "InputSystem",
          "Awaitable", "Rigidbody", "NavMesh", "Timeline", "FindFirstObjectByType"]

TESTS = [
    ("How do I set up a 2D blend tree for character movement in Unity 6?", ["BlendTree"]),
    ("What are the blend types available in an Animator blend tree?", ["BlendTree"]),
    ("How do I use Awaitable.NextFrameAsync in Unity 6?", ["Awaitable"]),
    ("What replaced Rigidbody.velocity in Unity 6?", ["linearVelocity", "Rigidbody"]),
    ("What replaces FindObjectOfType in Unity 6?", ["FindFirstObjectByType", "FindAnyObjectByType"]),
    ("How do I create an Animator Controller and add states?", ["AnimatorController", "class-AnimatorController", "Animator"]),
    ("How do I read input with the Input System package?", ["InputSystem", "Input"]),
    ("How do I bake a NavMesh at runtime?", ["NavMesh"]),
]

def coverage(db, docs):
    import chromadb
    client = chromadb.PersistentClient(path=db)
    cols = client.list_collections()
    if not cols:
        print(f"No collection found in {db}")
        return
    name = cols[0] if isinstance(cols[0], str) else cols[0].name
    col = client.get_collection(name)
    metas = col.get(include=["metadatas"])["metadatas"]
    sources = [m.get("source", "") for m in metas]
    print(f"Collection '{name}': {len(sources)} chunks, {len(set(sources))} distinct sources")

    kinds = Counter(s.split("/")[0].split(":")[0] for s in sources)
    for k, v in kinds.most_common():
        print(f"  {k:<16}{v} chunks")

    docs_path = Path(docs)
    on_disk = [p.name for p in docs_path.rglob("*.html")] if docs_path.exists() else None
    if on_disk is None:
        print(f"\n(docs folder {docs} not found, skipping the on-disk comparison)")

    print(f"\n{'topic':<24}{'indexed pages':>14}{'chunks':>9}{'on disk':>9}")
    for t in TOPICS:
        key = t.lower()
        hit_sources = {s for s in sources if key in s.lower()}
        chunks = sum(1 for s in sources if key in s.lower())
        disk = "n/a" if on_disk is None else str(sum(1 for n in on_disk if key in n.lower()))
        flag = "  <-- MISSING" if not hit_sources else ""
        print(f"{t:<24}{len(hit_sources):>14}{chunks:>9}{disk:>9}{flag}")
    print("\nIf 'on disk' > 0 but 'indexed pages' is 0, the page was dropped by the build script.")
    print("If both are 0, the page is not in your docs download.")


def retrieval(db, k):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"},
                                encode_kwargs={"normalize_embeddings": True})
    vdb = Chroma(persist_directory=db, embedding_function=emb)
    hits = 0
    for q, expected in TESTS:
        results = vdb.similarity_search(q, k=k)
        srcs = [r.metadata.get("source", "?") for r in results]
        rank = next((i + 1 for i, s in enumerate(srcs)
                     if any(e.lower() in s.lower() for e in expected)), None)
        hits += rank is not None
        print(f"\n[{'HIT ' if rank else 'MISS'}] {q}")
        print(f"       expected one of {expected}" + (f", first match at rank {rank}" if rank else ""))
        for i, s in enumerate(srcs, 1):
            print(f"       {i}. {s}")
    print(f"\nRetrieval hit rate at k={k}: {hits}/{len(TESTS)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./unity_rag_db")
    ap.add_argument("--docs", default="./unity_docs_local")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--no-embed", action="store_true", help="coverage only, skip the retrieval tests")
    a = ap.parse_args()
    print("=== A. Coverage ===")
    coverage(a.db, a.docs)
    if not a.no_embed:
        print("\n=== B. Retrieval ===")
        retrieval(a.db, a.k)

if __name__ == "__main__":
    main()