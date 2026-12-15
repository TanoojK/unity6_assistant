"""Retrieval over the Chroma index: dedupe, relevance gate, identifier check, API-change notes first."""
import json
import re
from pathlib import Path

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RULE_PREFIX = "UnityAPIChanges/"
RULES_FILE = Path(__file__).resolve().parents[2] / "rules" / "api_changes.json"

_ID_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]\w*\.[A-Za-z]\w*)\b")


def _norm(text):
    return re.sub(r"[\W_]+", "", text.lower())          # "Rigidbody 2D" and "Rigidbody2D" compare equal


def identifiers(question):
    """API-style names in the question: NavMesh, FindObjectOfType, Rigidbody.velocity ..."""
    ids = set()
    for tok in _ID_RE.findall(question):
        for part in tok.split("."):
            if len(part) >= 4:
                ids.add(_norm(part))
    return ids


# "How do I ...?" questions without code words are about the editor. Manual pages answer those better than
# ScriptReference pages, so Manual and package pages get a small boost.
_HOWTO = re.compile(r"^\s*(how|where|what|why|which)\b", re.I)
_CODEY = re.compile(r"\b(script|code|class|method|function|c#|write|implement|api|property|field)\b", re.I)
MANUAL_BOOST = 0.04


def editor_like(question):
    return bool(_HOWTO.match(question)) and not _CODEY.search(question)


def _load_package_topics(path=None):
    try:
        data = json.loads(Path(path or RULES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {_norm(k): [_norm(a) for a in v] for k, v in data.get("package_topics", {}).items()}


def load_vectordb(path, device="cpu"):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,                           # must match the model used to build the index
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(persist_directory=str(path), embedding_function=embeddings)


def ensure_rule_notes(db, rules_path=None):
    """Add the Unity 6 API-change notes to the index. Safe to run every time."""
    data = json.loads(Path(rules_path or RULES_FILE).read_text(encoding="utf-8"))
    texts, metas, ids = [], [], []
    for r in data["changes"]:
        texts.append(f"Question: What replaced {r['old']} in Unity 6? Is it deprecated or obsolete?\n"
                     f"Answer: Yes, {r['old']} is obsolete since Unity {r['since']}. Use {r['new']} instead.\n"
                     f"Why: {r['why']}\nOld code: {r['old_example']}\nNew code: {r['new_example']}")
        metas.append({"source": f"{RULE_PREFIX}{r['id']}", "chunk": 0})
        ids.append(f"api_rule_{r['id']}")
    for r in data["not_deprecated"]:
        texts.append(f"Question: Is {r['api']} deprecated, obsolete or removed in Unity 6?\nAnswer: No. {r['why']}")
        metas.append({"source": f"{RULE_PREFIX}ok-{r['id']}", "chunk": 0})
        ids.append(f"api_ok_{r['id']}")
    db._collection.delete(ids=ids)                        # so rerunning does not create duplicates
    db.add_texts(texts=texts, metadatas=metas, ids=ids)
    return len(ids)


class Retriever:
    def __init__(self, db, min_sim=0.70, margin=0.10, max_per_page=2, max_rules=2, manual_boost=MANUAL_BOOST, rules_path=None):
        self.db = db
        self.manual_boost = manual_boost                  # set to 0 to switch the how-to preference off
        self.package_topics = _load_package_topics(rules_path)
        self.min_sim, self.margin = min_sim, margin
        self.max_per_page, self.max_rules = max_per_page, max_rules
        meta = getattr(db._collection, "metadata", None) or {}
        self.space = meta.get("hnsw:space", "l2")

    def _sim(self, dist):
        # Chroma's default "l2" space returns SQUARED L2 distance. For normalized embeddings, cosine = 1 - d/2.
        return 1 - dist / 2 if self.space == "l2" else 1 - dist

    def retrieve(self, question, k=4, fetch=24, verbose=False):
        hits = [(d, self._sim(dist)) for d, dist in self.db.similarity_search_with_score(question, k=fetch)]
        if not hits:
            return []
        if editor_like(question):
            hits = [(d, s + self.manual_boost if d.metadata.get("source", "").startswith(("Manual/", "http")) else s)
                    for d, s in hits]
            hits.sort(key=lambda x: -x[1])
        best = max(s for _, s in hits)
        if verbose:
            print(f"  best similarity {best:.3f} (needs >= {self.min_sim}), keeping chunks >= {best - self.margin:.3f}")
        if best < self.min_sim:
            return []                                     # the docs do not seem to cover this question

        rules, others, seen, per_page = [], [], set(), {}
        for d, s in hits:                                 # best match first
            if s < best - self.margin:
                continue
            src = d.metadata.get("source", "?")
            key = d.page_content.strip()[:200]
            if key in seen:                               # the same chunk indexed twice
                continue
            seen.add(key)
            d.metadata["sim"] = round(float(s), 3)
            if src.startswith(RULE_PREFIX):
                if len(rules) < self.max_rules:
                    rules.append(d)
                continue
            if per_page.get(src, 0) >= self.max_per_page:
                continue
            per_page[src] = per_page.get(src, 0) + 1
            others.append(d)

        docs = (rules + others)[:k]                       # API-change notes go first

        # a package feature (Timeline, Addressables ...) must show up in a retrieved source name
        q_norm = _norm(question)
        asked = [t for t in self.package_topics if t in q_norm]
        if docs and asked:
            sources = _norm(" ".join(d.metadata.get("source", "") for d in docs))
            if not any(a in sources for t in asked for a in self.package_topics[t]):
                if verbose:
                    print(f"  question names {asked} but no retrieved source mentions it -> treating as not covered")
                return []

        ids = identifiers(question)
        if docs and ids:
            text = _norm(" ".join(d.metadata.get("source", "") + " " + d.page_content for d in docs))
            specific = max(ids, key=len)                  # the most specific name, e.g. NavMeshSurface over NavMesh
            if specific not in text:
                if verbose:
                    print(f"  '{specific}' does not appear in the retrieved text -> treating as not covered")
                return []
        return docs