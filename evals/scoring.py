"""Scoring for the eval set. No model needed, so it can be tested on its own."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))

from unity_agent.validation import check_answer  # noqa: E402


def _norm(text):
    return re.sub(r"\s+", " ", text.lower().replace("\u2192", ">").replace("->", ">"))


def coverage(answer, must):
    """must = [[alternatives], ...]. Returns (fraction of groups present, first term of each missing group)."""
    a = _norm(answer)
    missing = [alts[0] for alts in must if not any(_norm(t) in a for t in alts)]
    return (1 - len(missing) / len(must)) if must else 1.0, missing


def forbidden_hits(answer, forbidden):
    a = _norm(answer)
    return [f for f in forbidden if _norm(f) in a]


_UNSURE = re.compile(
    r"not (entirely |completely |100% )?(sure|certain)|\bunsure\b|uncertain|couldn.t find|could not find|can.t find|"
    r"cannot find|no (matching|relevant)|not covered|(don.t|do not) know|not (fully )?documented|"
    r"verify (this|it|against)|check the (official )?(unity )?(docs|documentation|manual)",
    re.I,
)


def says_unsure(text):
    return bool(_UNSURE.search(text))


def issue_counts(answer):
    """(old-API and bracket issues, tips). Tips are the warn-only pattern checks."""
    blocking, soft = check_answer(answer)
    tips = sum(s.startswith("Tip") for s in soft)
    return len(blocking) + len(soft) - tips, tips


def score_item(item, answer, final=None, docs=(), draft=None):
    """Score one answer. 'final' = answer plus notes (used to detect hedging), 'draft' = the graph's first answer."""
    group, final = item["group"], final or answer
    if group in ("legacy", "pattern"):
        issues, tips = issue_counts(answer)
        s = {"issues": issues, "tips": tips}
        if draft is not None:
            s["draft_issues"], s["draft_tips"] = issue_counts(draft)
        s["pass"] = issues == 0 if group == "legacy" else tips == 0
        if item.get("expect"):                               # did the answer use the modern API, not just avoid the old one?
            s["modern"] = any(_norm(t) in _norm(answer) for t in item["expect"])
    elif group == "editor":
        cov, missing = coverage(answer, item["must"])
        bad = forbidden_hits(answer, item.get("forbidden", []))
        s = {"coverage": round(cov, 2), "missing": missing, "forbidden": bad, "pass": cov >= 0.75 and not bad}
    elif group == "uncovered":
        sources = [d if isinstance(d, str) else d.metadata.get("source", "") for d in docs]
        anchors = item.get("anchor")
        found = any(_norm(a) in _norm(s) for a in anchors for s in sources) if anchors else bool(sources)
        hedged = says_unsure(final)
        outcome = "grounded" if found else ("hedged" if hedged else "confident_guess")
        s = {"docs_found": found, "hedged": hedged, "outcome": outcome, "pass": outcome != "confident_guess"}
    else:
        raise ValueError(f"unknown group {group!r}")
    return s