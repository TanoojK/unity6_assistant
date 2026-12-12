"""
Flag Unity 6 legacy API calls in C# code, using rules/api_changes.json.

Use it three ways:
  python Scripts/check_legacy_api.py Player.cs                    # a file or a folder of .cs files
  python Scripts/check_legacy_api.py --jsonl dataset/unity6_pairs.jsonl   # audit the dataset answers
  from check_legacy_api import scan                                # inside the LangGraph validator node

scan(code) returns a list of findings. 'certain' findings are real deprecated calls;
'heuristic' ones depend on the variable name and may be false alarms.
"""
import argparse, json, re, sys
from pathlib import Path

RULES_FILE = Path(__file__).resolve().parent.parent / "rules" / "api_changes.json"


def load_rules(path=RULES_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rules = []
    for r in data["changes"]:
        rules.append({**r, "regex": re.compile(r["pattern"])})
    return rules


_RULES = None
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def _strip_comments(code):
    # keep line numbers: replace block comments with the same number of newlines
    code = _BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), code)
    return "\n".join(line.split("//", 1)[0] for line in code.splitlines())


def scan(code, skip_markdown=False):
    """Return a list of dicts: id, line, old, new, confidence, text."""
    global _RULES
    if _RULES is None:
        _RULES = load_rules()
    findings = []
    for n, line in enumerate(_strip_comments(code).splitlines(), 1):
        if skip_markdown and line.lstrip().startswith(("-", "*", "#", ">")):
            continue
        for r in _RULES:
            if r["regex"].search(line):
                findings.append({"id": r["id"], "line": n, "old": r["old"], "new": r["new"],
                                 "confidence": r["confidence"], "text": line.strip()})
    return findings


def format_findings(findings):
    return "\n".join(f"  line {f['line']:>4} [{f['confidence']}] {f['old']}  ->  {f['new']}\n           {f['text'][:110]}"
                     for f in findings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help=".cs file or folder")
    ap.add_argument("--jsonl", help="audit the answers in a dataset .jsonl file")
    a = ap.parse_args()

    if a.jsonl:
        counts, rows_hit, total = {}, 0, 0
        for line in Path(a.jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            answer = row["response"] if "response" in row else row["messages"][-1]["content"]
            total += 1
            found = scan(answer, skip_markdown=True)
            if found:
                rows_hit += 1
            for f in found:
                counts[f["id"]] = counts.get(f["id"], 0) + 1
        print(f"{a.jsonl}: {rows_hit} of {total} answers contain legacy calls")
        for k, v in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {k:<28}{v}")
        return

    if not a.path:
        ap.error("give a path or --jsonl")
    p = Path(a.path)
    files = [p] if p.is_file() else sorted(p.rglob("*.cs"))
    bad = 0
    for f in files:
        found = scan(f.read_text(encoding="utf-8", errors="ignore"))
        if found:
            print(f"{f}")
            print(format_findings(found))
            bad += any(x["confidence"] == "certain" for x in found)
    print(f"\n{len(files)} files checked, {bad} with certain legacy calls")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
