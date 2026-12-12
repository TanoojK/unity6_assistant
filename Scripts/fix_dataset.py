import argparse, json, re, shutil
from pathlib import Path

FILES = {
    "pairs": Path("./dataset/unity6_pairs.jsonl"),        # fields: instruction, response
    "chat":  Path("./dataset/unity6_pairs_finetuned.jsonl"),  # field: messages[]
}

PREFIX = r"(?:(?:UnityEngine\.)?(?:GameObject|Object)\.)?"
ONE  = re.compile(PREFIX + r"FindObjectOfType\b(?=\s*[<(])")
MANY_GENERIC = re.compile(PREFIX + r"FindObjectsOfType\s*<([^>]+)>\s*\(\s*\)")
MANY_OTHER   = re.compile(PREFIX + r"FindObjectsOfType\b(?=\s*[<(])")
BARE = re.compile(r"Find(?:Object|Objects)OfType")


def fix_text(text):
    manual = []

    def one(m):
        return "Object.FindFirstObjectByType" if "." in m.group(0) else "FindFirstObjectByType"

    def many(m):
        return ("Object.FindObjectsByType" if "." in m.group(0) else "FindObjectsByType") \
               + f"<{m.group(1)}>(FindObjectsSortMode.None)"

    text = MANY_GENERIC.sub(many, text)
    text = ONE.sub(one, text)
    for m in MANY_OTHER.finditer(text):  # left over: has arguments or non-generic form
        manual.append(text[max(0, m.start() - 20): m.end() + 40].replace("\n", " "))
    return text, manual


def answer_of(row):
    if "response" in row:
        return row["response"]
    return row["messages"][-1]["content"]


def set_answer(row, value):
    if "response" in row:
        row["response"] = value
    else:
        row["messages"][-1]["content"] = value


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--report", action="store_true")
    g.add_argument("--fix", action="store_true")
    args = ap.parse_args()

    for name, path in FILES.items():
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        changed = bare_left = 0
        manual_all = []
        for i, row in enumerate(rows):
            old = answer_of(row)
            new, manual = fix_text(old)
            if new != old:
                changed += 1
                set_answer(row, new)
            if BARE.search(new):
                bare_left += 1
            manual_all += [(i, s) for s in manual]
        print(f"\n{path}: {len(rows)} rows")
        print(f"  rows with call syntax fixed : {changed}")
        print(f"  rows still mentioning the old names (explanations) : {bare_left}")
        print(f"  needs manual review         : {len(manual_all)}")
        for i, s in manual_all[:10]:
            print(f"    row {i}: ...{s}...")
        if args.fix:
            shutil.copy(path, path.with_suffix(".jsonl.bak"))
            with path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  wrote {path} (backup: {path.with_suffix('.jsonl.bak').name})")


if __name__ == "__main__":
    main()