"""Checks on generated C#: legacy Unity APIs (rules/api_changes.json) and unbalanced brackets."""
import re
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]          # Scripts/ holds check_legacy_api.py
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from check_legacy_api import scan  # noqa: E402

CODE_BLOCK = re.compile(r"```(?:csharp|cs|c#)?[ \t]*\n(.*?)```", re.S | re.I)


def code_blocks(answer):
    """[(start, end, code)] for every fenced code block in the answer."""
    return [(m.start(1), m.end(1), m.group(1)) for m in CODE_BLOCK.finditer(answer)]


def replace_block(answer, index, new_code):
    start, end, _ = code_blocks(answer)[index]
    return answer[:start] + new_code.rstrip("\n") + "\n" + answer[end:]


# Replace strings and comments with blanks (keeping newlines) before counting brackets.
_SKIP = re.compile(r'//[^\n]*|/\*.*?\*/|@"(?:[^"]|"")*"|\$?"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)


def syntax_issues(code):
    text = _SKIP.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), code)
    closing = {")": "(", "]": "[", "}": "{"}
    stack = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for ch in line:
            if ch in "([{":
                stack.append((ch, line_no))
            elif ch in closing:
                if not stack or stack[-1][0] != closing[ch]:
                    return [{"kind": "syntax", "line": line_no, "message": f"unexpected '{ch}'"}]
                stack.pop()
    if stack:
        ch, line_no = stack[-1]
        return [{"kind": "syntax", "line": line_no, "message": f"'{ch}' is never closed (the script may be cut off)"}]
    return []


# A name like "rb" is only a guess, but if the script declares it as a Rigidbody the rename is certain.
_RB_DECL = re.compile(r"\bRigidbody(?:2D)?\s+(\w+)\s*[;=,){]")
_RB_LOCAL = re.compile(r"\bvar\s+(\w+)\s*=[^;]*?(?:GetComponent|TryGetComponent|AddComponent)\s*<\s*Rigidbody(?:2D)?\s*>")
_RB_CHAIN = re.compile(r"(GetComponent\s*<\s*Rigidbody(?:2D)?\s*>\s*\(\s*\))\.(velocity|drag)\b")
_RB_USE = re.compile(r"\b(\w+)\.(velocity|drag)\b")
_RB_RENAME = {"velocity": "linearVelocity", "drag": "linearDamping"}
_TYPED_IDS = {"rigidbody-velocity", "rigidbody-drag"}


def rigidbody_names(code):
    """Variables the script itself declares as Rigidbody or Rigidbody2D."""
    return set(_RB_DECL.findall(code)) | set(_RB_LOCAL.findall(code))


def _typed_receiver(line, names):
    return bool(_RB_CHAIN.search(line)) or any(m.group(1) in names for m in _RB_USE.finditer(line))


def check(code):
    """Return (blocking, soft). Blocking = must be fixed. Soft = worth a warning only."""
    blocking, soft = [], []
    names = rigidbody_names(code)
    for f in scan(code):
        if f["confidence"] == "certain" or (f["id"] in _TYPED_IDS and _typed_receiver(f["text"], names)):
            blocking.append({"kind": "legacy", **f})
        else:
            soft.append(f"line {f['line']}: possible old API ({f['old']}), prefer {f['new']}")
    blocking += syntax_issues(code)
    return blocking, soft


def check_answer(answer):
    """Check every code block. Returns (blocking, soft); each blocking item has a 'block' index."""
    blocking, soft = [], []
    for i, (_, _, code) in enumerate(code_blocks(answer)):
        b, s = check(code)
        blocking += [{**x, "block": i} for x in b]
        soft += s
    return blocking, soft


_P = r"(?:(?:UnityEngine\.)?(?:GameObject|Object)\.)?"
_MANY = re.compile(_P + r"FindObjectsOfType\s*<([^>]+)>\s*\(\s*\)")
_ONE = re.compile(_P + r"FindObjectOfType\b(?=\s*[<(])")
_ANGULAR = re.compile(r"\.angularDrag\b")


def autofix(code):
    """Deterministic fixes for the 'certain' renames. Returns (new_code, [what changed])."""
    changes = []

    def many(m):
        prefix = "Object." if "." in m.group(0).split("FindObjectsOfType")[0] else ""
        return f"{prefix}FindObjectsByType<{m.group(1)}>(FindObjectsSortMode.None)"

    def one(m):
        return "Object.FindFirstObjectByType" if "." in m.group(0) else "FindFirstObjectByType"

    for name, pattern, repl in (
        ("FindObjectsOfType -> FindObjectsByType", _MANY, many),
        ("FindObjectOfType -> FindFirstObjectByType", _ONE, one),
        ("angularDrag -> angularDamping", _ANGULAR, ".angularDamping"),
    ):
        code, n = pattern.subn(repl, code)
        if n:
            changes.append(f"{name} (x{n})")

    # velocity / drag, only on variables the script declares as Rigidbody (or on GetComponent<Rigidbody>())
    names = rigidbody_names(code)
    counts = {}

    def typed(m):
        if m.group(1) in names:
            counts[m.group(2)] = counts.get(m.group(2), 0) + 1
            return f"{m.group(1)}.{_RB_RENAME[m.group(2)]}"
        return m.group(0)

    def chained(m):
        counts[m.group(2)] = counts.get(m.group(2), 0) + 1
        return f"{m.group(1)}.{_RB_RENAME[m.group(2)]}"

    code = _RB_CHAIN.sub(chained, code)
    code = _RB_USE.sub(typed, code)
    for old, n in counts.items():
        changes.append(f"{old} -> {_RB_RENAME[old]} (x{n})")
    return code, changes