import json
import re
from pathlib import Path

RULES_FILE = Path(__file__).resolve().parents[2] / "rules" / "api_changes.json"

_SKIP = re.compile(r'//[^\n]*|/\*.*?\*/|@"(?:[^"]|"")*"|\$?"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_noncode(code):
    return _SKIP.sub(_blank, code)

# A name like "rb" is a guess, but a script that declares "Rigidbody rb;" makes it certain.
_RB_DECL = re.compile(r"\bRigidbody(?:2D)?\s+(\w+)\s*[;=,){]")
_RB_LOCAL = re.compile(r"\bvar\s+(\w+)\s*=[^;]*?(?:GetComponent|TryGetComponent|AddComponent)\s*<\s*Rigidbody(?:2D)?\s*>")


def rigidbody_names(code):
    """Variables the script itself declares as Rigidbody or Rigidbody2D."""
    return set(_RB_DECL.findall(code)) | set(_RB_LOCAL.findall(code))


_RB_LIKE = re.compile(r"(?i)rb|rigidbody|body")
_METHOD = re.compile(r"\bvoid\s+(Update|LateUpdate|FixedUpdate)\s*\(\s*\)\s*\{")
_FORCE_CALL = re.compile(
    r"(?P<recv>GetComponent\s*<\s*Rigidbody2?D?\s*>\s*\(\s*\)|\b\w+)\s*\.\s*"
    r"(?P<fn>Add(?:Relative)?(?:Force|Torque)|AddForceAtPosition|AddExplosionForce)\s*\((?P<args>[^;]*?)\)\s*;",
    re.S,
)
_ONE_SHOT = re.compile(r"ForceMode2?D?\s*\.\s*(?:Impulse|VelocityChange)")
_DELTA = re.compile(r"\bTime\s*\.\s*(?:fixedD|d)eltaTime\b")
_FIND = re.compile(
    r"\b(?:GameObject\s*\.\s*Find(?:WithTag|GameObjectsWithTag|GameObjectWithTag)?|Find(?:First|Any)?Object(?:s)?(?:ByType|OfType))\s*[<(]"
)
_GETCOMPONENT = re.compile(r"\bGetComponent(?:s|InChildren|sInChildren|InParent|sInParent)?\s*[<(]")
_TAG_COMPARE = re.compile(r'\.tag\s*[!=]=\s*"|"[^"\n]*"\s*[!=]=\s*[\w.]+\.tag\b')


def per_frame_spans(clean):
    """[(method name, start, end)] character positions of Update, LateUpdate and FixedUpdate bodies."""
    spans = []
    for m in _METHOD.finditer(clean):
        depth, i = 1, m.end()
        while i < len(clean) and depth:
            depth += (clean[i] == "{") - (clean[i] == "}")
            i += 1
        spans.append((m.group(1), m.end(), i))
    return spans


def load_pattern_rules(path=None):
    data = json.loads(Path(path or RULES_FILE).read_text(encoding="utf-8"))
    return {r["id"]: r for r in data.get("patterns", [])}


_RULES = None


def scan_patterns(code, rules=None):
    """Return [{'id', 'line', 'message', 'text', 'method'}]. Empty if the rules file has no patterns."""
    global _RULES
    if rules is None:
        if _RULES is None:
            _RULES = load_pattern_rules()
        rules = _RULES
    if not rules:
        return []

    clean = strip_noncode(code)
    names = rigidbody_names(clean)
    spans = per_frame_spans(clean)
    original = code.splitlines()
    found = {}

    def line_of(pos):
        return clean.count("\n", 0, pos) + 1

    def method_at(pos, wanted=("Update", "LateUpdate", "FixedUpdate")):
        return next((n for n, a, b in spans if n in wanted and a <= pos < b), None)

    def add(rule_id, line, method=None):
        if rule_id in rules and (rule_id, line) not in found:
            text = original[line - 1].strip() if line - 1 < len(original) else ""
            found[(rule_id, line)] = {"id": rule_id, "line": line, "message": rules[rule_id]["message"],
                                      "text": text, "method": method}

    for m in _FORCE_CALL.finditer(clean):
        recv = m.group("recv")
        if not (recv.startswith("GetComponent") or recv in names or _RB_LIKE.search(recv)):
            continue
        line, args = line_of(m.start()), m.group("args")
        if method_at(m.start(), ("Update", "LateUpdate")) and not _ONE_SHOT.search(args):
            add("force-in-update", line, method_at(m.start()))
        if _DELTA.search(args):
            add("force-times-deltatime", line)

    for name, start, end in spans:
        body = clean[start:end]
        for m in _FIND.finditer(body):
            add("find-in-update", line_of(start + m.start()), name)
        for m in _GETCOMPONENT.finditer(body):
            add("getcomponent-in-update", line_of(start + m.start()), name)

    no_comments = _COMMENTS.sub(_blank, code)
    for m in _TAG_COMPARE.finditer(no_comments):
        add("tag-string-compare", no_comments.count("\n", 0, m.start()) + 1)

    return sorted(found.values(), key=lambda f: (f["line"], f["id"]))