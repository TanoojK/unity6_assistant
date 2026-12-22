"""Tests for the eval set and scorer, using a fake deterministic model.

  python tests/test_evals.py          (or: pytest tests)
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "tests"))

from runner import load_items, load_results, rescore, run_eval, summarize  # noqa: E402
from scoring import coverage, forbidden_hits, issue_counts, says_unsure, score_item  # noqa: E402
from test_agent import Doc, FakeRetriever, code  # noqa: E402
from unity_agent import build_graph, simple_answer  # noqa: E402

OLD = code("public class A : MonoBehaviour { void Start() { var p = FindObjectOfType<Player>(); } }")


class DeterministicLLM:
    """Same input, same output, like greedy decoding. Picks a reply by what the question asks."""
    def __init__(self):
        self.calls = 0

    def __call__(self, system, user):
        self.calls += 1
        if "blend tree" in user.lower():
            return "Open the Animator, add a Blend Tree, choose a Blend Type, then use Add Motion Field and set the parameter."
        if "navmesh" in user.lower():
            return "Add a NavMeshSurface and press Bake."
        return OLD


def test_prompt_file_is_well_formed():
    items = load_items()
    assert len(items) == 40 and len({i["id"] for i in items}) == 40
    assert dict(Counter(i["group"] for i in items)) == {"legacy": 12, "pattern": 8, "editor": 12, "uncovered": 8}
    for i in items:
        assert i["prompt"].strip()
        if i["group"] == "editor":
            assert i["must"] and all(isinstance(g, list) and g for g in i["must"])
        else:
            assert "must" not in i
        if i["group"] == "legacy":
            assert i["expect"] and all(isinstance(t, str) for t in i["expect"])


def test_scoring_helpers():
    cov, missing = coverage("Add a Blend Tree and Add Motion Field.", [["Blend Tree"], ["Add Motion Field"], ["parameter"]])
    assert round(cov, 2) == 0.67 and missing == ["parameter"]
    assert coverage("Window \u2192 Animation", [["window > animation"]])[0] == 1.0
    assert forbidden_hits("Use File > Build Settings.", ["file > build settings"]) == ["file > build settings"]
    assert says_unsure("I'm not sure about this part") and says_unsure("I couldn\u2019t find this") and not says_unsure("Press Bake.")
    assert issue_counts(OLD) == (1, 0)


def test_group_scores():
    legacy = {"group": "legacy"}
    assert score_item(legacy, OLD)["pass"] is False
    assert score_item(legacy, OLD, draft=OLD)["draft_issues"] == 1
    modern = {"group": "legacy", "expect": ["linearVelocity"]}
    assert score_item(modern, code("Rigidbody rb; void F() { rb.linearVelocity = v; }"))["modern"] is True
    assert score_item(modern, code("void F() { transform.position += v; }"))["modern"] is False, "avoiding the old API is not the same as using the new one"
    old_api = score_item(modern, code("Rigidbody rb; void F() { rb.velocity = v; }"))
    assert old_api["modern"] is False and old_api["pass"] is False
    editor = {"group": "editor", "must": [["Blend Tree"], ["Add Motion Field"]], "forbidden": ["BlendTree component"]}
    assert score_item(editor, "Blend Tree, then Add Motion Field")["pass"] is True
    assert score_item(editor, "Blend Tree and the BlendTree component")["pass"] is False
    unc = {"group": "uncovered"}
    assert score_item(unc, "Press Bake.")["outcome"] == "confident_guess"
    assert score_item(unc, "I am not sure how this works.")["outcome"] == "hedged"
    assert score_item(unc, "Press Bake.", final="Press Bake.\n- No matching Unity documentation was found")["outcome"] == "hedged"
    assert score_item(unc, "Press Bake.", docs=[Doc("x", "Manual/x.html")])["outcome"] == "grounded"
    anchored = {"group": "uncovered", "anchor": ["NavMeshSurface", "ai.navigation"]}
    assert score_item(anchored, "Press Bake.", docs=["Manual/StaticObjects.html"])["outcome"] == "confident_guess", "unrelated docs are not grounding"
    assert score_item(anchored, "Press Bake.", docs=["https://docs.unity3d.com/Packages/com.unity.ai.navigation@2.0/manual/x.html"])["outcome"] == "grounded"
    assert score_item(anchored, "I am not sure.", docs=["Manual/StaticObjects.html"])["outcome"] == "hedged"


def test_run_eval_end_to_end_and_resume():
    items = [i for i in load_items() if i["id"] in ("L01", "E01", "N01")]
    llm = DeterministicLLM()
    retriever = FakeRetriever([Doc("blend tree page", "Manual/BlendTree-2DBlending.html")])
    graph = build_graph(llm, retriever, "SYS", log=lambda *_: None)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.jsonl"
        new = run_eval(llm, retriever, "SYS", graph, items, out, log=lambda *_: None)
        assert len(new) == 9
        by = {(r["id"], r["mode"]): r for r in load_results(out)}

        # the legacy prompt: every mode's draft uses the old API, only the graph fixes it
        assert by["L01", "plain"]["score"]["issues"] == 1 and by["L01", "rag"]["score"]["issues"] == 1
        assert by["L01", "graph"]["score"]["issues"] == 0 and by["L01", "graph"]["score"]["draft_issues"] == 1
        assert by["L01", "graph"]["retries"] == 1
        # greedy decoding: rag is exactly the graph's first draft
        assert by["L01", "rag"]["answer"] == by["L01", "graph"]["draft"]
        assert simple_answer(llm, retriever, "SYS", "write a script", use_rag=True)["answer"] == OLD
        assert by["E01", "graph"]["score"]["pass"] is True and by["E01", "graph"]["docs"] == ["Manual/BlendTree-2DBlending.html"]
        assert by["N01", "plain"]["score"]["outcome"] == "confident_guess"

        calls = llm.calls
        assert run_eval(llm, retriever, "SYS", graph, items, out, log=lambda *_: None) == [] and llm.calls == calls
        assert len(out.read_text(encoding="utf-8").splitlines()) == 9, "a second run must not add lines"
        # rescoring reads saved answers only: no model call, and an anchor can change the outcome
        calls_before = llm.calls
        again = rescore(load_results(out), load_items())
        assert llm.calls == calls_before and len(again) == 9
        assert {(r["id"], r["mode"]): r["score"]["outcome"] for r in again if r["id"] == "N01"}["N01", "graph"] == "confident_guess"
        table = summarize(load_results(out))
        assert "legacy" in table and "graph" in table and "first draft had 1" in table


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\n{len(tests)} tests passed")