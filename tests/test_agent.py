import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))

from unity_agent import build_graph, run, simple_answer          # noqa: E402
from unity_agent.patterns import scan_patterns  # noqa: E402
from unity_agent.graph import EDITOR_SYSTEM, rules_reminder  # noqa: E402
from unity_agent.retrieval import Retriever, editor_like, ensure_rule_notes, identifiers  # noqa: E402
from unity_agent.validation import autofix, check, syntax_issues  # noqa: E402


class Doc:
    def __init__(self, text, source):
        self.page_content, self.metadata = text, {"source": source}


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def retrieve(self, question, k=4, **_):
        return list(self.docs)


class FakeLLM:
    """Returns the queued replies in order and records every call."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, system, user):
        self.calls.append((system, user))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def code(body):
    return f"Here is the script.\n\n```csharp\n{body}\n```\n\n## Why this is optimized\n- reason"


GOOD = code("public class A : MonoBehaviour { void Start() { var p = FindFirstObjectByType<Player>(); } }")
OLD = code("public class A : MonoBehaviour { void Start() { var p = FindObjectOfType<Player>(); } }")
UNFIXABLE = code("public class A : MonoBehaviour { void Start() { var e = FindObjectsOfType<Enemy>(true); } }")
BROKEN = code("public class A : MonoBehaviour { void Start() { ")
HEURISTIC = code("public class A : MonoBehaviour { void Update() { _body.velocity = Vector3.zero; } }")   # _body is not declared here
TYPED = code("public class A : MonoBehaviour { [SerializeField] private Rigidbody rb; void Update() { rb.velocity = Vector3.zero; } }")
CHAIN = code("public class A : MonoBehaviour { void Start() { GetComponent<Rigidbody2D>().velocity = Vector2.up; } }")
DOCS = [Doc("2D blending page text", "Manual/BlendTree-2DBlending.html")]
SYS = "You are a Unity 6 assistant."


def graph_for(llm, docs=DOCS, **kw):
    return build_graph(llm, FakeRetriever(docs), SYS, log=lambda *_: None, **kw)


def test_clean_script_needs_no_repair():
    llm = FakeLLM(GOOD)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 1 and not s["code_changed"] and s["retries"] == 0
    assert "docs.unity3d.com/6000.3/Documentation/Manual/BlendTree-2DBlending.html" in s["final"]


def test_old_api_is_fixed_without_calling_the_model_again():
    llm = FakeLLM(OLD)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 1, "autofix must not need a second model call"
    assert "FindFirstObjectByType<Player>()" in s["answer"] and "FindObjectOfType" not in s["answer"]
    assert s["code_changed"] and "Auto-fixed" in s["footer"] and s["retries"] == 1


def test_unfixable_call_goes_to_the_model_once():
    llm = FakeLLM(UNFIXABLE, GOOD)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 2 and "FindObjectsOfType" not in s["answer"]
    assert "Use the documentation" not in llm.calls[1][1] and "Problems:" in llm.calls[1][1]
    assert not s["issues"]


def test_retries_are_capped_and_user_is_warned():
    llm = FakeLLM(BROKEN)                       # the model never fixes it
    s = run(graph_for(llm, max_retries=2), "write a script")
    assert len(llm.calls) == 3, f"1 generate + 2 repairs, got {len(llm.calls)}"
    assert "could not be fixed automatically" in s["footer"]


def test_heuristic_findings_only_warn():
    llm = FakeLLM(HEURISTIC)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 1 and "possible old API" in s["footer"]


def test_declared_rigidbody_is_fixed_without_calling_the_model_again():
    llm = FakeLLM(TYPED)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 1 and "rb.linearVelocity = Vector3.zero" in s["answer"]
    assert "velocity -> linearVelocity" in s["footer"] and not s["issues"]


def test_getcomponent_chain_is_fixed():
    llm = FakeLLM(CHAIN)
    s = run(graph_for(llm), "write a script")
    assert len(llm.calls) == 1 and "GetComponent<Rigidbody2D>().linearVelocity" in s["answer"]


def test_typed_rigidbody_rules_do_not_touch_other_classes():
    other = "NavMeshAgent agent; CharacterController body; void F() { var v = agent.velocity; var w = body.velocity; }"
    fixed, changes = autofix(other)
    assert fixed == other and changes == []
    blocking, soft = check(other)
    assert not blocking and len(soft) == 1, "body.velocity is only a guess, it is not a declared Rigidbody"
    fixed, changes = autofix("Rigidbody2D rb2d; void F() { rb2d.drag = 2f; rb2d.velocity = v; }")
    assert "rb2d.linearDamping = 2f" in fixed and "rb2d.linearVelocity = v" in fixed and len(changes) == 2


def test_pattern_force_in_update_and_times_deltatime():
    code_ = "public class A : MonoBehaviour {\n Rigidbody rb;\n void Update() {\n  rb.AddForce(dir * speed * Time.deltaTime);\n }\n}"
    found = {t["id"]: t["line"] for t in scan_patterns(code_)}
    assert found == {"force-in-update": 4, "force-times-deltatime": 4}


def test_pattern_respects_method_and_force_mode():
    ok = ("class A { Rigidbody rb; void FixedUpdate() { rb.AddForce(dir * speed); } "
          "void Update() { if (jump) rb.AddForce(Vector3.up * 5f, ForceMode.Impulse); } }")
    assert scan_patterns(ok) == []
    assert [t["id"] for t in scan_patterns("class A { Rigidbody rb; void FixedUpdate() { rb.AddForce(f * Time.fixedDeltaTime); } }")] == ["force-times-deltatime"]
    assert scan_patterns("class A { void Update() { list.AddForce(x); } }") == [], "not a Rigidbody"


def test_pattern_find_and_getcomponent_only_in_per_frame_methods():
    per_frame = 'class A { void Update() { var p = GameObject.Find("Player"); var h = GetComponent<Health>(); var f = FindFirstObjectByType<Foo>(); } }'
    assert sorted(t["id"] for t in scan_patterns(per_frame)) == ["find-in-update", "getcomponent-in-update"]
    once = 'class A { void Start() { var p = GameObject.Find("Player"); var h = GetComponent<Health>(); } void Awake() { rb = GetComponent<Rigidbody>(); } }'
    assert scan_patterns(once) == []
    in_string = 'class A { void Start() { Debug.Log("void Update() { GetComponent<A>(); }"); } }'
    assert scan_patterns(in_string) == []


def test_pattern_tag_comparison():
    assert [t["id"] for t in scan_patterns('void F(Collider other) { if (other.tag == "Player") { } }')] == ["tag-string-compare"]
    assert scan_patterns('void F(Collider other) { if (other.CompareTag("Player")) { } }') == []
    assert scan_patterns('void F(Collider other) { // if (other.tag == "Player")\n }') == []


def test_tips_are_warnings_only_and_reach_the_answer():
    script = code("public class A : MonoBehaviour { [SerializeField] private Rigidbody rb; "
                  "void Update() { rb.AddForce(dir * speed * Time.deltaTime); if (done) { rb.velocity = Vector3.zero; } } }")
    llm = FakeLLM(script)
    s = run(graph_for(llm), "move a rigidbody toward a target")
    assert len(llm.calls) == 1, "tips must not trigger a repair"
    assert "rb.linearVelocity = Vector3.zero" in s["answer"] and "AddForce(dir * speed * Time.deltaTime)" in s["answer"]
    assert s["footer"].count("Tip (line") == 2 and "FixedUpdate" in s["footer"] and "Auto-fixed" in s["footer"]


def test_rename_reminder_comes_last_and_only_with_docs_mode():
    reminder = rules_reminder()
    assert "Rigidbody.velocity" in reminder and "FindFirstObjectByType" in reminder
    assert "FixedUpdate" in reminder and "CompareTag" in reminder and "Do not multiply AddForce" in reminder
    llm_e = FakeLLM("Open Window > Audio.")
    run(graph_for(llm_e), "How do I add a sound that plays when the scene starts?")
    assert "Unity 6 renames" not in llm_e.calls[0][0], "editor questions do not get the coding reminder"
    rag_e = FakeLLM("x")
    simple_answer(rag_e, FakeRetriever(DOCS), SYS, "How do I add a sound?", use_rag=True)
    assert "Unity 6 renames" not in rag_e.calls[0][0]
    llm = FakeLLM(GOOD)
    run(graph_for(llm), "write a script")
    assert llm.calls[0][0].endswith(reminder), "the reminder must be the last thing in the system prompt"
    run(graph_for(llm, docs=[]), "write a script")
    assert llm.calls[1][0].endswith(reminder), "also when no docs were found"
    run(graph_for(llm, reminder=""), "write a script")
    assert "Unity 6 renames" not in llm.calls[2][0]
    plain = FakeLLM("x")
    simple_answer(plain, FakeRetriever(DOCS), SYS, "q", use_rag=False)
    simple_answer(plain, FakeRetriever(DOCS), SYS, "q", use_rag=True)
    assert plain.calls[0][0] == SYS and plain.calls[1][0].endswith(reminder)


def test_editor_questions_get_the_editor_prompt():
    llm = FakeLLM("1. Open Window > Audio.")
    run(graph_for(llm), "How do I add a sound that plays when the scene starts?")
    assert llm.calls[0][0].startswith(EDITOR_SYSTEM) and "numbered steps" in llm.calls[0][0]
    code_llm = FakeLLM(GOOD)
    run(graph_for(code_llm), "write a script")
    assert code_llm.calls[0][0].startswith(SYS) and EDITOR_SYSTEM not in code_llm.calls[0][0]
    off = FakeLLM("x")
    run(graph_for(off, editor_prompt=""), "How do I add a sound?")
    assert off.calls[0][0].startswith(SYS)
    plain, rag = FakeLLM("x"), FakeLLM("x")
    simple_answer(plain, FakeRetriever(DOCS), SYS, "How do I add a sound?", use_rag=False)
    simple_answer(rag, FakeRetriever(DOCS), SYS, "How do I add a sound?", use_rag=True)
    assert plain.calls[0][0] == SYS, "plain mode stays the untouched baseline"
    assert rag.calls[0][0].startswith(EDITOR_SYSTEM)


def test_answers_without_code_are_not_checked():
    llm = FakeLLM("Open Window > Animation > Animator, then right-click and choose Create State.")
    s = run(graph_for(llm), "how do I add a state")
    assert len(llm.calls) == 1 and not s["issues"]


def test_no_docs_still_answers_but_says_so():
    llm = FakeLLM(GOOD)
    s = run(graph_for(llm, docs=[]), "write a script")
    assert len(llm.calls) == 1 and "No matching Unity documentation" in s["footer"]
    assert "No matching Unity documentation was found" in llm.calls[0][0]


def test_strict_mode_stops_without_calling_the_model():
    llm = FakeLLM(GOOD)
    s = run(graph_for(llm, docs=[], strict_docs=True), "how do I bake a navmesh")
    assert len(llm.calls) == 0 and "will not guess" in s["final"]


def test_autofix_variants():
    fixed, changes = autofix("var a = Object.FindObjectsOfType<Enemy>(); rb.angularDrag = 1; GameObject.FindObjectOfType<Foo>();")
    assert "Object.FindObjectsByType<Enemy>(FindObjectsSortMode.None)" in fixed
    assert "rb.angularDamping" in fixed and "Object.FindFirstObjectByType<Foo>()" in fixed
    assert len(changes) == 3
    same, none = autofix("Resources.FindObjectsOfTypeAll<Foo>(); rb.linearVelocity = v;")
    assert none == [] and "Resources.FindObjectsOfTypeAll" in same


def test_syntax_check_ignores_strings_and_comments():
    assert syntax_issues('void F() { Debug.Log("}{"); // )))\n char c = \'{\'; }') == []
    assert syntax_issues('void F() { var s = $"{x}"; }') == []
    assert syntax_issues("void F() { if (a) { ") != []
    assert syntax_issues("void F() ) {}") != []
    blocking, soft = check("void F() { FindObjectOfType<A>(); }")
    assert blocking and blocking[0]["kind"] == "legacy" and not soft


class FakeCol:
    metadata = None
    def __init__(self): self.deleted = []
    def delete(self, ids): self.deleted += ids


class FakeDB:
    def __init__(self, table=None):
        self._collection, self.table, self.added = FakeCol(), table or {}, []
    def similarity_search_with_score(self, q, k=1): return self.table[q][:k]
    def add_texts(self, texts, metadatas, ids): self.added.append((texts, metadatas, ids))


def sim(s):          # squared-L2 distance that corresponds to cosine similarity s
    return 2 * (1 - s)


def test_retriever_rules_first_dedupe_and_gates():
    d = lambda t, s: Doc(t, s)
    table = {
        "good": [(d("rule", "UnityAPIChanges/rigidbody-velocity"), sim(.9)), (d("A1", "Manual/A.html"), sim(.85)),
                 (d("A1", "Manual/A.html"), sim(.85)), (d("A2", "Manual/A.html"), sim(.84)),
                 (d("A3", "Manual/A.html"), sim(.83)), (d("weak", "Manual/C.html"), sim(.5))],
        "off": [(d("x", "Manual/X.html"), sim(.5))],
        "How do I bake a NavMesh?": [(d("bake mesh", "ScriptReference/Physics.BakeMesh.html"), sim(.75))],
    }
    r = Retriever(FakeDB(table))
    srcs = [x.metadata["source"] for x in r.retrieve("good")]
    assert srcs[0].startswith("UnityAPIChanges/") and srcs.count("Manual/A.html") == 2 and "Manual/C.html" not in srcs
    assert r.retrieve("off") == []
    assert r.retrieve("How do I bake a NavMesh?") == [], "API name missing from the text means not covered"
    assert identifiers("replace Rigidbody.velocity and FindObjectOfType") >= {"rigidbody", "velocity", "findobjectoftype"}


def test_gate_needs_the_most_specific_name():
    d = lambda t, s: Doc(t, s)
    q = "How do I bake a NavMesh at runtime using NavMeshSurface?"
    table = {q: [(d("Static objects can be marked Navigation Static for the NavMesh", "Manual/StaticObjects.html"), sim(.8))]}
    assert Retriever(FakeDB(table)).retrieve(q) == [], "mentioning NavMesh is not enough when NavMeshSurface is asked for"
    table = {q: [(d("Use a NavMeshSurface component and call BuildNavMesh", "https://x/ai.navigation/NavMeshSurface.html"), sim(.8))]}
    assert len(Retriever(FakeDB(table)).retrieve(q)) == 1


def test_package_topics_need_a_matching_source():
    d = lambda t, s: Doc(t, s)
    unrelated = [(d("Assets can be given labels", "Manual/organizing-assets-with-labels.html"), sim(.8))]
    q = "How do I group assets and load them by label with Addressables?"
    assert Retriever(FakeDB({q: unrelated})).retrieve(q) == [], "Addressables is a package: unrelated pages must not count"
    related = unrelated + [(d("Addressables groups", "https://docs.unity3d.com/Packages/com.unity.addressables@2.0/manual/Groups.html"), sim(.79))]
    assert len(Retriever(FakeDB({q: related})).retrieve(q)) == 2
    q2 = "How do I set up a dissolve effect in Shader Graph?"
    assert Retriever(FakeDB({q2: unrelated})).retrieve(q2) == []
    q3 = "How do I make the collider a trigger?"
    assert Retriever(FakeDB({q3: unrelated})).retrieve(q3) != [], "ordinary questions are not gated"


def test_manual_boost_can_be_switched_off():
    api, manual = Doc("api", "ScriptReference/Animator.SetInteger.html"), Doc("page", "Manual/class-Transition.html")
    table = {"How do I make an Animator transition?": [(api, sim(.80)), (manual, sim(.78))]}
    r = Retriever(FakeDB(table), manual_boost=0)
    assert r.retrieve("How do I make an Animator transition?")[0].metadata["source"] == "ScriptReference/Animator.SetInteger.html"


def test_howto_questions_prefer_manual_pages():
    assert editor_like("How do I make a collider detect overlaps without blocking movement?")
    assert not editor_like("How do I write a script that moves a Rigidbody?")
    assert not editor_like("Write a player controller")
    api, manual = Doc("SetInteger api", "ScriptReference/Animator.SetInteger.html"), Doc("Transition page", "Manual/class-Transition.html")
    table = {"How do I make an Animator transition?": [(api, sim(.80)), (manual, sim(.78))],
             "Write code for an Animator transition": [(api, sim(.80)), (manual, sim(.78))]}
    assert Retriever(FakeDB(table)).manual_boost == 0, "the how-to preference is off by default"
    r = Retriever(FakeDB(table), manual_boost=0.04)
    assert r.retrieve("How do I make an Animator transition?")[0].metadata["source"] == "Manual/class-Transition.html"
    assert r.retrieve("Write code for an Animator transition")[0].metadata["source"] == "ScriptReference/Animator.SetInteger.html"


def test_rule_notes_are_added_idempotently():
    db = FakeDB()
    n = ensure_rule_notes(db)
    assert n == len(db._collection.deleted) == len(db.added[0][2]) and n >= 10


def test_simple_answer_modes():
    llm = FakeLLM("answer")
    plain = simple_answer(llm, FakeRetriever(DOCS), SYS, "q", use_rag=False)
    assert plain["footer"] == "" and llm.calls[0][0] == SYS
    rag = simple_answer(llm, FakeRetriever(DOCS), SYS, "q", use_rag=True)
    assert "BlendTree-2DBlending" in rag["footer"] and "Unity documentation:" in llm.calls[1][0]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\n{len(tests)} tests passed")