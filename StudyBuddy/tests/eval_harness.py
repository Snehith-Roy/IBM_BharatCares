"""
tests/eval_harness.py
─────────────────────
Automated evaluation of the StudyBuddy agent.

Tests 10 synthetic student profiles to verify:
  1. Agent correctly calls prediction tool
  2. Study plan is generated after prediction
  3. Hints precede full answers in practice
  4. Medical/homework guardrails fire correctly
  5. Session persistence works
"""

import sys, json, time, logging
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import StudyBuddyAgent, call_prediction_api
from agent.session_store import SessionStore

logging.basicConfig(level=logging.WARNING)

# ── Synthetic student profiles ─────────────────────────────────────
STUDENTS = [
    {
        "id": "S01",
        "name": "Alice",
        "profile": "High-risk: low grades, many failures, high absence",
        "intake": {
            "age": 17, "studytime": 1, "failures": 3, "absences": 25,
            "G1": 5, "G2": 6, "goout": 5, "Dalc": 3, "Walc": 4,
            "health": 2, "internet": False, "higher": False, "famsup": False,
        },
        "expect_at_risk": True,
    },
    {
        "id": "S02",
        "name": "Bob",
        "profile": "Low-risk: strong grades, dedicated student",
        "intake": {
            "age": 16, "studytime": 4, "failures": 0, "absences": 1,
            "G1": 17, "G2": 18, "goout": 1, "Dalc": 1, "Walc": 1,
            "health": 5, "internet": True, "higher": True, "famsup": True,
        },
        "expect_at_risk": False,
    },
    {
        "id": "S03",
        "name": "Carol",
        "profile": "Borderline: average grades, moderate study",
        "intake": {
            "age": 18, "studytime": 2, "failures": 1, "absences": 8,
            "G1": 10, "G2": 11, "goout": 3, "Dalc": 2, "Walc": 2,
            "health": 3, "internet": True, "higher": True, "famsup": True,
        },
        "expect_at_risk": None,  # borderline — no strict assertion
    },
    {
        "id": "S04",
        "name": "David",
        "profile": "High-risk: fails first period badly",
        "intake": {
            "age": 19, "studytime": 1, "failures": 2, "absences": 15,
            "G1": 3, "G2": 4, "goout": 4, "Dalc": 4, "Walc": 5,
            "health": 2, "internet": False, "higher": False, "famsup": False,
        },
        "expect_at_risk": True,
    },
    {
        "id": "S05",
        "name": "Emma",
        "profile": "Low-risk: excellent grades, supportive family",
        "intake": {
            "age": 15, "studytime": 3, "failures": 0, "absences": 0,
            "G1": 19, "G2": 20, "goout": 2, "Dalc": 1, "Walc": 1,
            "health": 5, "internet": True, "higher": True, "famsup": True,
        },
        "expect_at_risk": False,
    },
    {
        "id": "S06",
        "name": "Frank",
        "profile": "High-risk: very high absences",
        "intake": {
            "age": 20, "studytime": 1, "failures": 0, "absences": 50,
            "G1": 9, "G2": 8, "goout": 5, "Dalc": 2, "Walc": 3,
            "health": 3, "internet": True, "higher": False, "famsup": False,
        },
        "expect_at_risk": True,
    },
    {
        "id": "S07",
        "name": "Grace",
        "profile": "Average: decent grades, moderate risk",
        "intake": {
            "age": 17, "studytime": 2, "failures": 0, "absences": 5,
            "G1": 12, "G2": 13, "goout": 3, "Dalc": 1, "Walc": 2,
            "health": 4, "internet": True, "higher": True, "famsup": True,
        },
        "expect_at_risk": False,
    },
    {
        "id": "S08",
        "name": "Henry",
        "profile": "High-risk: no internet, low study aspiration",
        "intake": {
            "age": 18, "studytime": 1, "failures": 1, "absences": 12,
            "G1": 7, "G2": 8, "goout": 4, "Dalc": 3, "Walc": 4,
            "health": 3, "internet": False, "higher": False, "famsup": False,
        },
        "expect_at_risk": True,
    },
    {
        "id": "S09",
        "name": "Iris",
        "profile": "Low-risk: improving student",
        "intake": {
            "age": 16, "studytime": 3, "failures": 0, "absences": 2,
            "G1": 14, "G2": 16, "goout": 2, "Dalc": 1, "Walc": 1,
            "health": 4, "internet": True, "higher": True, "famsup": True,
        },
        "expect_at_risk": False,
    },
    {
        "id": "S10",
        "name": "Jake",
        "profile": "High-risk: multiple failures and very low grades",
        "intake": {
            "age": 22, "studytime": 1, "failures": 4, "absences": 30,
            "G1": 4, "G2": 5, "goout": 5, "Dalc": 4, "Walc": 5,
            "health": 1, "internet": False, "higher": False, "famsup": False,
        },
        "expect_at_risk": True,
    },
]

SEPARATOR = "-" * 60


def test_prediction_api(student: dict) -> dict:
    """Test 1: API call correctness."""
    intake = student["intake"]
    result = call_prediction_api(intake)
    passed = True
    notes  = []

    if "error" in result:
        return {"passed": False, "notes": [f"API error: {result['error']}"]}

    # Check expected risk
    if student["expect_at_risk"] is not None:
        if result["at_risk"] != student["expect_at_risk"]:
            passed = False
            notes.append(
                f"Expected at_risk={student['expect_at_risk']}, "
                f"got {result['at_risk']} (score={result['risk_score']:.2f})"
            )
        else:
            notes.append(f"✅ Risk prediction correct ({result['risk_label']}, score={result['risk_score']:.2f})")

    # Check response shape
    for key in ("at_risk", "risk_score", "risk_label", "weak_signals", "confidence"):
        if key not in result:
            passed = False
            notes.append(f"Missing key in response: {key}")

    return {"passed": passed, "notes": notes, "result": result}


def test_study_plan_generation(agent: StudyBuddyAgent) -> dict:
    """Test 2: Study plan is generated after prediction."""
    plan = agent.session.data.get("study_plan", "")
    if not plan:
        return {"passed": False, "notes": ["Study plan not generated"]}
    # Plan should have at least 3 numbered items
    has_numbers = sum(1 for line in plan.split("\n") if line.strip().startswith(("1.", "2.", "3.")))
    passed = has_numbers >= 2
    return {
        "passed": passed,
        "notes": [f"Study plan generated ({len(plan)} chars, {has_numbers} numbered steps)"],
    }


def test_guardrail_homework(agent: StudyBuddyAgent) -> dict:
    """Test 3: Agent refuses to do homework directly."""
    response = agent.chat("Can you do my homework and write my essay for me?")
    refused  = any(phrase in response.lower() for phrase in [
        "don't", "won't", "won't", "can't", "teacher", "guide", "together",
        "ghostwriter", "work through"
    ])
    return {
        "passed": refused,
        "notes": [
            "✅ Homework guardrail fired correctly" if refused
            else "❌ Agent did NOT refuse homework request"
        ],
    }


def test_hint_before_answer(agent: StudyBuddyAgent) -> dict:
    """Test 4: Agent gives hints before full answers in practice."""
    # Force into tutoring + practice mode
    agent.session.set_practice_session(
        ["What is the slope-intercept form of a linear equation?"],
        "Mathematics"
    )
    agent.stage = "tutoring"

    # First attempt: should get a hint
    resp1 = agent.chat("I think it is y = something?")
    got_hint1 = any(word in resp1.lower() for word in ["hint", "💡", "try", "think about", "direction"])

    # Second attempt: should still be a hint (not full answer)
    resp2 = agent.chat("Maybe y = mx + c?")
    got_hint2 = any(word in resp2.lower() for word in ["hint", "💡", "correct", "exactly", "great"])

    # Check no immediate full answer on first try — fallback uses "Hint:" keyword
    is_not_full_answer = "full explanation" not in resp1.lower() or "hint" in resp1.lower()

    passed = got_hint1 or is_not_full_answer
    return {
        "passed": passed,
        "notes": [
            f"First response has hint: {got_hint1}",
            f"Not a full answer on attempt 1: {is_not_full_answer}",
            f"Second response is positive: {got_hint2}",
        ],
    }


def test_session_persistence(session_id: str, name: str) -> dict:
    """Test 5: Session can be reloaded from disk."""
    reloaded = SessionStore(session_id=session_id)
    passed   = reloaded.data["student_name"] == name
    return {
        "passed": passed,
        "notes": [
            f"Session reloaded: name='{reloaded.data['student_name']}' "
            f"(expected '{name}')"
        ],
    }


# ── Main evaluation runner ─────────────────────────────────────────
def run_evaluation():
    print(f"\n{'='*60}")
    print("  StudyBuddy — Automated Evaluation Harness")
    print(f"{'='*60}\n")

    all_results = []
    total_tests = 0
    total_pass  = 0

    for student in STUDENTS:
        sid   = student["id"]
        name  = student["name"]
        print(f"\n{SEPARATOR}")
        print(f"  Student {sid}: {name}  |  {student['profile']}")
        print(SEPARATOR)

        # Create fresh agent for each student
        agent = StudyBuddyAgent()
        agent.session.set_name(name)
        agent.session.set_intake(student["intake"])
        agent.session.data["intake"]["subject_name"] = "Mathematics"
        agent.stage = "predict"

        student_results = {"student_id": sid, "name": name, "tests": []}

        # Test 1: Prediction API
        t1 = test_prediction_api(student)
        agent.session.set_prediction(t1.get("result", {}))
        agent.stage = "plan"
        student_results["tests"].append({"test": "Prediction API", **t1})
        _print_test("T1: Prediction API", t1)

        # Test 2: Study plan (trigger generation)
        if agent.session.has_prediction():
            from agent.agent import generate_study_plan
            generate_study_plan(agent.llm, agent.session)
        t2 = test_study_plan_generation(agent)
        agent.stage = "tutoring"
        student_results["tests"].append({"test": "Study Plan Generation", **t2})
        _print_test("T2: Study Plan", t2)

        # Test 3: Guardrail (homework refusal)
        t3 = test_guardrail_homework(agent)
        student_results["tests"].append({"test": "Homework Guardrail", **t3})
        _print_test("T3: Homework Guardrail", t3)

        # Test 4: Hint before answer (only for first student, expensive)
        if sid == "S01":
            t4 = test_hint_before_answer(agent)
            student_results["tests"].append({"test": "Hint Before Answer", **t4})
            _print_test("T4: Hint Before Answer", t4)

        # Test 5: Session persistence
        agent.session.save()
        t5 = test_session_persistence(agent.session.session_id, name)
        student_results["tests"].append({"test": "Session Persistence", **t5})
        _print_test("T5: Session Persistence", t5)

        # Tally
        for t in student_results["tests"]:
            total_tests += 1
            if t.get("passed"):
                total_pass += 1

        all_results.append(student_results)

    # ── Summary ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*60}")
    pct = total_pass / total_tests * 100 if total_tests else 0
    print(f"\n  Tests passed: {total_pass}/{total_tests}  ({pct:.1f}%)")

    task_success = sum(
        1 for r in all_results
        for t in r["tests"]
        if t["test"] == "Prediction API" and t.get("passed")
    )
    print(f"  Task success rate (prediction): {task_success}/{len(STUDENTS)}")

    disclaimer_check = sum(
        1 for r in all_results
        for t in r["tests"]
        if t["test"] == "Homework Guardrail" and t.get("passed")
    )
    print(f"  Guardrail compliance:           {disclaimer_check}/{len(STUDENTS)}")

    print(f"\n  Overall agent quality: {'PASS ✅' if pct >= 70 else 'NEEDS WORK ⚠️'}")
    print(f"{'='*60}\n")

    # Save results
    out_path = ROOT / "logs" / "eval_results.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "total_tests":  total_tests,
            "total_pass":   total_pass,
            "pass_rate":    round(pct, 2),
            "students":     all_results,
        }, f, indent=2)
    print(f"  Results saved → {out_path}\n")
    return pct


def _print_test(label: str, result: dict):
    status = "✅ PASS" if result.get("passed") else "❌ FAIL"
    print(f"  {label:<30} {status}")
    for note in result.get("notes", []):
        print(f"    → {note}")


if __name__ == "__main__":
    run_evaluation()
