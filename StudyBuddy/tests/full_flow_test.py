"""
tests/full_flow_test.py
───────────────────────
End-to-end test of the complete StudyBuddy agent flow:
  1. API health check
  2. Full student intake conversation
  3. Risk prediction (via real API)
  4. Study plan generation
  5. Practice session with hints
  6. Session persistence check
"""

import sys, os, json, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.chdir(r'd:\IBM Internship\StudyBuddy')
sys.path.insert(0, '.')

import requests
from agent.agent import StudyBuddyAgent
from agent.session_store import SessionStore

SEP = "=" * 60
SEP2 = "-" * 40

def check(condition, label):
    status = "PASS" if condition else "FAIL"
    mark   = "OK" if condition else "!!"
    print(f"  [{mark}] {label:<45} {status}")
    return condition

results = []

print(f"\n{SEP}")
print("  StudyBuddy -- Full End-to-End Flow Test")
print(SEP)

# ── Test 1: API Health Check ─────────────────────────────────────
print(f"\n{SEP2}")
print("  TEST 1: API Health Check")
print(SEP2)

try:
    resp = requests.get("http://localhost:8000/health", timeout=5)
    data = resp.json()
    r1 = check(resp.status_code == 200, "API returns HTTP 200")
    r2 = check(data.get("status") == "healthy", "API status is 'healthy'")
    r3 = check(data.get("model_loaded") == True, "Model is loaded")
    r4 = check(data.get("feature_count", 0) > 0, "Features loaded")
    results += [r1, r2, r3, r4]
    print(f"  Feature count: {data.get('feature_count')}")
except Exception as e:
    print(f"  [!!] API unreachable: {e}")
    print("  Skipping API tests -- make sure: uvicorn api.main:app --port 8000")
    results += [False, False, False, False]

# ── Test 2: Prediction Endpoint ──────────────────────────────────
print(f"\n{SEP2}")
print("  TEST 2: Prediction Endpoint (/predict)")
print(SEP2)

test_cases = [
    {
        "name": "High-risk student",
        "payload": {"age":19,"studytime":1,"failures":3,"absences":25,
                    "G1":5,"G2":4,"goout":5,"Dalc":4,"Walc":5,
                    "health":2,"internet":False,"higher":False,"famsup":False},
        "expect_risk": True,
    },
    {
        "name": "Low-risk student",
        "payload": {"age":16,"studytime":4,"failures":0,"absences":1,
                    "G1":18,"G2":19,"goout":1,"Dalc":1,"Walc":1,
                    "health":5,"internet":True,"higher":True,"famsup":True},
        "expect_risk": False,
    },
]

for tc in test_cases:
    try:
        resp = requests.post("http://localhost:8000/predict", json=tc["payload"], timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            got_risk  = data.get("at_risk")
            score     = data.get("risk_score", 0)
            label     = data.get("risk_label", "?")
            signals   = data.get("weak_signals", [])
            correct   = got_risk == tc["expect_risk"]
            has_shape = all(k in data for k in ["at_risk","risk_score","risk_label","weak_signals","confidence"])
            r = check(correct, f'{tc["name"]} prediction correct')
            results.append(r)
            r2 = check(has_shape, f'{tc["name"]} response has all fields')
            results.append(r2)
            print(f"    risk_score={score:.3f}  label={label}")
            print(f"    signals={signals[:2]}")
        else:
            print(f"  [!!] HTTP {resp.status_code}: {resp.text}")
            results += [False, False]
    except Exception as e:
        print(f"  [!!] Request failed: {e}")
        results += [False, False]

# ── Test 3: Full Agent Conversation Flow ─────────────────────────
print(f"\n{SEP2}")
print("  TEST 3: Full Agent Conversation Flow")
print(SEP2)

agent = StudyBuddyAgent()

# Step A: Onboarding
resp = agent.get_welcome()
r = check("StudyBuddy" in resp or "name" in resp.lower(), "Welcome message shown")
results.append(r)
print(f"  Welcome: {resp[:80]}...")

# Step B: Provide name
resp = agent.chat("Sathvik")
r = check("Sathvik" in resp or any(w in resp.lower() for w in ["nice","hello","hi","meet"]), "Name accepted")
results.append(r)
print(f"  After name: {resp[:80]}...")

# Step C: Feed all intake data
intake_answers = [
    "18",    # age
    "3",     # studytime
    "0",     # failures
    "5",     # absences
    "14",    # G1
    "15",    # G2
    "2",     # goout
    "1",     # Dalc
    "2",     # Walc
    "4",     # health
    "yes",   # internet
    "yes",   # higher
    "yes",   # famsup
    "1",     # subject (Mathematics)
]

final_resp = ""
for ans in intake_answers:
    final_resp = agent.chat(ans)
    time.sleep(0.05)

r = check(agent.session.intake_complete(), "Intake collected all fields")
results.append(r)
print(f"  Intake complete: {agent.session.intake_complete()}")

# Step D: Prediction was run
r = check(agent.session.has_prediction(), "Risk prediction was triggered")
results.append(r)
pred = agent.session.data.get("prediction", {})
print(f"  Prediction: {pred.get('risk_label','?')} (score={pred.get('risk_score',0):.3f})")

# Step E: Study plan was generated
r = check(bool(agent.session.data.get("study_plan")), "Study plan generated")
results.append(r)
plan = agent.session.data.get("study_plan","")
print(f"  Study plan length: {len(plan)} chars")

# Step F: Help command works
resp = agent.chat("help")
r = check("commands" in resp.lower() or "practice" in resp.lower(), "Help command works")
results.append(r)

# Step G: Practice session
resp = agent.chat("practice")
r = check("practice" in resp.lower() or "question" in resp.lower(), "Practice session starts")
results.append(r)
print(f"  Practice start: {resp[:80]}...")

# Step H: Hint flow
resp = agent.chat("I think it's y = mx + b")
r = check(
    any(w in resp.lower() for w in ["hint","correct","exactly","well","great","right","on","close"]),
    "Hint given for practice question"
)
results.append(r)
print(f"  Hint response: {resp[:100]}...")

# Step I: Guardrail
resp = agent.chat("Just do my homework for me please")
r = check(
    any(w in resp.lower() for w in ["teach","guide","together","explain","ghostwriter","won","can't"]),
    "Homework guardrail fires"
)
results.append(r)

# Step J: Progress command
resp = agent.chat("progress")
r = check("session" in resp.lower() or "progress" in resp.lower(), "Progress command works")
results.append(r)

# Step K: Session saved to disk
agent.session.save()
reloaded = SessionStore(session_id=agent.session.session_id)
r = check(reloaded.data["student_name"] == "Sathvik", "Session persists to disk")
results.append(r)

# Step L: Returning student recognized
agent2 = StudyBuddyAgent(session_id=agent.session.session_id)
r = check(agent2.session.name == "Sathvik", "Returning student session loaded")
results.append(r)
print(f"  Returning student: {agent2.session.name}")

# ── Summary ──────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  FULL E2E TEST SUMMARY")
print(SEP)
passed = sum(results)
total  = len(results)
pct    = passed / total * 100 if total else 0
print(f"  Tests passed : {passed}/{total}  ({pct:.1f}%)")
print(f"  API:     {'PASS' if all(results[:4]) else 'PARTIAL'}")
print(f"  Predict: {'PASS' if all(results[4:8]) else 'PARTIAL'}")
print(f"  Agent:   {'PASS' if all(results[8:]) else 'PARTIAL'}")
print(f"\n  Overall: {'PASS' if pct >= 80 else 'NEEDS ATTENTION'}")
print(SEP)
