import sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.chdir(r'd:\IBM Internship\StudyBuddy')
sys.path.insert(0, '.')

import joblib
import pandas as pd
from pathlib import Path

# Load model
bundle   = joblib.load('model/studybuddy_model.joblib')
scaler   = joblib.load('model/scaler.joblib')
model    = bundle['model']
features = bundle['feature_names']

print(f'Model loaded OK. Features: {len(features)}')
print(f'Feature sample: {features[:5]}')

# Test API logic
from api.main import build_feature_vector, identify_weak_signals, StudentInput

def test_student(name, params, expect_risk):
    student = StudentInput(**params)
    X = build_feature_vector(student)
    X_scaled = scaler.transform(X)
    prob = float(model.predict_proba(X_scaled)[0][1])
    at_risk = prob >= 0.5
    label = "High Risk" if at_risk else "Low Risk"
    signals = identify_weak_signals(student, prob)
    result = "PASS" if (at_risk == expect_risk) else "FAIL"
    print(f"\n=== {name} ===")
    print(f"at_risk:    {at_risk}  (expected: {expect_risk}) -> {result}")
    print(f"risk_score: {prob:.4f}  label: {label}")
    print(f"signals:    {signals}")
    return result == "PASS"

p1 = dict(age=17, studytime=2, failures=0, absences=4,
          G1=12, G2=13, goout=3, Dalc=1, Walc=2,
          health=4, internet=True, higher=True, famsup=True)
p2 = dict(age=19, studytime=1, failures=3, absences=25,
          G1=5, G2=4, goout=5, Dalc=4, Walc=5,
          health=2, internet=False, higher=False, famsup=False)
p3 = dict(age=15, studytime=4, failures=0, absences=0,
          G1=19, G2=20, goout=1, Dalc=1, Walc=1,
          health=5, internet=True, higher=True, famsup=True)

r1 = test_student("Low-risk student (should be NOT at risk)", p1, False)
r2 = test_student("High-risk student (should be AT RISK)",    p2, True)
r3 = test_student("Top student (should be NOT at risk)",       p3, False)

passed = sum([r1, r2, r3])
print(f"\nPrediction tests: {passed}/3 passed")
