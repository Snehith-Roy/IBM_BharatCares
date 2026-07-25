"""
api/main.py
───────────
FastAPI prediction endpoint for the StudyBuddy ML model.

Routes:
  GET  /           → health check
  GET  /health     → detailed health check
  POST /predict    → predict at-risk status for a student
  GET  /features   → list expected input features
"""

import json, joblib, logging, os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("studybuddy.api")

# ── Load model & scaler ───────────────────────────────────────────
ROOT = Path(__file__).parent.parent
MODEL_PATH  = ROOT / "model" / "studybuddy_model.joblib"
SCALER_PATH = ROOT / "model" / "scaler.joblib"

def load_artifacts():
    if not MODEL_PATH.exists():
        log.error(f"Model not found at {MODEL_PATH}. Run model/train.py first.")
        return None, None, []
    bundle = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return bundle["model"], scaler, bundle["feature_names"]

MODEL, SCALER, FEATURE_NAMES = load_artifacts()

# ── FastAPI app ───────────────────────────────────────────────────
app = FastAPI(
    title="StudyBuddy Prediction API",
    description=(
        "Predicts whether a student is 'at risk' of falling behind "
        "based on study habits, grades, and demographic factors. "
        "Built for IBM SkillsBuild AI Agent Internship (SDG 4)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response schemas ────────────────────────────────────
class StudentInput(BaseModel):
    """
    Simplified 10-field input the agent collects conversationally.
    Full feature vector is reconstructed internally.
    """
    age: int = Field(..., ge=15, le=22, description="Student age (15–22)")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time: 1=<2h, 2=2–5h, 3=5–10h, 4=>10h")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures (0–4)")
    absences: int = Field(..., ge=0, le=93, description="Number of school absences")
    G1: float = Field(..., ge=0, le=20, description="First period grade (0–20)")
    G2: float = Field(..., ge=0, le=20, description="Second period grade (0–20)")
    goout: int = Field(..., ge=1, le=5, description="Going out with friends: 1=very low, 5=very high")
    Dalc: int = Field(..., ge=1, le=5, description="Workday alcohol consumption: 1=very low, 5=very high")
    Walc: int = Field(..., ge=1, le=5, description="Weekend alcohol consumption: 1=very low, 5=very high")
    health: int = Field(..., ge=1, le=5, description="Current health status: 1=very bad, 5=very good")
    internet: bool = Field(..., description="Internet access at home")
    higher: bool = Field(..., description="Wants to take higher education")
    famsup: bool = Field(..., description="Family educational support")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 17, "studytime": 2, "failures": 0,
                "absences": 4, "G1": 12, "G2": 13,
                "goout": 3, "Dalc": 1, "Walc": 2,
                "health": 4, "internet": True,
                "higher": True, "famsup": True,
            }
        }


class PredictionResponse(BaseModel):
    at_risk: bool
    risk_score: float = Field(..., description="Probability of being at risk (0–1)")
    risk_label: str   = Field(..., description="'High Risk' or 'Low Risk'")
    weak_signals: list[str] = Field(..., description="Key factors driving the risk assessment")
    confidence: str   = Field(..., description="'High', 'Medium', or 'Low' model confidence")
    model_version: str = "1.0.0"


# ── Helper: build feature vector ──────────────────────────────────
def build_feature_vector(inp: StudentInput) -> pd.DataFrame:
    """
    Construct a single-row DataFrame matching the training feature set.
    Columns not provided by the simplified input are set to population means.
    """
    row: dict[str, Any] = {}

    # Direct mappings
    row["age"]       = inp.age
    row["studytime"] = inp.studytime
    row["failures"]  = inp.failures
    row["absences"]  = inp.absences
    row["G1"]        = inp.G1
    row["G2"]        = inp.G2
    row["goout"]     = inp.goout
    row["Dalc"]      = inp.Dalc
    row["Walc"]      = inp.Walc
    row["health"]    = inp.health

    # Derived features (must match preprocess.py logic)
    # Estimate G3 trend from G1/G2 (we don't have G3, approximate)
    est_g3 = (inp.G1 + inp.G2) / 2
    row["grade_trend"]      = est_g3 - inp.G1
    row["study_efficiency"] = inp.G2 / inp.studytime if inp.studytime > 0 else 0
    row["alcohol_risk"]     = inp.Dalc * 0.6 + inp.Walc * 0.4

    # Boolean to int
    row["internet_True"] = int(inp.internet)
    row["higher_True"]   = int(inp.higher)
    row["famsup_True"]   = int(inp.famsup)

    # Fill remaining one-hot cols with 0 (population defaults)
    full_row = {col: 0 for col in FEATURE_NAMES}
    for k, v in row.items():
        if k in full_row:
            full_row[k] = v

    return pd.DataFrame([full_row])[FEATURE_NAMES]


# ── Identify weak signals ─────────────────────────────────────────
def identify_weak_signals(inp: StudentInput, risk_score: float) -> list[str]:
    signals = []
    if inp.failures >= 1:
        signals.append(f"Past class failures ({inp.failures}) increase risk significantly")
    if inp.G2 < 10:
        signals.append(f"Second period grade ({inp.G2}/20) is below passing threshold")
    elif inp.G2 < 13:
        signals.append(f"Second period grade ({inp.G2}/20) is borderline")
    if inp.absences > 10:
        signals.append(f"High absenteeism ({inp.absences} days) correlates with lower performance")
    if inp.studytime <= 1:
        signals.append("Study time is very low (<2 hours/week)")
    if inp.goout >= 4:
        signals.append("High social activity may be impacting study focus")
    if inp.Dalc + inp.Walc >= 6:
        signals.append("Alcohol consumption pattern is a risk factor")
    if not inp.higher:
        signals.append("No aspiration for higher education reduces academic motivation")
    if not signals:
        signals.append("No critical risk factors identified — keep up the great work!")
    return signals[:4]  # Top 4


# ── Routes ────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"service": "StudyBuddy Prediction API", "status": "online", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health():
    return {
        "status":        "healthy" if MODEL is not None else "degraded",
        "model_loaded":  MODEL is not None,
        "feature_count": len(FEATURE_NAMES),
    }


@app.get("/features", tags=["Model"])
def get_features():
    return {"feature_names": FEATURE_NAMES, "count": len(FEATURE_NAMES)}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run model/train.py first."
        )

    try:
        X = build_feature_vector(student)
        X_scaled = pd.DataFrame(SCALER.transform(X), columns=FEATURE_NAMES)

        risk_prob  = float(MODEL.predict_proba(X_scaled)[0][1])
        at_risk    = risk_prob >= 0.5
        risk_label = "High Risk" if at_risk else "Low Risk"
        confidence = (
            "High"   if abs(risk_prob - 0.5) > 0.25 else
            "Medium" if abs(risk_prob - 0.5) > 0.10 else
            "Low"
        )
        weak_signals = identify_weak_signals(student, risk_prob)

        log.info(f"Prediction: at_risk={at_risk}, score={risk_prob:.3f}, confidence={confidence}")

        return PredictionResponse(
            at_risk=at_risk,
            risk_score=round(risk_prob, 4),
            risk_label=risk_label,
            weak_signals=weak_signals,
            confidence=confidence,
        )

    except Exception as e:
        log.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Dev run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
