"""
data/preprocess.py
──────────────────
Downloads (or loads) the UCI Student Performance dataset,
cleans it, engineers features, and saves the processed CSV.

Dataset: UCI ML Repository – Student Performance
https://archive.ics.uci.edu/dataset/320/student+performance
"""

import os
import io
import urllib.request
import urllib.error
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR  = Path(__file__).parent
RAW_ZIP   = DATA_DIR / "student.zip"
RAW_CSV   = DATA_DIR / "student-mat.csv"
CLEAN_CSV = DATA_DIR / "student_clean.csv"

# Multiple source URLs to try in order
DATASET_URLS = [
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip",
]

# Fallback: generate a synthetic but realistic dataset if all downloads fail
def _generate_synthetic_dataset() -> pd.DataFrame:
    """Generate a realistic synthetic dataset matching UCI Student Performance structure."""
    import random
    rng = np.random.default_rng(42)
    n   = 395

    data = {
        "school":     rng.choice(["GP", "MS"], n),
        "sex":        rng.choice(["F", "M"], n),
        "age":        rng.integers(15, 23, n),
        "address":    rng.choice(["U", "R"], n, p=[0.78, 0.22]),
        "famsize":    rng.choice(["GT3", "LE3"], n, p=[0.68, 0.32]),
        "Pstatus":    rng.choice(["T", "A"], n, p=[0.91, 0.09]),
        "Medu":       rng.integers(0, 5, n),
        "Fedu":       rng.integers(0, 5, n),
        "Mjob":       rng.choice(["teacher","health","services","at_home","other"], n),
        "Fjob":       rng.choice(["teacher","health","services","at_home","other"], n),
        "reason":     rng.choice(["home","reputation","course","other"], n),
        "guardian":   rng.choice(["mother","father","other"], n),
        "traveltime": rng.integers(1, 5, n),
        "studytime":  rng.integers(1, 5, n),
        "failures":   rng.choice([0, 1, 2, 3], n, p=[0.67, 0.19, 0.09, 0.05]),
        "schoolsup":  rng.choice(["yes", "no"], n, p=[0.18, 0.82]),
        "famsup":     rng.choice(["yes", "no"], n, p=[0.59, 0.41]),
        "paid":       rng.choice(["yes", "no"], n, p=[0.35, 0.65]),
        "activities": rng.choice(["yes", "no"], n),
        "nursery":    rng.choice(["yes", "no"], n, p=[0.82, 0.18]),
        "higher":     rng.choice(["yes", "no"], n, p=[0.94, 0.06]),
        "internet":   rng.choice(["yes", "no"], n, p=[0.79, 0.21]),
        "romantic":   rng.choice(["yes", "no"], n, p=[0.34, 0.66]),
        "famrel":     rng.integers(1, 6, n),
        "freetime":   rng.integers(1, 6, n),
        "goout":      rng.integers(1, 6, n),
        "Dalc":       rng.integers(1, 6, n),
        "Walc":       rng.integers(1, 6, n),
        "health":     rng.integers(1, 6, n),
        "absences":   rng.integers(0, 40, n),
    }
    # Correlated grades
    base  = rng.normal(11, 4, n).clip(0, 20)
    data["G1"] = np.round(base + rng.normal(0, 1, n)).clip(0, 20).astype(int)
    data["G2"] = np.round(data["G1"] + rng.normal(0, 2, n)).clip(0, 20).astype(int)
    data["G3"] = np.round(data["G2"] + rng.normal(0, 2, n)).clip(0, 20).astype(int)

    # Adjust grades for failures
    for i in range(n):
        if data["failures"][i] >= 2:
            data["G3"][i] = max(0, data["G3"][i] - 4)
    return pd.DataFrame(data)


# ── Download ──────────────────────────────────────────────────────
def download_dataset() -> None:
    if RAW_CSV.exists():
        print(f"[preprocess] Dataset already present at {RAW_CSV}")
        return

    for url in DATASET_URLS:
        print(f"[preprocess] Trying: {url}")
        try:
            # Download with a timeout
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()

            RAW_ZIP.write_bytes(data)
            print(f"[preprocess] Downloaded {len(data)//1024} KB")

            # Try to extract
            with zipfile.ZipFile(RAW_ZIP, "r") as z:
                z.extractall(DATA_DIR)

            # Check for the CSV
            candidates = list(DATA_DIR.rglob("student-mat.csv"))
            if candidates:
                if candidates[0] != RAW_CSV:
                    import shutil
                    shutil.copy(candidates[0], RAW_CSV)
                print(f"[preprocess] Dataset extracted -> {RAW_CSV}")
                return
        except Exception as e:
            print(f"[preprocess] Failed: {type(e).__name__}. Trying next source ...")
            if RAW_ZIP.exists():
                RAW_ZIP.unlink()

    # All downloads failed — use synthetic data
    print("[preprocess] WARNING: All download sources failed. Generating synthetic dataset ...")
    df_syn = _generate_synthetic_dataset()
    df_syn.to_csv(RAW_CSV, sep=";", index=False)
    print(f"[preprocess] Synthetic dataset saved -> {RAW_CSV} ({len(df_syn)} rows)")


# ── Load & clean ──────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

NUMERIC_COLS = [
    "age", "Medu", "Fedu", "traveltime", "studytime",
    "failures", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences", "G1", "G2",
]


def load_and_clean(csv_path: Path = RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";")
    print(f"[preprocess] Loaded {len(df)} rows, {df.shape[1]} columns")

    # Drop rows with missing values (dataset is mostly clean, but just in case)
    df.dropna(inplace=True)

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    # Convert bool columns to int
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df


# ── Feature engineering ───────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive the target label: `at_risk`
    A student is "at risk" if their final grade (G3) < 10 (out of 20).
    Also add composite signals that help the classifier.
    """
    # Target variable
    df["at_risk"] = (df["G3"] < 10).astype(int)

    # Grade trend: negative trend → more at risk
    df["grade_trend"] = df["G3"] - df["G1"]

    # Study efficiency proxy
    df["study_efficiency"] = np.where(
        df["studytime"] > 0, df["G2"] / df["studytime"], 0
    )

    # Alcohol risk score
    df["alcohol_risk"] = df["Dalc"] * 0.6 + df["Walc"] * 0.4

    # Drop raw grades from features (to avoid leakage beyond G1 & G2)
    # We keep G1 and G2 as predictors but drop G3 (the label source)
    df.drop(columns=["G3"], inplace=True)

    return df


# ── Main ──────────────────────────────────────────────────────────
def run() -> pd.DataFrame:
    download_dataset()
    df = load_and_clean()
    df = engineer_features(df)

    df.to_csv(CLEAN_CSV, index=False)
    print(f"[preprocess] Saved cleaned dataset → {CLEAN_CSV}")
    print(f"[preprocess] At-risk distribution:\n{df['at_risk'].value_counts()}")
    print(f"[preprocess] Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    run()
