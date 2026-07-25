"""
model/train.py
──────────────
Trains Extra Trees Classifier (primary) + Logistic Regression & Decision Tree (baselines)
on the cleaned Student Performance dataset.

Outputs:
  - studybuddy_model.joblib   (best model + feature list)
  - scaler.joblib             (StandardScaler fitted on train set)
  - evaluation_report.json   (all metrics for slide deck)
  - confusion_matrix.png      (for slide 8)
  - roc_curve.png             (for slide 8)
"""

import sys, json, joblib, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent
DATA_DIR  = ROOT.parent / "data"
CLEAN_CSV = DATA_DIR / "student_clean.csv"
MODEL_OUT = ROOT / "studybuddy_model.joblib"
SCALER_OUT = ROOT / "scaler.joblib"
REPORT_OUT = ROOT / "evaluation_report.json"
CM_IMG     = ROOT / "confusion_matrix.png"
ROC_IMG    = ROOT / "roc_curve.png"
FI_IMG     = ROOT / "feature_importance.png"


# ── Load data ─────────────────────────────────────────────────────
def load_data():
    if not CLEAN_CSV.exists():
        print("[train] Running preprocessor first …")
        sys.path.insert(0, str(DATA_DIR))
        import preprocess
        preprocess.run()

    df = pd.read_csv(CLEAN_CSV)
    TARGET = "at_risk"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"[train] Features: {X.shape[1]}, Samples: {len(y)}, At-risk: {y.sum()} ({y.mean()*100:.1f}%)")
    return X, y


# ── Train & evaluate one model ────────────────────────────────────
def evaluate_model(name, model, X_train, X_test, y_train, y_test, scaler=None):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    metrics = {
        "name":      name,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
    }

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
    metrics["cv_f1_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_f1_std"]  = round(cv_scores.std(), 4)

    print(f"\n  ── {name} ──")
    for k, v in metrics.items():
        if k != "name":
            print(f"     {k:15s}: {v}")
    return metrics, y_pred, y_proba


# ── Confusion matrix plot ─────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, title="Extra Trees Classifier"):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Not At Risk", "At Risk"],
        yticklabels=["Not At Risk", "At Risk"],
    )
    ax.set_title(f"Confusion Matrix — {title}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    fig.savefig(CM_IMG, dpi=150)
    plt.close(fig)
    print(f"[train] Confusion matrix saved → {CM_IMG}")


# ── ROC curve plot ────────────────────────────────────────────────
def plot_roc(y_test, y_proba, auc, title="Extra Trees Classifier"):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4F81BD", lw=2, label=f"ROC curve (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#C0504D", lw=1.5, linestyle="--", label="Random classifier")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve — {title}", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    fig.savefig(ROC_IMG, dpi=150)
    plt.close(fig)
    print(f"[train] ROC curve saved → {ROC_IMG}")


# ── Feature importance plot ───────────────────────────────────────
def plot_feature_importance(model, feature_names, top_n=15):
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot(kind="barh", ax=ax, color="#4F81BD", edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances (Extra Trees)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fig.savefig(FI_IMG, dpi=150)
    plt.close(fig)
    print(f"[train] Feature importance saved → {FI_IMG}")


# ── Main ──────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  StudyBuddy — Model Training")
    print("="*60)

    X, y = load_data()
    feature_names = list(X.columns)

    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n[train] Train size: {len(X_train)}, Test size: {len(X_test)}")
    print("\n[train] Training models …")

    all_results = []

    # ── Baseline 1: Logistic Regression ──────────────────────────
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr_metrics, _, _ = evaluate_model(
        "Logistic Regression", lr, X_train, X_test, y_train, y_test
    )
    all_results.append(lr_metrics)

    # ── Baseline 2: Decision Tree ─────────────────────────────────
    dt = DecisionTreeClassifier(max_depth=8, random_state=42)
    dt_metrics, _, _ = evaluate_model(
        "Decision Tree", dt, X_train, X_test, y_train, y_test
    )
    all_results.append(dt_metrics)

    # ── Primary: Extra Trees (with hyperparameter tuning) ─────────
    print("\n[train] Tuning Extra Trees hyperparameters (GridSearchCV) …")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth":    [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    et_base = ExtraTreesClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        et_base, param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)
    best_et = grid_search.best_estimator_
    print(f"[train] Best params: {grid_search.best_params_}")

    et_metrics, y_pred_et, y_proba_et = evaluate_model(
        "Extra Trees Classifier", best_et,
        X_train, X_test, y_train, y_test
    )
    all_results.append(et_metrics)

    # ── Plots ─────────────────────────────────────────────────────
    plot_confusion_matrix(y_test, y_pred_et)
    plot_roc(y_test, y_proba_et, et_metrics["roc_auc"])
    plot_feature_importance(best_et, feature_names)

    # ── Save ──────────────────────────────────────────────────────
    model_bundle = {
        "model":          best_et,
        "feature_names":  feature_names,
        "best_params":    grid_search.best_params_,
    }
    joblib.dump(model_bundle, MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)
    print(f"\n[train] Model saved → {MODEL_OUT}")
    print(f"[train] Scaler saved → {SCALER_OUT}")

    # ── Save evaluation report ────────────────────────────────────
    report = {
        "primary_model": "Extra Trees Classifier",
        "dataset":       "UCI Student Performance (Math)",
        "train_samples": int(len(X_train)),
        "test_samples":  int(len(X_test)),
        "feature_count": int(len(feature_names)),
        "best_params":   grid_search.best_params_,
        "models":        all_results,
        "classification_report": classification_report(
            y_test, y_pred_et, target_names=["Not At Risk", "At Risk"], output_dict=True
        ),
    }
    with open(REPORT_OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[train] Evaluation report saved → {REPORT_OUT}")

    print("\n" + "="*60)
    print("  ✅ Training complete!")
    print(f"  Extra Trees → Accuracy: {et_metrics['accuracy']:.4f}  "
          f"F1: {et_metrics['f1_score']:.4f}  ROC-AUC: {et_metrics['roc_auc']:.4f}")
    print("="*60 + "\n")

    return best_et, scaler, feature_names


if __name__ == "__main__":
    main()
