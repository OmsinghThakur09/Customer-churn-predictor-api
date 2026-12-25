# src/train.py

"""
Trains the churn model on ALREADY-PREPROCESSED data.

Assumes you already ran:  python src/preprocess.py
(which produces data/processed/X_train.npy, X_test.npy, y_train.npy, y_test.npy,
 feature_names.csv, and models/preprocessor.pkl)

This script:
1. Loads the processed arrays
2. Trains an XGBoost classifier (tuned params by default, or re-search with --tune)
3. Evaluates with business-framed metrics
4. Finds the F1-optimal decision threshold (instead of the default 0.5)
5. Saves models/churn_model.pkl, models/model_metadata.json

Usage:
    python src/train.py
    python src/train.py --tune (re-run hyperparameter search (slower, ~1-2 min))
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, brier_score_loss
)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# discovered in notebook during model evaluation
DEFAULT_XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "min_child_weight": 3, }

CV_STRATEGY = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

def load_preprocessed_data() -> tuple:
    """Load the arrays produced by preprocess.py's run_preprocessing()."""
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    feature_names = pd.read_csv(DATA_DIR / "feature_names.csv")["features"].tolist()

    assert X_train.shape[1] == X_test.shape[1] == len(feature_names), (
        f"Feature mismatch: X_train={X_train.shape[1]}, "
        f"X_test={X_test.shape[1]}, feature_names={len(feature_names)}"
    )

    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"y_test  churn rate (real-world):      {y_test.mean():.1%}")
    return X_train, X_test, y_train, y_test, feature_names


def search_best_params(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    print("Searching hyperparameters (this takes ~1-2 minutes)...")
    param_dict = {
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    }

    base_model = XGBClassifier(eval_metric='auc', random_state=42, n_jobs=-1)
    search = RandomizedSearchCV(
        estimator=base_model, param_distributions=param_dict,
        n_iter=20, scoring="roc_auc", cv=CV_STRATEGY, random_state=42, n_jobs=1)

    search.fit(X_train, y_train)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    return search.best_params_


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray, params: dict) -> XGBClassifier:
    model = XGBClassifier(**params, eval_metric='auc', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "brier_score": float(brier_score_loss(y_test, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    print(
        f"\n  @ threshold={threshold:.3f}  "
        f"Recall={metrics['recall']:.1%}  Precision={metrics['precision']:.1%}  "
        f"F1={metrics['f1']:.1%}  ROC-AUC={metrics['roc_auc']:.4f}  "
        f"PR-AUC={metrics['pr_auc']:.4f}  Brier={metrics['brier_score']:.4f}"
    )
    print(f"  Caught {tp} churners | Missed {fn} churners | {fp} false alarms")
    return metrics


def find_optimal_threshold(model, X_tr, y_tr, cv, beta=1.0) -> float:
    """Find best F-beta threshold strictly on X_train Out-of-Fold probabilities."""
    oof_probs = cross_val_predict(
        clone(model), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    p, r, thresholds = precision_recall_curve(y_tr, oof_probs)
    p, r = p[:-1], r[:-1]
    denom = (beta**2 * p) + r
    f_beta = np.where(denom > 0, (1 + beta**2) * (p * r) / denom, 0.0)
    return float(thresholds[np.argmax(f_beta)])


def save_artifacts(model, feature_names: list,
                   eval_metrics: dict, threshold: float,
                   params_used: dict) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "churn_model.pkl")

    metadata = {
        "model_type": "XGBClassifier",
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "training_date": pd.Timestamp.now().isoformat(),
        "hyperparameters": params_used,
        "threshold": round(float(threshold), 4),
        "risk_tiers": {
            "low_max": 0.25,
            "medium_max": 0.45,
        },
        "roc_auc_test": round(eval_metrics["roc_auc"], 4),
        "pr_auc_test": round(eval_metrics["pr_auc"], 4),
        "brier_score_test": round(eval_metrics["brier_score"], 4),
        "recall_test": round(eval_metrics["recall"], 4),
        "precision_test": round(eval_metrics["precision"], 4),
        "f1_test": round(eval_metrics["f1"], 4),
    }

    with open(MODEL_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Saved:")
    print("  models/churn_model.pkl")
    print("  models/model_metadata.json")


def main(tune: bool = False) -> None:
    X_train, X_test, y_train, y_test, feature_names = load_preprocessed_data()

    params = search_best_params(X_train, y_train) if tune else DEFAULT_XGB_PARAMS
    print(f"\nTraining XGBoost with params: {params}")
    model = train_xgboost(X_train, y_train, params)

    print("\n=== Evaluation @ default threshold (0.50) ===")
    evaluate_model(model, X_test, y_test, threshold=0.50)

    best_threshold = find_optimal_threshold(model, X_train, y_train, CV_STRATEGY)
    print(f"\n=== Evaluation @ optimal threshold {best_threshold:.3f}===")
    final_metrics = evaluate_model(model, X_test, y_test, threshold=best_threshold)

    save_artifacts(model, feature_names, final_metrics,
                   best_threshold, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train the churn prediction model.")
    parser.add_argument("--tune", action="store_true",
                        help="Re-run RandomizedSearchCV instead of using saved best params")
    args = parser.parse_args()
    main(tune=args.tune)
