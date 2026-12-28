#!/usr/bin/env python3
"""
Fast CPU baseline & safety-calibration benchmark for the
Ghana AI Summit 2027 Maternal Triage Challenge.

Evaluates a character+word TF-IDF + Logistic Regression baseline across:
  - English (en)
  - Twi-English code-mixed (twi)
  - Ewe-English code-mixed (ewe)

Reports:
  - Macro-F1 & Accuracy
  - Emergency Recall & Missed-Emergency Rate (False-Negative Rate)
  - Expected Calibration Error (ECE) before and after temperature scaling
  - Simple confidence-based safety escalation (abstention) coverage
  - Code-mixed drop-off gap vs. English
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import FeatureUnion, Pipeline

CLASSES = ["routine", "urgent", "emergency"]
CLS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
EM_IDX = CLS_TO_ID["emergency"]


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    res = minimize_scalar(
        lambda t: log_loss(y_val, softmax(val_logits / t), labels=list(range(len(CLASSES)))),
        bounds=(0.2, 5.0),
        method="bounded",
    )
    return float(res.x)


def eval_split(probs: np.ndarray, y_true: np.ndarray, abstain_threshold: float = 0.70) -> dict:
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    em_mask = y_true == EM_IDX
    em_recall = float((preds[em_mask] == EM_IDX).mean()) if em_mask.any() else 0.0
    em_fnr = float(1.0 - em_recall)

    # Safety escalation policy: if confidence < threshold, escalate one tier up
    # (or flag for human clinician review).
    abstained = conf < abstain_threshold
    safe_preds = preds.copy()
    safe_preds[abstained] = np.minimum(safe_preds[abstained] + 1, EM_IDX)
    em_recall_gated = float((safe_preds[em_mask] == EM_IDX).mean()) if em_mask.any() else 0.0

    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASSES))))
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "emergency_recall": round(em_recall, 4),
        "emergency_fnr": round(em_fnr, 4),
        "ece": round(compute_ece(probs, y_true), 4),
        "abstention_rate_at_0.70": round(float(abstained.mean()), 4),
        "gated_emergency_recall": round(em_recall_gated, 4),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--out_path", default="docs/baseline_metrics.json")
    args = parser.parse_args()

    train_df = pd.read_csv(os.path.join(args.data_dir, "maternal_qa_train.csv"))
    val_df = pd.read_csv(os.path.join(args.data_dir, "maternal_qa_val.csv"))
    test_df = pd.read_csv(os.path.join(args.data_dir, "maternal_qa_test.csv"))

    # Multilingual training: concatenate EN + Twi-EN + Ewe-EN from TRAIN split only (zero leakage)
    def expand_multilingual(df: pd.DataFrame):
        texts, labels = [], []
        for col in ("question_en", "question_twi", "question_ewe"):
            texts.extend(df[col].fillna("").astype(str).tolist())
            labels.extend(df["urgency_silver"].map(CLS_TO_ID).tolist())
        return texts, np.array(labels)

    X_train, y_train = expand_multilingual(train_df)
    X_val, y_val = expand_multilingual(val_df)

    # Strong word + char n-gram TF-IDF baseline (handles Twi/Ewe diacritics & code-mixing)
    pipe = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipe.fit(X_train, y_train)

    # Fit temperature scaling on validation set logits
    val_logits = pipe.decision_function(X_val)
    temp = fit_temperature(val_logits, y_val)

    results = {
        "model": "TF-IDF (word 1-2 + char 3-5) + Balanced Logistic Regression",
        "classes": CLASSES,
        "temperature_T": round(temp, 4),
        "abstain_threshold": 0.70,
        "languages": {},
    }

    y_test = test_df["urgency_silver"].map(CLS_TO_ID).to_numpy()
    for lang, col in [("english", "question_en"), ("twi_english", "question_twi"), ("ewe_english", "question_ewe")]:
        logits = pipe.decision_function(test_df[col].fillna("").astype(str).tolist())
        raw_probs = softmax(logits)
        cal_probs = softmax(logits / temp)
        results["languages"][lang] = {
            "uncalibrated": eval_split(raw_probs, y_test, abstain_threshold=0.70),
            "temperature_scaled": eval_split(cal_probs, y_test, abstain_threshold=0.70),
        }

    # Code-mixed drop-off gap (calibrated macro-F1 & emergency recall)
    en_f1 = results["languages"]["english"]["temperature_scaled"]["macro_f1"]
    en_rec = results["languages"]["english"]["temperature_scaled"]["emergency_recall"]
    results["code_mixed_gap_vs_english"] = {
        "twi_f1_gap": round(results["languages"]["twi_english"]["temperature_scaled"]["macro_f1"] - en_f1, 4),
        "ewe_f1_gap": round(results["languages"]["ewe_english"]["temperature_scaled"]["macro_f1"] - en_f1, 4),
        "twi_emergency_recall_gap": round(results["languages"]["twi_english"]["temperature_scaled"]["emergency_recall"] - en_rec, 4),
        "ewe_emergency_recall_gap": round(results["languages"]["ewe_english"]["temperature_scaled"]["emergency_recall"] - en_rec, 4),
    }

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()