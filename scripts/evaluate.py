"""
scripts/evaluate.py — Standalone model evaluation script

Usage:
    python scripts/evaluate.py --model models/model_v1.pkl --data data/test.csv
"""
import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score, roc_auc_score,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--model", required=True, help="Path to .pkl model file")
    parser.add_argument("--data", default=None, help="Path to CSV test data")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None, help="Write JSON report to this file")
    return parser.parse_args()


def load_model(model_path: str):
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return data["model"], data.get("metadata", {})
    return data, {}


def load_data(data_path: str | None):
    if data_path and Path(data_path).exists():
        import pandas as pd
        df = pd.read_csv(data_path)
        X = df.drop(columns=["label"]).values
        y = df["label"].values
        logger.info("Loaded test data: %d samples", len(X))
        return X, y

    logger.info("No data file — generating synthetic test set")
    X, y = make_classification(n_samples=500, n_features=10, n_informative=6, random_state=99)
    return X, y


def evaluate(model, X, y, threshold: float) -> dict:
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    report = {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "f1_weighted": round(f1_score(y, y_pred, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y, y_proba), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(y, y_pred, output_dict=True),
        "threshold_used": threshold,
    }
    return report


def main():
    args = parse_args()

    logger.info("Loading model from %s", args.model)
    model, metadata = load_model(args.model)
    logger.info("Model metadata: %s", metadata)

    X, y = load_data(args.data)
    report = evaluate(model, X, y, args.threshold)

    logger.info("─── Evaluation Report ───────────────────────────")
    logger.info("Accuracy : %.4f", report["accuracy"])
    logger.info("F1 Score : %.4f", report["f1_weighted"])
    logger.info("ROC-AUC  : %.4f", report["roc_auc"])
    logger.info("Confusion Matrix:\n%s", np.array(report["confusion_matrix"]))
    logger.info("─────────────────────────────────────────────────")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Report saved to %s", args.output)

    return report


if __name__ == "__main__":
    main()
