"""
scripts/train.py — Model training script

Usage:
    python scripts/train.py --epochs 10 --lr 0.001 --output models/
"""
import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the AI pipeline model")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV data file")
    parser.add_argument("--output", type=str, default="models/", help="Output directory")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=str, default=None)
    return parser.parse_args()


def load_data(data_path: str | None, seed: int, test_size: float):
    if data_path and Path(data_path).exists():
        import pandas as pd
        df = pd.read_csv(data_path)
        X = df.drop(columns=["label"]).values
        y = df["label"].values
        logger.info("Loaded data from %s: %d samples, %d features", data_path, len(X), X.shape[1])
    else:
        logger.info("No data file provided — generating synthetic dataset")
        X, y = make_classification(
            n_samples=2000, n_features=10, n_informative=6,
            n_redundant=2, random_state=seed
        )

    return train_test_split(X, y, test_size=test_size, random_state=seed)


def build_pipeline(n_estimators: int, max_depth: int | None, seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=-1,
        )),
    ])


def evaluate(pipeline: Pipeline, X_test, y_test) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    return metrics


def save_model(pipeline, metrics: dict, output_dir: str, version: str):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_file = Path(output_dir) / f"model_{version}.pkl"

    payload = {
        "model": pipeline,
        "metadata": {
            "version": version,
            "metrics": metrics,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }

    with open(model_file, "wb") as f:
        pickle.dump(payload, f)

    logger.info("Model saved → %s", model_file)
    return model_file


def main():
    args = parse_args()
    version = args.version or time.strftime("v%Y%m%d_%H%M%S")

    logger.info("=== Training started [version=%s] ===", version)

    X_train, X_test, y_train, y_test = load_data(args.data, args.seed, args.test_size)

    pipeline = build_pipeline(args.n_estimators, args.max_depth, args.seed)

    logger.info("Fitting model on %d training samples...", len(X_train))
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    logger.info("Evaluation metrics: %s", metrics)

    save_model(pipeline, metrics, args.output, version)

    logger.info("=== Training complete ===")
    return metrics


if __name__ == "__main__":
    main()
