"""SageMaker Script Mode entry point for training the K-Means clustering model.

Not executed against real AWS resources by this spec; kept Script-Mode-compatible
(argparse hyperparameters, SM_* env vars for I/O paths) for a future optional deploy.

Usage (local):
    python src/train.py --input data/processed/listings_features.csv --k 4
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date

import joblib
import pandas as pd
from sklearn.cluster import KMeans

from preprocessing import FEATURES, clean_features, fit_scaler, select_features, transform_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True, help="Number of clusters (hyperparameter)")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--input",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "data/processed"),
        help="Path to the processed CSV, or a directory containing it (SageMaker channel style)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "models"),
        help="Directory where model artifacts are written",
    )
    return parser.parse_args()


def resolve_input_csv(input_path: str) -> str:
    if os.path.isdir(input_path):
        return os.path.join(input_path, "listings_features.csv")
    return input_path


def train(input_csv: str, k: int, random_state: int, model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(input_csv)
    df = clean_features(select_features(df))

    scaler = fit_scaler(df)
    scaled = transform_features(df, scaler)

    model = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    model.fit(scaled)

    joblib.dump(model, os.path.join(model_dir, "kmeans_model.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))

    artifact = {
        "version": "1.0.0",
        "trained_at": date.today().isoformat(),
        "k": k,
        "features": FEATURES,
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "centroids": model.cluster_centers_.tolist(),
    }
    with open(os.path.join(model_dir, "kmeans_artifact.json"), "w") as f:
        json.dump(artifact, f, indent=2)


if __name__ == "__main__":
    args = parse_args()
    input_csv = resolve_input_csv(args.input)
    train(input_csv=input_csv, k=args.k, random_state=args.random_state, model_dir=args.model_dir)
