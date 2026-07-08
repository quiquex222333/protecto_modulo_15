"""SageMaker Script Mode inference contract for the K-Means clustering model.

Not executed against real AWS resources by this spec (no endpoint, no Batch
Transform job); kept contract-compatible for a future optional deploy.

Loads the portable `kmeans_artifact.json` (scaler params + centroids) instead
of the joblib objects, so inference has no dependency on scikit-learn's
pickled model format.
"""

from __future__ import annotations

import json
from typing import Any


def model_fn(model_dir: str) -> dict:
    """Load the portable artifact (SageMaker calls this once per worker)."""
    with open(f"{model_dir}/kmeans_artifact.json") as f:
        return json.load(f)


def input_fn(request_body: str, content_type: str = "application/json") -> list[dict]:
    """Parse the request body into a list of listing records.

    Accepts either a single record object or a list of records, each shaped
    like a DynamoDB ListingsTable item (see spec's data model).
    """
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(request_body)
    return payload if isinstance(payload, list) else [payload]


def _assign_cluster(record: dict[str, Any], artifact: dict) -> int:
    features = artifact["features"]
    mean = artifact["scaler"]["mean"]
    scale = artifact["scaler"]["scale"]
    centroids = artifact["centroids"]

    scaled = [(record[feat] - mean[i]) / scale[i] for i, feat in enumerate(features)]

    best_cluster = None
    best_distance = None
    for cluster_idx, centroid in enumerate(centroids):
        distance = sum((s - c) ** 2 for s, c in zip(scaled, centroid))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_cluster = cluster_idx
    return best_cluster


def predict_fn(input_data: list[dict], model: dict) -> list[dict]:
    """Assign each record to its nearest cluster centroid."""
    return [
        {"listing_id": record.get("listing_id"), "cluster": _assign_cluster(record, model)}
        for record in input_data
    ]


def output_fn(prediction: list[dict], accept: str = "application/json") -> str:
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction)
