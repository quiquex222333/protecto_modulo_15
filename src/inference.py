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


PROFILES = [
    {"name": "Disponibilidad limitada", "description": "Alojamiento de precio moderado y baja disponibilidad anual."},
    {"name": "Anfitrión profesional", "description": "Propiedad operada por un anfitrión con un portafolio amplio."},
    {"name": "Alta disponibilidad", "description": "Alojamiento disponible gran parte del año con demanda moderada."},
    {"name": "Lujo excepcional", "description": "Propiedad del segmento de precio más alto del mercado."},
    {"name": "Alta rotación", "description": "Alojamiento con una frecuencia de reseñas y demanda elevada."},
    {"name": "Premium", "description": "Propiedad de precio alto orientada al mercado premium."},
]


def model_fn(model_dir: str) -> dict:
    """Load the portable artifact (SageMaker calls this once per worker)."""
    with open(f"{model_dir}/kmeans_artifact.json") as f:
        return json.load(f)


def input_fn(request_body: str, content_type: str = "application/json") -> list[dict]:
    """Parse the request body into a list of listing records.

    Accepts either a single record object or a list of records, each shaped
    like a DynamoDB ListingsTable item (see spec's data model).
    """
    if content_type.split(";", 1)[0].strip().lower() != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(request_body)
    return payload if isinstance(payload, list) else [payload]


def _predict_record(record: dict[str, Any], artifact: dict) -> dict:
    features = artifact["features"]
    mean = artifact["scaler"]["mean"]
    scale = artifact["scaler"]["scale"]
    centroids = artifact["centroids"]

    values = []
    for feature in features:
        if feature not in record or isinstance(record[feature], bool):
            raise ValueError(f"Missing or invalid feature: {feature}")
        try:
            values.append(float(record[feature]))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid feature: {feature}") from error

    scaled = [(values[i] - mean[i]) / scale[i] for i in range(len(features))]

    best_cluster = None
    best_distance = None
    for cluster_idx, centroid in enumerate(centroids):
        distance = sum((s - c) ** 2 for s, c in zip(scaled, centroid))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_cluster = cluster_idx
    return {
        "cluster": best_cluster,
        "profile": PROFILES[best_cluster],
        "distance": round(best_distance**0.5, 4),
        "modelVersion": artifact["version"],
        "trainedAt": artifact["trained_at"],
    }


def predict_fn(input_data: list[dict], model: dict) -> list[dict]:
    """Assign each record to its nearest cluster centroid."""
    return [
        {
            **({"listing_id": record["listing_id"]} if "listing_id" in record else {}),
            "prediction": _predict_record(record, model),
        }
        for record in input_data
    ]


def output_fn(prediction: list[dict], accept: str = "application/json") -> str:
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction)
