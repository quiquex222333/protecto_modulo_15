"""Feature selection, cleaning and scaling for the K-Means clustering model."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "price",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns used by the model, in a fixed order."""
    return df[FEATURES].copy()


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values in the selected features.

    `reviews_per_month` is NaN in the raw dataset when a listing has zero
    reviews, so it is filled with 0 before dropping any remaining nulls.
    """
    df = df.copy()
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    return df.dropna(subset=FEATURES)


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on the selected features."""
    scaler = StandardScaler()
    scaler.fit(df[FEATURES])
    return scaler


def transform_features(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Scale the selected features using an already-fitted scaler."""
    scaled = scaler.transform(df[FEATURES])
    return pd.DataFrame(scaled, columns=FEATURES, index=df.index)
