"""Cleaning and feature engineering shared by validation and final training."""
import numpy as np
import pandas as pd

EQUIP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}


def haversine(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, [lat1, lon1, lat2, lon2])
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(x))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Data-quality fix 1: some weights are negative with a plausible magnitude (sign error).
    df["weight"] = df["weight"].abs()
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = clean(df)
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["haversine"] = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    # Data-quality fix 2: a few distances are far off the straight-line distance. Keep the ratio as a feature.
    X["dist_ratio"] = df["distance"] / X["haversine"]
    X["equipment"] = df["equipment"].map(EQUIP).astype(int)
    # Data-quality fix 3: missing weight / market_index stay as NaN (LightGBM handles them), plus flags.
    X["weight"] = df["weight"]
    X["weight_missing"] = df["weight"].isna().astype(int)
    X["market_index"] = df["market_index"]
    X["market_missing"] = df["market_index"].isna().astype(int)
    X["quote_signal"] = df["quote_signal"]
    # Coordinates instead of city names: 8 validation cities never appear in training.
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = df[c]
    X["dow"] = df["date"].dt.dayofweek
    # No month / day-of-year feature: validation is Nov-Dec, which training never sees.
    return X
