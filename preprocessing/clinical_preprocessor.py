"""
Module 1 – Clinical Data Preprocessor
Dataset : Cleveland Heart Disease (UCI)
Output  : Cleaned, split, normalised artefacts saved to data/processed/heart/

Pipeline (aligned with MediScan AI paper – Section III-B):
  1. Load raw data, assign column names
  2. Replace '?' with NaN
  3. Binarise target  (0 → 0 no-disease, 1–4 → 1 disease)
  4. Median imputation for 'ca' and 'thal' (only two features with NaNs)
  5. One-hot encode categorical features: cp, restecg, slope, thal
  6. Z-score normalise continuous features: age, trestbps, chol, thalach, oldpeak, ca
  7. Stratified 80/20 train-test split
  8. Persist artefacts: CSV splits, fitted scaler, feature-name list, class weights
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "heart" / "processed.cleveland.data"
OUT_DIR = ROOT / "data" / "processed" / "heart"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Feature metadata (from heart-disease.names)
# ──────────────────────────────────────────────────────────────────────────────
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target",
]

# Categorical features to one-hot encode
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]

# Continuous features to z-score normalise
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]

# Binary features kept as-is (already 0/1)
BINARY_FEATURES = ["sex", "fbs", "exang"]

# Features with missing values (denoted '?') – both imputed with median
MISSING_FEATURES = ["ca", "thal"]

RANDOM_SEED = 42
TEST_SIZE = 0.20


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 – Load
# ──────────────────────────────────────────────────────────────────────────────
def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
    print(f"[load]  {len(df)} rows, {df.shape[1]} columns loaded from {path.name}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 – Binarise target
# ──────────────────────────────────────────────────────────────────────────────
def binarise_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["target"] = (df["target"] > 0).astype(int)
    vc = df["target"].value_counts()
    print(f"[target] class distribution → 0 (no disease): {vc[0]}, 1 (disease): {vc[1]}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 – Median imputation for ca and thal
# ──────────────────────────────────────────────────────────────────────────────
def impute_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    medians: dict = {}
    for col in MISSING_FEATURES:
        n_missing = df[col].isna().sum()
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        medians[col] = float(median_val)
        print(f"[impute] '{col}': {n_missing} NaN → median={median_val:.1f}")
    return df, medians


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 – One-hot encode categoricals
# ──────────────────────────────────────────────────────────────────────────────
def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ensure integer dtype before encoding (avoids float category labels)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(int)
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, dtype=int)
    print(f"[encode] one-hot applied to: {CATEGORICAL_FEATURES}  →  {df.shape[1]-1} feature columns")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 – Stratified train/test split (fit scaler only on train)
# ──────────────────────────────────────────────────────────────────────────────
def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    y = df["target"]
    X = df.drop(columns=["target"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"[split]  train={len(X_train)}, test={len(X_test)}  "
          f"(positive in train: {y_train.sum()}, test: {y_test.sum()})")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────────────────────
# Step 6 – Z-score normalise continuous features (fit on train only)
# ──────────────────────────────────────────────────────────────────────────────
def normalise(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    # Only scale the continuous columns that exist in the final encoded frame
    cols_to_scale = [c for c in CONTINUOUS_FEATURES if c in X_train.columns]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    print(f"[scale]  z-score applied to: {cols_to_scale}")
    return X_train, X_test, scaler


# ──────────────────────────────────────────────────────────────────────────────
# Step 7 – Persist all artefacts
# ──────────────────────────────────────────────────────────────────────────────
def save_artefacts(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: StandardScaler,
    medians: dict,
    df_full: pd.DataFrame,
) -> None:
    # CSV splits
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)

    # Full processed dataset (useful for EDA / SHAP global analysis)
    full = df_full.drop(columns=["target"]).copy()
    full[CONTINUOUS_FEATURES] = scaler.transform(full[[c for c in CONTINUOUS_FEATURES if c in full.columns]])
    full["target"] = df_full["target"].values
    full.to_csv(OUT_DIR / "cleveland_processed_full.csv", index=False)

    # Fitted scaler
    joblib.dump(scaler, OUT_DIR / "scaler.pkl")

    # Feature names (in the exact order the model will see them)
    feature_names = list(X_train.columns)
    with open(OUT_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    # Imputation medians (needed at inference time)
    with open(OUT_DIR / "imputation_medians.json", "w") as f:
        json.dump(medians, f, indent=2)

    # Class weights (for handling imbalance in training)
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train.values)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    with open(OUT_DIR / "class_weights.json", "w") as f:
        json.dump(class_weights, f, indent=2)

    print(f"\n[save]  Artefacts written to: {OUT_DIR}")
    print(f"        Features: {len(feature_names)}")
    print(f"        Class weights: {class_weights}")


# ──────────────────────────────────────────────────────────────────────────────
# Public API – used by training scripts and Flask backend
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_single_patient(raw_input: dict) -> np.ndarray:
    """
    Preprocess a single patient dict (as submitted via the web form) into
    the feature vector expected by the trained ensemble.

    Parameters
    ----------
    raw_input : dict
        Keys matching COLUMN_NAMES (except 'target').
        Values are raw clinical measurements (strings or numbers).

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    scaler: StandardScaler = joblib.load(OUT_DIR / "scaler.pkl")
    feature_names: list = json.loads((OUT_DIR / "feature_names.json").read_text())
    medians: dict = json.loads((OUT_DIR / "imputation_medians.json").read_text())

    df = pd.DataFrame([raw_input])

    # Impute missing
    for col in MISSING_FEATURES:
        if col not in df.columns or pd.isna(df[col].iloc[0]):
            df[col] = medians[col]
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(medians[col])

    # One-hot encode
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(int)
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, dtype=int)

    # Align columns with training feature set (add missing dummies as 0)
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    # Scale continuous features
    cols_to_scale = [c for c in CONTINUOUS_FEATURES if c in df.columns]
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df.values.astype(np.float32)


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the pre-split processed data. Used by training scripts."""
    X_train = pd.read_csv(OUT_DIR / "X_train.csv")
    X_test = pd.read_csv(OUT_DIR / "X_test.csv")
    y_train = pd.read_csv(OUT_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(OUT_DIR / "y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────────────────────────────────────
# Entry point – run as script to execute the full pipeline
# ──────────────────────────────────────────────────────────────────────────────
def run_pipeline() -> None:
    print("=" * 60)
    print("MediScan AI – Module 1: Clinical Preprocessing Pipeline")
    print("=" * 60)

    df = load_raw()
    df = binarise_target(df)
    df, medians = impute_missing(df)
    df = one_hot_encode(df)
    X_train, X_test, y_train, y_test = split(df)
    X_train, X_test, scaler = normalise(X_train, X_test)
    save_artefacts(X_train, X_test, y_train, y_test, scaler, medians, df)

    print("\n[done]  Module 1 preprocessing complete.")
    print(f"        X_train shape: {X_train.shape}")
    print(f"        X_test  shape: {X_test.shape}")


if __name__ == "__main__":
    run_pipeline()
