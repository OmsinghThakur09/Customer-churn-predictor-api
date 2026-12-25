# src/preprocess.py

"""
Reusable preprocessing pipeline for the Churn Predictor.
Two ways this file gets used:
1. IMPORTED   -> train.py and predict.py import prepare_dataframe(), load_preprocessor(),
                 get_feature_names()
2. RUN DIRECTLY -> `python src/preprocess.py` executes the FULL pipeline:
                    raw CSV -> clean -> split -> fit -> save artifacts.
                    This is what you run first, on any new dataset, before train.py.

Usage:
    python src/preprocess.py
    python src/preprocess.py --input data/raw/some_new_export.csv
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "cell2celltrain.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


# Column definitions
# 1. Continuous & Non-Zero Discrete Numerics
CONTINUOUS_NUMERIC_FEATURES = [
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
    "OverageMinutes", "RoamingCalls",
    "PercChangeMinutes", "PercChangeRevenues", "DroppedCalls",
    "BlockedCalls", "CustomerCareCalls",
    "ReceivedCalls",
    "InboundCalls", "OffPeakCallsInOut",
    "MonthsInService",
    "UniqueSubs", "Handsets",
    "CurrentEquipmentDays", "AgeHH1",
    "HandsetPrice", "CreditRating",
]

# 2. Sparse Event Counts (0 = true default "event never occurred")
ZERO_FILL_COUNT_FEATURES = ["RetentionCalls"]

# 3. Binary 0/1 Features & Missingness Flags
BINARY_FEATURES = [
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable",
    "RespondsToMailOffers", "MaritalStatus_missing"]

# 4. Engineered Features
ENGINEERED_NUMERIC_FEATURES = [
    "equipment_age_ratio",
    "overage_ratio",
    "dropped_blocked_rate",
    "active_sub_ratio",
]

# actual list of raw cloumns API client will send
RAW_INPUT_COLS = (
    CONTINUOUS_NUMERIC_FEATURES
    + ZERO_FILL_COUNT_FEATURES
    + ["ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "RespondsToMailOffers"]
    + ["ActiveSubs", "OutboundCalls", "MaritalStatus"]  # parent cols dropped after engineering
)

# list of columns for binary mapping
BINARY_MAP_COL = [
    "ChildrenInHH",
    "HandsetRefurbished",
    "HandsetWebCapable",
    "RespondsToMailOffers",
    "MaritalStatus",
]

TARGET_COLUMN = 'Churn'
TARGET_MAP = {'Yes': 1, 'No': 0}

class FeatureEngineer(BaseEstimator, TransformerMixin):
    DROP_AFTER_ENGINEERING = ["ActiveSubs", "OutboundCalls", "MaritalStatus"]

    def fit(self, X, y=None):
        kept = [c for c in X.columns if c not in self.DROP_AFTER_ENGINEERING]
        self.feature_names_out_ = kept + ENGINEERED_NUMERIC_FEATURES
        return self

    def transform(self, X):
        df = X.copy()
        df["equipment_age_ratio"] = df["CurrentEquipmentDays"] / (
            df["MonthsInService"].clip(lower=0) * 30 + 1
        )
        df["overage_ratio"] = df["OverageMinutes"] / (
            df["MonthlyMinutes"].clip(lower=0) + 1
        )
        df["dropped_blocked_rate"] = (
            df["DroppedCalls"] + df["BlockedCalls"]
        ) / (df["OutboundCalls"].clip(lower=0) + df["InboundCalls"].clip(lower=0) + 1)
        df["active_sub_ratio"] = df["ActiveSubs"] / (df["UniqueSubs"] + 1)

        return df.drop(columns=self.DROP_AFTER_ENGINEERING, errors="ignore")

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    binary_map1 = {'Yes': 1, 'No': 0}
    # binary_map2 = {'Known': 1, 'Unknown': 0}
    
    for col in BINARY_MAP_COL:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].map(binary_map1)

    if "MaritalStatus" in df.columns:
        df["MaritalStatus_missing"] = df["MaritalStatus"].isna().astype(int)

    # if 'Homeownership' in df.columns and df["Homeownership"].dtype == "object":
    #     df['Homeownership'] = df['Homeownership'].map(binary_map2)

    if 'CreditRating' in df.columns and df["CreditRating"].dtype == "object":
        df['CreditRating'] = df['CreditRating'].str.extract(r'^(\d+)').astype('float')
        
    if 'HandsetPrice' in df.columns:
        df['HandsetPrice'] = pd.to_numeric(df['HandsetPrice'], errors='coerce')
        # df["HandsetPrice_missing"] = df["HandsetPrice"].isna().astype(int)

    if "CurrentEquipmentDays" in df.columns:
        df["CurrentEquipmentDays"] = pd.to_numeric(
            df["CurrentEquipmentDays"], errors="coerce"
        ).clip(lower=0)

    for col in ["AgeHH1"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(0.0, np.nan)
    # if "AgeHH1" in df.columns:
    #     df["age_hh1_missing"] = df["AgeHH1"].isna().astype(int)

    # if 'IncomeGroup' in df.columns:
    #     df["IncomeGroup"] = pd.to_numeric(df["IncomeGroup"], errors="coerce").replace(0.0, np.nan)
    #     df["IncomeGroup_missing"] = df["IncomeGroup"].isna().astype(int)
    
    return df


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean a raw (or single-customer) DataFrame and return X, ready for the
    preprocessor. Steps: drop ID -> collapse "No x service" categories -> drop target.
    Used at BOTH training time (on the full dataset) and prediction time
    (on a single-row DataFrame built from a customer dict).
    """
    df = df[RAW_INPUT_COLS].copy()
    return clean_raw_data(df)


def build_preprocessor() -> Pipeline:
    """
    Top-level Pipeline:
    1. FeatureEngineer runs on the raw DataFrame (learns ServiceArea prefix freq on train only).
    2. ColumnTransformer imputes, scales, encodes, and drops raw ServiceArea (remainder='drop').
    """
    con_numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    

    zero_fill_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler()),
    ])

    binary_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", con_numeric_transformer, CONTINUOUS_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES),
            ("zero", zero_fill_transformer, ZERO_FILL_COUNT_FEATURES),
            ("bin", binary_transformer, BINARY_FEATURES),
        ],
        remainder="drop",               # Drops raw ServiceArea after area_prefix_freq is built
        verbose_feature_names_out=False,  # Keeps clean names for SHAP (no "num__" prefix)
    )

    return Pipeline(steps=[
        ("feature_engineer", FeatureEngineer()),
        ("column_transformer", column_transformer),
    ])


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """
    Return exact output feature names in matrix column order for SHAP.
    Because verbose_feature_names_out=False on ColumnTransformer, this stays
    automatically synced even when you add or drop columns.
    """
    return fitted_preprocessor.named_steps["column_transformer"].get_feature_names_out().tolist()


def save_preprocessor(preprocessor: Pipeline, path: str) -> None:
    """Save a fitted preprocessor to disk."""
    joblib.dump(preprocessor, path)
    print(f"Preprocessor saved → {path}")


def load_preprocessor(path: str) -> ColumnTransformer:
    """Load a fitted preprocessor from disk."""
    return joblib.load(path)


def run_preprocessing(input_path: Path = RAW_DATA_PATH,
                      output_dir: Path = PROCESSED_DIR,
                      model_dir: Path = MODELS_DIR,
                      test_size: float = 0.2,
                      random_state: int = 42) -> None:
    """
    The full, run-once-per-dataset pipeline:
    raw CSV -> clean -> split -> fit preprocessor -> SMOTE (train only) -> save.

    After this runs, train.py can just load the .npy files and train.
    Re-run this any time you have a NEW raw dataset you want to train on.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print(f"Loading raw data from {input_path}...")
    df = pd.read_csv(input_path)
    if df[TARGET_COLUMN].dtype == "object":
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(TARGET_MAP)

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError(
            "Found rows with missing/unmapped Churn values after clean_raw_data(). "
            "Check that the target column only contains 'Yes'/'No' or 0/1."
        )

    y = df[TARGET_COLUMN].astype(int)
    X = prepare_dataframe(df)  # clean_raw_data()

    print(f"Dataset shape: {X.shape} | Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = get_feature_names(preprocessor)
    print(f"Encoded feature count: {len(feature_names)}")

    # print("Applying SMOTE to training data only (test set stays real-world)...")
    # smote = SMOTE(random_state=random_state)
    # X_train_balanced, y_train_balanced = smote.fit_resample(X_train_processed, y_train)
    # print(f"Train churn rate before SMOTE: {y_train.mean():.1%} -> after: {y_train_balanced.mean():.1%}")

    # Save everything train.py will need
    np.save(output_dir / "X_train.npy", X_train_processed)
    np.save(output_dir / "X_test.npy", X_test_processed)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_test.npy", y_test.values)
    pd.Series(feature_names).to_csv(output_dir / "feature_names.csv", header=["features"], index=False)
    save_preprocessor(preprocessor, str(model_dir / "preprocessor.pkl"))

    print("\n✅ Preprocessing complete. Saved:")
    for f in ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy", "feature_names.csv"]:
        print(f"  data/processed/{f}")
    print("  models/preprocessor.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full churn-data preprocessing pipeline.")
    parser.add_argument("--input", type=str, default=str(RAW_DATA_PATH),
                        help="Path to raw CSV (default: data/raw/telco-churn.csv)")
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    run_preprocessing(input_path=Path(args.input), test_size=args.test_size)
