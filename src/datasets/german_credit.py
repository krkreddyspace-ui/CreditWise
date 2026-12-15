"""UCI Statlog German Credit dataset loader & preprocessing configuration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RAW_DATA_DIR, TARGET_COLUMN
from src.datasets.base import DatasetConfig

GERMAN_CREDIT_FILE = RAW_DATA_DIR / "german.data"

GERMAN_NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

GERMAN_CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status_sex",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

GERMAN_RAW_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_rate_pct",
    "personal_status_sex",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "raw_target",
]

# UCI A9* codes conflate marital status and sex:
# A91: male divorced/separated, A92: female divorced/separated/married,
# A93: male single, A94: male married/widowed, A95: female single
_SEX_CODE_MAP = {
    "A91": "Male (A91/A93/A94)",
    "A93": "Male (A91/A93/A94)",
    "A94": "Male (A91/A93/A94)",
    "A92": "Female (A92/A95)",
    "A95": "Female (A92/A95)",
}


def load_german_credit(filepath: Path | None = None) -> pd.DataFrame:
    """Load UCI Statlog German Credit data and map target so 1 = bad/default, 0 = good."""
    path = Path(filepath) if filepath is not None else GERMAN_CREDIT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"German Credit dataset not found at {path}. "
            "Download 'german.data' from UCI ML Repository (see data/README.md)."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_RAW_COLUMNS)
    # UCI encodes 1 = Good, 2 = Bad; map to 0 = Good, 1 = Default/Bad
    df[TARGET_COLUMN] = df["raw_target"].map({1: 0, 2: 1}).astype(int)
    df = df.drop(columns=["raw_target"])
    return df


def extract_german_sex_group(series: pd.Series) -> pd.Series:
    """Map UCI personal_status_sex codes (A91-A95) to labelled sex/marital groups."""
    return series.map(_SEX_CODE_MAP).fillna("Unknown")


def build_german_credit_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for German Credit numeric + categorical features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, GERMAN_NUMERIC_FEATURES),
            ("cat", cat_pipe, GERMAN_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


GERMAN_CREDIT_CONFIG = DatasetConfig(
    name="german_credit",
    target_column=TARGET_COLUMN,
    numeric_features=GERMAN_NUMERIC_FEATURES,
    categorical_features=GERMAN_CATEGORICAL_FEATURES,
    protected_attributes=["age", "personal_status_sex"],
    cv_folds=5,
    cv_repeats=5,
    loader_fn=load_german_credit,
    preprocessor_fn=build_german_credit_preprocessor,
)
