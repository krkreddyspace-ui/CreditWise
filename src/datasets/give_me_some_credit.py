"""Give Me Some Credit dataset configuration wrapper for the shared pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CV_FOLDS, TARGET_COLUMN
from src.data_loader import clean_raw_data, load_raw_data
from src.datasets.base import DatasetConfig
from src.feature_engineering import engineer_features, get_all_feature_names
from src.preprocessing import build_preprocessing_pipeline


def _load_gmsc(filepath: Path | None = None) -> pd.DataFrame:
    df = clean_raw_data(load_raw_data(filepath))
    return engineer_features(df)


GMSC_CONFIG = DatasetConfig(
    name="give_me_some_credit",
    target_column=TARGET_COLUMN,
    numeric_features=get_all_feature_names(),
    categorical_features=[],
    protected_attributes=["age", "NumberOfDependents"],
    cv_folds=CV_FOLDS,
    cv_repeats=1,
    loader_fn=_load_gmsc,
    preprocessor_fn=lambda: build_preprocessing_pipeline(scale_features=True),
)
