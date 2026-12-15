"""Dataset abstraction for CreditWise multi-dataset training & evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration describing a credit-risk dataset for the shared pipeline."""

    name: str
    target_column: str
    numeric_features: list[str]
    categorical_features: list[str]
    protected_attributes: list[str]
    cv_folds: int
    cv_repeats: int
    loader_fn: Callable[[Path | None], pd.DataFrame]
    preprocessor_fn: Callable[[], ColumnTransformer]

    @property
    def feature_columns(self) -> list[str]:
        return list(self.numeric_features) + list(self.categorical_features)
