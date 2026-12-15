"""CreditWise Dataset Registry."""

from src.datasets.base import DatasetConfig
from src.datasets.german_credit import GERMAN_CREDIT_CONFIG
from src.datasets.give_me_some_credit import GMSC_CONFIG

DATASET_REGISTRY: dict[str, DatasetConfig] = {
    "give_me_some_credit": GMSC_CONFIG,
    "gmsc": GMSC_CONFIG,
    "german_credit": GERMAN_CREDIT_CONFIG,
    "german": GERMAN_CREDIT_CONFIG,
}


def get_dataset_config(name: str) -> DatasetConfig:
    """Resolve a dataset configuration by name."""
    key = name.strip().lower()
    if key not in DATASET_REGISTRY:
        available = sorted({"give_me_some_credit", "german_credit"})
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}")
    return DATASET_REGISTRY[key]
