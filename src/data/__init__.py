"""Data loading and preprocessing package."""

from src.data.loaders import (
    load_thermal_data,
    validate_composition,
    clean_thermal_data,
    check_data_quality,
    get_material_groups,
    stratified_train_test_split,
)
from src.data.preprocessors import (
    ThermalDataPreprocessor,
    prepare_data,
    remove_outliers_iqr,
    handle_missing_values,
    normalize_features,
)

__all__ = [
    # Loaders
    "load_thermal_data",
    "validate_composition",
    "clean_thermal_data",
    "check_data_quality",
    "get_material_groups",
    "stratified_train_test_split",
    # Preprocessors
    "ThermalDataPreprocessor",
    "prepare_data",
    "remove_outliers_iqr",
    "handle_missing_values",
    "normalize_features",
]
