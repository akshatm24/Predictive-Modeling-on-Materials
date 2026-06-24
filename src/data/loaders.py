"""Data loading utilities for the thermal conductivity project."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple
from pymatgen.core import Composition

from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_thermal_data(
    file_path: Union[str, Path],
    sheet_name: Union[str, int] = 0,
) -> pd.DataFrame:
    """
    Load thermal conductivity dataset from an Excel file.
    
    Args:
        file_path: Path to the Excel file.
        sheet_name: Name or index of the sheet to load.
        
    Returns:
        pd.DataFrame: Loaded dataset.
        
    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file format is not supported.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    if file_path.suffix == ".xlsx":
        df = pd.read_excel(file_path, sheet_name=sheet_name)
    elif file_path.suffix == ".csv":
        df = pd.read_csv(file_path)
    elif file_path.suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info(f"Loaded data from {file_path}")
    logger.info(f"Shape: {df.shape}, Columns: {list(df.columns)}")
    
    return df


def validate_composition(composition_str: str) -> Optional[str]:
    """
    Validate a composition string and normalize it.
    
    Args:
        composition_str: Composition string (e.g., "NaCl", "Cu2O").
        
    Returns:
        Normalized composition string if valid, None otherwise.
    """
    try:
        comp = Composition(composition_str)
        return comp.to_pretty_string()
    except Exception as e:
        logger.debug(f"Invalid composition '{composition_str}': {e}")
        return None


def clean_thermal_data(
    df: pd.DataFrame,
    composition_col: str = "composition",
    target_col: str = "TC_300",
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """
    Clean and validate thermal conductivity dataset.
    
    Args:
        df: Input DataFrame.
        composition_col: Name of composition column.
        target_col: Name of target (TC_300) column.
        drop_invalid: Whether to drop rows with invalid compositions.
        
    Returns:
        Cleaned DataFrame.
    """
    df = df.copy()
    
    # Check for required columns
    required_cols = [composition_col, target_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    logger.info(f"Starting cleaning with {len(df)} rows")
    
    # Remove rows with missing target values
    initial_count = len(df)
    df = df.dropna(subset=[target_col])
    if len(df) < initial_count:
        logger.info(f"Dropped {initial_count - len(df)} rows with missing target")
    
    # Validate compositions
    if drop_invalid:
        valid_mask = df[composition_col].apply(
            lambda x: validate_composition(str(x)) is not None
        )
        removed = (~valid_mask).sum()
        if removed > 0:
            logger.info(f"Removing {removed} rows with invalid compositions")
            df = df[valid_mask]
    
    # Remove rows with missing compositions
    df = df.dropna(subset=[composition_col])
    
    logger.info(f"Cleaning complete: {len(df)} rows remaining")
    
    return df


def check_data_quality(
    df: pd.DataFrame,
    target_col: str = "TC_300",
    composition_col: str = "composition",
) -> dict:
    """
    Check the quality of the thermal conductivity dataset.
    
    Args:
        df: DataFrame to check.
        target_col: Name of target column.
        composition_col: Name of composition column.
        
    Returns:
        Dictionary with quality metrics.
    """
    quality_metrics = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_target": df[target_col].isnull().sum(),
        "missing_composition": df[composition_col].isnull().sum(),
        "target_mean": df[target_col].mean(),
        "target_std": df[target_col].std(),
        "target_min": df[target_col].min(),
        "target_max": df[target_col].max(),
    }
    
    logger.info("Data Quality Report:")
    for key, value in quality_metrics.items():
        logger.info(f"  {key}: {value}")
    
    return quality_metrics


def get_material_groups(
    df: pd.DataFrame,
    composition_col: str = "composition",
) -> pd.Series:
    """
    Assign materials to groups based on their composition.
    
    Args:
        df: DataFrame with material compositions.
        composition_col: Name of composition column.
        
    Returns:
        pd.Series: Group assignments for each material.
    """
    def get_elements(composition_str: str) -> frozenset:
        """Extract elements from a composition string."""
        try:
            comp = Composition(composition_str)
            return frozenset(comp.elements)
        except Exception:
            return frozenset()
    
    element_sets = df[composition_col].apply(get_elements)
    
    # Create group IDs based on unique element sets
    unique_elements = element_sets.unique()
    element_to_group = {elem_set: i for i, elem_set in enumerate(unique_elements)}
    groups = element_sets.map(element_to_group)
    
    return groups


def stratified_train_test_split(
    df: pd.DataFrame,
    target_col: str = "TC_300",
    test_size: float = 0.2,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets with stratified sampling.
    
    Args:
        df: DataFrame to split.
        target_col: Name of target column for stratification.
        test_size: Proportion of data for testing.
        random_state: Random seed.
        
    Returns:
        Tuple of (train_df, test_df).
    """
    from sklearn.model_selection import train_test_split
    
    # Create stratification bins
    bins = [0, 5, 10, float('inf')]
    labels = ['Low', 'Medium', 'High']
    strata = pd.cut(df[target_col], bins=bins, labels=labels, include_lowest=True)
    
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=strata,
        random_state=random_state,
    )
    
    logger.info(f"Split data: train={len(train_df)}, test={len(test_df)}")
    
    return train_df, test_df
