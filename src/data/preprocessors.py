"""Data preprocessing utilities for the thermal conductivity project."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple, List, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from src.utils.logging import get_logger
from src.utils.helpers import save_model, load_model

logger = get_logger(__name__)


class ThermalDataPreprocessor:
    """
    Comprehensive preprocessor for thermal conductivity data.
    """
    
    def __init__(
        self,
        scaling_method: str = "standard",
        imputation_strategy: str = "median",
        handle_outliers: bool = True,
    ):
        """
        Initialize the preprocessor.
        
        Args:
            scaling_method: Scaling method ("standard" or "minmax").
            imputation_strategy: Strategy for handling missing values.
            handle_outliers: Whether to detect and handle outliers.
        """
        self.scaling_method = scaling_method
        self.imputation_strategy = imputation_strategy
        self.handle_outliers = handle_outliers
        self.scaler = None
        self.imputer = None
        self.is_fitted = False
        self.feature_names_ = None
    
    def fit(self, X: pd.DataFrame) -> "ThermalDataPreprocessor":
        """
        Fit the preprocessor on training data.
        
        Args:
            X: Training features.
            
        Returns:
            self
        """
        X = X.copy()
        
        # Store feature names
        self.feature_names_ = X.columns.tolist()
        
        # Create preprocessing pipeline
        self.imputer = SimpleImputer(strategy=self.imputation_strategy)
        X_imputed = self.imputer.fit_transform(X)
        
        # Fit scaler
        if self.scaling_method == "standard":
            self.scaler = StandardScaler()
        elif self.scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.scaling_method}")
        
        self.scaler.fit(X_imputed)
        self.is_fitted = True
        logger.info(f"Preprocessor fitted on {len(X)} samples")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Features to transform.
            
        Returns:
            Transformed features as DataFrame.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        X = X.copy()
        
        # Impute missing values
        X_imputed = self.imputer.transform(X)
        
        # Scale features
        X_scaled = self.scaler.transform(X_imputed)
        
        # Convert back to DataFrame
        X_transformed = pd.DataFrame(X_scaled, columns=self.feature_names_)
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Features.
            
        Returns:
            Transformed features.
        """
        return self.fit(X).transform(X)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save the fitted preprocessor."""
        save_model(self, path)
        logger.info(f"Preprocessor saved to {path}")
    
    @staticmethod
    def load(path: Union[str, Path]) -> "ThermalDataPreprocessor":
        """Load a fitted preprocessor."""
        return load_model(path)


def prepare_data(
    df: pd.DataFrame,
    target_col: str = "TC_300",
    composition_col: str = "composition",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: Optional[int] = None,
    exclude_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ThermalDataPreprocessor]:
    """
    Prepare data for modeling: split, preprocess, and scale.
    
    Args:
        df: Input DataFrame.
        target_col: Name of target column.
        composition_col: Name of composition column.
        test_size: Proportion for test set.
        val_size: Proportion for validation set.
        random_state: Random seed.
        exclude_cols: Columns to exclude from features.
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, preprocessor)
    """
    from sklearn.model_selection import train_test_split
    
    df = df.copy()
    
    # Define columns to exclude
    if exclude_cols is None:
        exclude_cols = [target_col, composition_col]
    else:
        exclude_cols.extend([target_col, composition_col])
    
    # Separate features and target
    X = df.drop(columns=exclude_cols)
    y = df[target_col]
    
    logger.info(f"Using {len(X.columns)} features: {X.columns.tolist()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
    )
    
    # Fit preprocessor on training data
    preprocessor = ThermalDataPreprocessor()
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)
    
    logger.info(f"Data prepared: train={len(X_train)}, test={len(X_test)}")
    
    return X_train, X_test, y_train, y_test, preprocessor


def remove_outliers_iqr(
    X: pd.DataFrame,
    y: pd.Series,
    columns: Optional[List[str]] = None,
    multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Remove outliers using interquartile range (IQR) method.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        columns: Columns to check for outliers. If None, check all numeric columns.
        multiplier: IQR multiplier for outlier threshold.
        
    Returns:
        Tuple of (X_cleaned, y_cleaned)
    """
    X = X.copy()
    y = y.copy()
    
    if columns is None:
        columns = X.select_dtypes(include=[np.number]).columns.tolist()
    
    mask = pd.Series([True] * len(X), index=X.index)
    
    for col in columns:
        if col not in X.columns:
            continue
        
        Q1 = X[col].quantile(0.25)
        Q3 = X[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        col_mask = (X[col] >= lower_bound) & (X[col] <= upper_bound)
        mask = mask & col_mask
    
    removed = (~mask).sum()
    logger.info(f"Removed {removed} outliers using IQR method")
    
    return X[mask], y[mask]


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Handle missing values in DataFrame.
    
    Args:
        df: Input DataFrame.
        strategy: Imputation strategy ("mean", "median", "mode", "forward_fill", "drop").
        columns: Columns to impute. If None, impute all.
        
    Returns:
        DataFrame with handled missing values.
    """
    df = df.copy()
    
    if columns is None:
        columns = df.columns
    
    for col in columns:
        if col not in df.columns:
            continue
        
        missing_count = df[col].isnull().sum()
        if missing_count == 0:
            continue
        
        if strategy == "drop":
            df = df.dropna(subset=[col])
        elif strategy == "forward_fill":
            df[col] = df[col].fillna(method='ffill')
        else:
            imputer = SimpleImputer(strategy=strategy)
            df[[col]] = imputer.fit_transform(df[[col]])
        
        logger.info(f"Imputed {missing_count} missing values in '{col}' using {strategy}")
    
    return df


def normalize_features(
    X: pd.DataFrame,
    method: str = "standard",
) -> Tuple[pd.DataFrame, Any]:
    """
    Normalize features to zero mean and unit variance (or 0-1 range).
    
    Args:
        X: Feature matrix.
        method: Normalization method ("standard" or "minmax").
        
    Returns:
        Tuple of (X_normalized, scaler)
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    X_normalized = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index,
    )
    
    logger.info(f"Features normalized using {method} method")
    
    return X_normalized, scaler
