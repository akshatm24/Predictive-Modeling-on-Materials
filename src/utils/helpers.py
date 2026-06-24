"""General helper functions and utilities."""

import logging
from pathlib import Path
from typing import Union, Tuple, Optional, List, Any
import pandas as pd
import numpy as np


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Path to the directory.
        
    Returns:
        Path: The directory path as a Path object.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """
    Get or create a logger instance.
    
    Args:
        name: Logger name (usually __name__).
        log_file: Optional file path to log to.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    from src.utils.config import Config
    
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(getattr(logging, Config.LOG_LEVEL))
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(getattr(logging, Config.LOG_LEVEL))
        formatter = logging.Formatter(Config.LOG_FORMAT)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # File handler if specified
        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setLevel(getattr(logging, Config.LOG_LEVEL))
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    
    return logger


def timer(func):
    """Decorator to measure function execution time."""
    import time
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(__name__)
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        logger.info(f"{func.__name__} took {elapsed:.2f} seconds")
        return result
    
    return wrapper


def save_dataframe(df: pd.DataFrame, path: Union[str, Path], **kwargs) -> None:
    """
    Save a DataFrame with automatic format detection.
    
    Args:
        df: DataFrame to save.
        path: Output file path (.csv or .parquet).
        **kwargs: Additional arguments for the save method.
    """
    path = Path(path)
    ensure_directory(path.parent)
    
    if path.suffix == ".csv":
        df.to_csv(path, index=False, **kwargs)
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def load_dataframe(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a DataFrame with automatic format detection.
    
    Args:
        path: Input file path (.csv, .parquet, or .xlsx).
        
    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    path = Path(path)
    
    if path.suffix == ".csv":
        return pd.read_csv(path)
    elif path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".xlsx":
        return pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def train_test_split_with_groups(
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series] = None,
    test_size: float = 0.2,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets, optionally respecting group structure.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        groups: Optional group labels for group-aware splitting.
        test_size: Proportion of data for testing.
        random_state: Random seed.
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    from sklearn.model_selection import train_test_split, GroupShuffleSplit
    
    if groups is None:
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
        )
    else:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        )
        train_idx, test_idx = next(splitter.split(X, y, groups))
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def save_model(model: Any, path: Union[str, Path]) -> None:
    """
    Save a model using joblib.
    
    Args:
        model: Model object to save.
        path: Output file path.
    """
    import joblib
    path = Path(path)
    ensure_directory(path.parent)
    joblib.dump(model, path)


def load_model(path: Union[str, Path]) -> Any:
    """
    Load a model using joblib.
    
    Args:
        path: Input file path.
        
    Returns:
        Loaded model object.
    """
    import joblib
    return joblib.load(path)


def check_missing_values(df: pd.DataFrame) -> None:
    """
    Print a summary of missing values in a DataFrame.
    
    Args:
        df: DataFrame to check.
    """
    missing = df.isnull().sum()
    if missing.sum() > 0:
        logger = get_logger(__name__)
        logger.warning("Missing values found:")
        logger.warning(missing[missing > 0])
    else:
        print("No missing values found.")


def correlation_analysis(df: pd.DataFrame, threshold: float = 0.95) -> List[Tuple[str, str]]:
    """
    Find highly correlated feature pairs.
    
    Args:
        df: DataFrame with numerical features.
        threshold: Correlation threshold.
        
    Returns:
        List of tuples of highly correlated feature pairs.
    """
    corr_matrix = df.corr().abs()
    
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    # Find features with correlation greater than threshold
    to_drop = [
        (col, upper[col][upper[col] > threshold].index.tolist())
        for col in upper.columns
        if any(upper[col] > threshold)
    ]
    
    return to_drop


def create_summary_table(
    results: dict,
    metrics: List[str],
) -> pd.DataFrame:
    """
    Create a summary table from model results.
    
    Args:
        results: Dictionary of model results.
        metrics: List of metric names.
        
    Returns:
        pd.DataFrame: Summary table.
    """
    summary_data = []
    for model_name, model_results in results.items():
        row = {"Model": model_name}
        for metric in metrics:
            row[metric] = model_results.get(metric, np.nan)
        summary_data.append(row)
    
    return pd.DataFrame(summary_data)
