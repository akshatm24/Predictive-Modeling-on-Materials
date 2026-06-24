"""Feature engineering utilities for composition-based features."""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

from src.utils.logging import get_logger

logger = get_logger(__name__)


def generate_matminer_features(
    compositions: pd.Series,
    property_set: str = "magpie",
) -> pd.DataFrame:
    """
    Generate composition-based features using matminer.
    
    Args:
        compositions: Series of composition strings.
        property_set: Element property set ("magpie", "oliynyk", etc.)
        
    Returns:
        DataFrame with composition features.
    """
    logger.info(f"Generating matminer features using {property_set} property set")
    
    try:
        featurizer = ElementProperty.from_preset(property_set)
        
        features_list = []
        for comp_str in compositions:
            try:
                comp = Composition(comp_str)
                features = featurizer.featurize(comp)
                features_list.append(features)
            except Exception as e:
                logger.warning(f"Could not featurize {comp_str}: {e}")
                features_list.append([np.nan] * len(featurizer.feature_labels()))
        
        feature_df = pd.DataFrame(
            features_list,
            columns=featurizer.feature_labels(),
        )
        
        logger.info(f"Generated {len(feature_df.columns)} features from matminer")
        return feature_df
    
    except Exception as e:
        logger.error(f"Error generating matminer features: {e}")
        raise


def select_k_best_features(
    X: pd.DataFrame,
    y: pd.Series,
    k: int = 20,
    method: str = "mutual_info",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Select k best features using statistical tests.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        k: Number of features to select.
        method: Selection method ("mutual_info", "f_score", "correlation").
        
    Returns:
        Tuple of (selected_features, feature_names)
    """
    from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
    
    logger.info(f"Selecting {k} best features using {method} method")
    
    if method == "mutual_info":
        selector = SelectKBest(score_func=mutual_info_regression, k=k)
    elif method == "f_score":
        selector = SelectKBest(score_func=f_regression, k=k)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_selected = selector.fit_transform(X, y)
    selected_cols = X.columns[selector.get_support()].tolist()
    
    logger.info(f"Selected features: {selected_cols}")
    
    return pd.DataFrame(X_selected, columns=selected_cols), selected_cols


def correlation_matrix_analysis(
    X: pd.DataFrame,
    threshold: float = 0.95,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove highly correlated features.
    
    Args:
        X: Feature matrix.
        threshold: Correlation threshold for removal.
        
    Returns:
        Tuple of (reduced_features, dropped_features)
    """
    logger.info(f"Analyzing correlations (threshold={threshold})")
    
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    dropped = [col for col in upper.columns if any(upper[col] > threshold)]
    kept = [col for col in X.columns if col not in dropped]
    
    logger.info(f"Dropping {len(dropped)} highly correlated features")
    
    return X[kept], dropped
