"""Base model classes and utilities."""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Any
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from src.utils.logging import get_logger

logger = get_logger(__name__)


class BaseModel(ABC):
    """Abstract base class for all models."""
    
    def __init__(self, name: str, random_state: Optional[int] = None):
        """
        Initialize base model.
        
        Args:
            name: Model name.
            random_state: Random seed for reproducibility.
        """
        self.name = name
        self.random_state = random_state
        self.model = None
        self.is_trained = False
    
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseModel":
        """Train the model."""
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        pass
    
    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict:
        """
        Evaluate regression model.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        metrics = {
            "r2_score": r2_score(y_true, y_pred),
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mape": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        }
        
        logger.info(f"{self.name} Regression Metrics:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict:
        """
        Evaluate classification model.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
        }
        
        logger.info(f"{self.name} Classification Metrics:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
        
        return metrics


class RegressionModel(BaseModel):
    """Base class for regression models."""
    
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RegressionModel":
        """Train the regression model."""
        logger.info(f"Training {self.name} on {len(X_train)} samples")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Calculate R² score."""
        predictions = self.predict(X)
        return r2_score(y, predictions)


class ClassificationModel(BaseModel):
    """Base class for classification models."""
    
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClassificationModel":
        """Train the classification model."""
        logger.info(f"Training {self.name} on {len(X_train)} samples")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Calculate accuracy score."""
        predictions = self.predict(X)
        return accuracy_score(y, predictions)
