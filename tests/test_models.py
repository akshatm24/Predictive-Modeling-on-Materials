"""Tests for model implementations."""

import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from src.models.base import RegressionModel, ClassificationModel


class TestRegressionModel:
    """Tests for regression model base class."""
    
    @pytest.fixture
    def dummy_data(self):
        """Create dummy training data."""
        X = pd.DataFrame({
            "feature1": np.random.random(100),
            "feature2": np.random.random(100),
        })
        y = pd.Series(X["feature1"] * 2 + X["feature2"] * 3 + np.random.normal(0, 0.1, 100))
        return X, y
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = RegressionModel("TestModel", random_state=42)
        
        assert model.name == "TestModel"
        assert model.random_state == 42
        assert not model.is_trained
    
    def test_model_fit(self, dummy_data):
        """Test model fitting."""
        X, y = dummy_data
        
        # Create a simple model for testing
        sklearn_model = ExtraTreesRegressor(n_estimators=10, random_state=42)
        model = RegressionModel("TestModel", random_state=42)
        model.model = sklearn_model
        
        model.fit(X, y)
        
        assert model.is_trained


class TestModelEvaluation:
    """Tests for model evaluation functions."""
    
    def test_evaluate_regression(self):
        """Test regression evaluation metrics."""
        model = RegressionModel("TestModel")
        
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.0, 2.9, 4.2, 4.8])
        
        metrics = model.evaluate_regression(y_true, y_pred)
        
        assert "r2_score" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "mape" in metrics
        
        # Check that metrics are reasonable
        assert -1 <= metrics["r2_score"] <= 1
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
