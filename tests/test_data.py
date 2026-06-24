"""Tests for data loading and preprocessing."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.data import loaders, preprocessors
from src.utils import Config


class TestDataLoaders:
    """Tests for data loading functions."""
    
    def test_validate_composition_valid(self):
        """Test validation of valid compositions."""
        compositions = ["NaCl", "Cu2O", "MgO", "Al2O3"]
        
        for comp in compositions:
            result = loaders.validate_composition(comp)
            assert result is not None, f"Valid composition {comp} was rejected"
    
    def test_validate_composition_invalid(self):
        """Test validation of invalid compositions."""
        invalid_compositions = ["ABC", "XYZ", "!!!"]
        
        for comp in invalid_compositions:
            result = loaders.validate_composition(comp)
            assert result is None, f"Invalid composition {comp} was accepted"
    
    def test_check_data_quality(self):
        """Test data quality check function."""
        # Create dummy data
        df = pd.DataFrame({
            "composition": ["NaCl", "Cu2O", "MgO"],
            "TC_300": [5.5, 3.2, 45.0],
        })
        
        quality = loaders.check_data_quality(df)
        
        assert quality["total_rows"] == 3
        assert quality["missing_target"] == 0
        assert quality["missing_composition"] == 0


class TestPreprocessors:
    """Tests for preprocessing functions."""
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = preprocessors.ThermalDataPreprocessor(
            scaling_method="standard",
            imputation_strategy="median",
        )
        
        assert preprocessor.scaling_method == "standard"
        assert preprocessor.imputation_strategy == "median"
        assert not preprocessor.is_fitted
    
    def test_preprocessor_fit_transform(self):
        """Test preprocessor fit and transform."""
        # Create dummy data
        X = pd.DataFrame({
            "feature1": [1.0, 2.0, 3.0, 4.0],
            "feature2": [10.0, 20.0, 30.0, 40.0],
        })
        
        preprocessor = preprocessors.ThermalDataPreprocessor()
        X_transformed = preprocessor.fit_transform(X)
        
        assert X_transformed.shape == X.shape
        assert preprocessor.is_fitted
        # Check that features are scaled (approximately centered)
        assert np.abs(X_transformed.mean().mean()) < 0.01
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        df = pd.DataFrame({
            "col1": [1.0, 2.0, np.nan, 4.0],
            "col2": [10.0, np.nan, 30.0, 40.0],
        })
        
        df_imputed = preprocessors.handle_missing_values(
            df,
            strategy="median",
        )
        
        assert df_imputed.isnull().sum().sum() == 0


class TestRemoveOutliers:
    """Tests for outlier removal."""
    
    def test_remove_outliers_iqr(self):
        """Test IQR-based outlier removal."""
        # Create data with outliers
        normal_data = np.random.normal(100, 15, 100)
        outliers = np.array([500, 600])
        data = np.concatenate([normal_data, outliers])
        
        X = pd.DataFrame({"feature": data})
        y = pd.Series(np.random.random(len(data)))
        
        X_clean, y_clean = preprocessors.remove_outliers_iqr(X, y)
        
        # Should remove the two extreme outliers
        assert len(X_clean) < len(X)
        assert max(X_clean["feature"]) < 500


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
