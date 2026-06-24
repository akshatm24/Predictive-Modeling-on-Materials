"""Configuration management for the thermal conductivity project."""

from pathlib import Path
from typing import Dict, Any, Optional

# Project root detection
PROJECT_ROOT = Path(__file__).parent.parent.parent


class Config:
    """Central configuration class for all project settings."""

    # Random seed for reproducibility
    SEED = 42
    RANDOM_STATE = 42

    # Data configuration
    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "thermal_data.xlsx"
    PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"
    
    # Output directories
    MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
    RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
    PLOTS_DIR = PROJECT_ROOT / "plots"
    REPORTS_DIR = PROJECT_ROOT / "reports"
    LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"

    # Create directories if they don't exist
    for directory in [PROCESSED_DATA_PATH, MODELS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Cross-validation configuration
    FAST_MODE = False  # Set to True for faster testing (fewer folds)
    N_SPLITS = 3 if FAST_MODE else 5
    TEST_SIZE = 0.2
    VAL_SIZE = 0.1

    # Feature engineering
    FEATURE_SELECTION_METHOD = "mutual_info"  # "correlation", "mutual_info", or None
    K_FEATURES_TO_SELECT = None  # None means keep all
    CORRELATION_THRESHOLD = 0.95  # For dropping highly correlated features

    # Model hyperparameters - Track A (internal descriptors)
    TRACK_A_REGRESSOR_PARAMS = {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": SEED,
        "n_jobs": -1,
    }

    TRACK_A_CLASSIFIER_PARAMS = {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": SEED,
        "n_jobs": -1,
    }

    # Model hyperparameters - Track B (matminer features)
    TRACK_B_REGRESSOR_PARAMS = {
        "n_estimators": 150,
        "learning_rate": 0.1,
        "max_depth": 5,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": SEED,
    }

    TRACK_B_CLASSIFIER_PARAMS = {
        "n_estimators": 150,
        "learning_rate": 0.1,
        "max_depth": 5,
        "min_samples_split": 5,
        "random_state": SEED,
    }

    # Optimization configuration
    OPTUNA_N_TRIALS = 50 if not FAST_MODE else 10
    OPTUNA_TIMEOUT = 3600  # seconds
    OPTUNA_SAMPLER = "TPE"  # Tree-structured Parzen Estimator

    # SHAP configuration
    SHAP_SAMPLE_SIZE = 100  # Number of samples for SHAP explanation
    SHAP_BACKGROUND_SIZE = 50  # Size of background dataset for SHAP

    # CGCNN configuration
    CGCNN_BATCH_SIZE = 32
    CGCNN_EPOCHS = 100
    CGCNN_LEARNING_RATE = 0.001
    CGCNN_HIDDEN_DIM = 64
    CGCNN_NUM_CONVS = 3

    # Logging configuration
    LOG_LEVEL = "INFO"  # "DEBUG", "INFO", "WARNING", "ERROR"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Classification thresholds
    TC_CLASSIFICATION_BINS = [0, 5, 10, float('inf')]  # Low, Medium, High
    TC_CLASSIFICATION_LABELS = ["Low", "Medium", "High"]

    # API keys (for Track C - optional)
    MP_API_KEY: Optional[str] = None  # Set via environment variable
    MPDS_API_KEY: Optional[str] = None  # Set via environment variable

    # Runtime flags
    RUN_TRACK_A = True
    RUN_TRACK_B = True
    RUN_TRACK_C = False  # Requires API keys
    RUN_CGCNN = False  # GPU recommended
    RUN_SHAP = True
    RUN_INTERPRETABILITY = True

    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            key: getattr(cls, key)
            for key in dir(cls)
            if not key.startswith("_") and key.isupper()
        }

    @classmethod
    def update(cls, **kwargs) -> None:
        """Update configuration values."""
        for key, value in kwargs.items():
            if hasattr(cls, key):
                setattr(cls, key, value)
            else:
                raise ValueError(f"Unknown configuration key: {key}")

    @classmethod
    def validate(cls) -> bool:
        """Validate configuration."""
        # Check if data path exists (warn but don't fail)
        if not cls.DATA_PATH.exists():
            print(f"Warning: Data file not found at {cls.DATA_PATH}")
            print("Please place thermal_data.xlsx in data/raw/")
            return False
        return True


# Default configuration instance
DEFAULT_CONFIG = Config()


def get_config() -> Config:
    """Get the current configuration."""
    return Config()


if __name__ == "__main__":
    config = get_config()
    print("Project Configuration:")
    print("-" * 50)
    for key, value in config.to_dict().items():
        if not isinstance(value, Path):
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value.name}")
