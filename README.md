# Thermal Conductivity Predictive Modeling

An end-to-end machine learning framework for predicting thermal conductivity (TC_300) of materials using composition and structural features.

## Project Overview

This project implements a comprehensive pipeline for:
- **Multi-task learning**: Regression (continuous TC_300 prediction), Classification (Low/Medium/High categories), and Dimensionality Reduction (PCA)
- **Track A**: Uses internal material descriptors and elemental properties
- **Track B**: Uses matminer-generated composition features for additional feature engineering
- **Track C**: Optional external Materials Project API integration for validation
- **Interpretability**: SHAP values, permutation importance, partial dependence plots
- **Deep Learning**: CGCNN (Crystal Graph Convolutional Neural Network) implementation
- **Hyperparameter Optimization**: Optuna-based hyperparameter tuning
- **Reproducibility**: Full end-to-end pipeline with fixed random seeds

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/akshatm24/Predictive-Modeling-on-Materials.git
cd Predictive-Modeling-on-Materials

# Install dependencies
pip install -r requirements.txt

# Or for development with extras
pip install -e ".[dev,jupyter]"
```

### 2. Prepare Data

Place your thermal conductivity dataset at:
```
data/raw/thermal_data.xlsx
```

Expected format: Excel file with columns including material composition and thermal conductivity values.

### 3. Run the Pipeline

```bash
# Run the complete end-to-end pipeline
python run_pipeline.py

# Or run individual steps
python scripts/step_data_preparation.py
python scripts/step_track_a_models.py
python scripts/step_track_b_models.py
python scripts/step_interpretability.py
python scripts/step_cgcnn.py
```

### 4. Jupyter Notebook

For interactive exploration:
```bash
jupyter notebook notebooks/01_EDA_and_Preprocessing.ipynb
```

## Project Structure

```
Predictive-Modeling-on-Materials/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── pyproject.toml                     # Project configuration
├── Makefile                           # Automation commands
├── .gitignore                         # Git ignore patterns
│
├── data/                              # Dataset directory
│   ├── raw/                           # Raw input data
│   │   └── thermal_data.xlsx         # Primary dataset
│   └── processed/                     # Processed datasets
│
├── src/                               # Main package code
│   ├── __init__.py
│   ├── data/                          # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── loaders.py                # Data loading functions
│   │   ├── preprocessors.py          # Data preprocessing pipelines
│   │   └── validators.py             # Data validation utilities
│   │
│   ├── features/                      # Feature engineering
│   │   ├── __init__.py
│   │   ├── composition.py            # Composition-based features
│   │   ├── matminer_features.py      # Matminer feature generation
│   │   └── selectors.py              # Feature selection utilities
│   │
│   ├── models/                        # Model implementations
│   │   ├── __init__.py
│   │   ├── base.py                   # Base model classes
│   │   ├── sklearn_models.py         # Sklearn-based models (Tree, Linear, etc.)
│   │   ├── cgcnn.py                  # CGCNN implementation
│   │   ├── optimization.py           # Hyperparameter optimization
│   │   └── ensembles.py              # Ensemble methods
│   │
│   ├── utils/                         # Utility functions
│   │   ├── __init__.py
│   │   ├── config.py                 # Configuration management
│   │   ├── logging.py                # Logging utilities
│   │   ├── seed.py                   # Random seed management
│   │   └── helpers.py                # General helper functions
│   │
│   └── visualization/                 # Plotting and visualization
│       ├── __init__.py
│       ├── plots.py                  # Core plotting functions
│       ├── shap_plots.py             # SHAP visualization
│       ├── comparison_plots.py       # Model comparison plots
│       └── themes.py                 # Plot themes and styling
│
├── scripts/                           # Standalone executable scripts
│   ├── run_pipeline.py               # Main end-to-end pipeline
│   ├── step_data_preparation.py      # Data loading and preprocessing
│   ├── step_track_a_models.py        # Track A modeling
│   ├── step_track_b_models.py        # Track B modeling
│   ├── step_interpretability.py      # Interpretability analysis
│   ├── step_cgcnn.py                 # CGCNN training and evaluation
│   ├── step_shap_analysis.py         # SHAP analysis
│   └── download_materials.py         # Materials Project API integration
│
├── notebooks/                         # Jupyter notebooks
│   ├── 00_setup.ipynb                # Environment setup
│   ├── 01_EDA_and_Preprocessing.ipynb # Exploratory data analysis
│   ├── 02_Track_A_Analysis.ipynb     # Track A detailed analysis
│   ├── 03_Track_B_Analysis.ipynb     # Track B detailed analysis
│   ├── 04_SHAP_Interpretability.ipynb # SHAP deep dive
│   ├── 05_Model_Comparison.ipynb     # Cross-model comparison
│   └── 06_CGCNN_Analysis.ipynb       # CGCNN results
│
├── tests/                             # Unit tests
│   ├── __init__.py
│   ├── test_data_loaders.py
│   ├── test_preprocessors.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_utils.py
│
├── outputs/                           # Generated outputs
│   ├── models/                        # Trained model artifacts
│   ├── results/                       # Prediction results
│   └── logs/                          # Execution logs
│
├── plots/                             # Generated visualizations
│   ├── eda/
│   ├── models/
│   ├── shap/
│   └── comparison/
│
├── reports/                           # Analysis reports
│   ├── METHODOLOGY.md                # Technical methodology
│   ├── RESULTS.md                    # Results summary
│   └── figures/                      # Report figures
│
└── docs/                              # Documentation
    ├── API.md                        # API documentation
    ├── CONTRIBUTING.md               # Contributing guidelines
    ├── DATASET.md                    # Dataset documentation
    └── MODELS.md                     # Model architecture details
```

## Key Features

### Data Processing
- Automatic dataset loading from Excel files
- Composition validation and normalization
- Missing value imputation strategies
- Train/test/validation splitting with group-aware sampling

### Feature Engineering
- **Track A**: Elemental properties (electronegativity, atomic mass, etc.)
- **Track B**: Matminer composition features (entropy, geometric mean radius, etc.)
- Feature scaling and normalization
- Feature selection via correlation and mutual information

### Model Training & Evaluation
- **Regression Models**: ExtraTreesRegressor, GradientBoostingRegressor, Linear/Ridge regression
- **Classification Models**: ExtraTreesClassifier, GradientBoostingClassifier
- **Dimensionality Reduction**: PCA analysis
- **Hyperparameter Optimization**: Optuna-based Bayesian optimization
- **Cross-validation**: Group KFold for temporal/categorical grouping
- **Performance Metrics**: R², MAE, RMSE for regression; Accuracy, F1, AUC for classification

### Model Interpretability
- **SHAP**: SHapley Additive exPlanations for feature importance
- **Permutation Importance**: Feature importance via permutation
- **Partial Dependence Plots**: Feature-target relationships
- **Feature Correlation**: Multicollinearity analysis

### Advanced Techniques
- **CGCNN**: Crystal Graph Convolutional Neural Networks for crystal structure data
- **Stacking Ensemble**: Combining multiple base learners
- **Physics-Informed Constraints**: Optional physics validation

### Reproducibility
- Fixed random seed (SEED=42) across all models
- Deterministic numpy/sklearn operations
- Serialized models and preprocessors
- Comprehensive logging

## Configuration

Edit `src/utils/config.py` to customize:
- Random seed
- Cross-validation folds
- Feature selection thresholds
- Model hyperparameters
- Data paths
- Output directories

Example:
```python
CONFIG = {
    'SEED': 42,
    'N_SPLITS': 5,
    'RANDOM_STATE': 42,
    'DATA_PATH': 'data/raw/thermal_data.xlsx',
    'MODELS': {
        'track_a': {
            'regressor': 'ExtraTreesRegressor',
            'classifier': 'ExtraTreesClassifier',
        },
        'track_b': {
            'regressor': 'GradientBoostingRegressor',
            'classifier': 'GradientBoostingClassifier',
        }
    }
}
```

## Usage Examples

### Load and Prepare Data

```python
from src.data.loaders import load_thermal_data
from src.data.preprocessors import prepare_data

# Load dataset
df = load_thermal_data('data/raw/thermal_data.xlsx')

# Prepare training data
X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    df, 
    target='TC_300', 
    test_size=0.2
)
```

### Train a Model

```python
from src.models.sklearn_models import TrackARegressor

# Create and train model
model = TrackARegressor(random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
score = model.score(X_test, y_test)
print(f"R² Score: {score}")
```

### Generate SHAP Explanations

```python
from src.visualization.shap_plots import generate_shap_analysis

# Generate SHAP values and plots
explainer, shap_values = generate_shap_analysis(
    model=trained_model,
    X_test=X_test,
    output_dir='plots/shap/'
)
```

### Run Full Pipeline

```bash
make pipeline
```

## Makefile Commands

```bash
# Setup
make setup              # Install dependencies
make install           # Install in editable mode

# Development
make lint              # Run code linting (black, flake8)
make format            # Auto-format code
make test              # Run test suite
make clean             # Clean build artifacts

# Pipeline
make pipeline          # Run full end-to-end pipeline
make data              # Prepare data
make models            # Train all models
make evaluate          # Evaluate models
make visualize         # Generate visualizations

# Documentation
make docs              # Build documentation
make help              # Show all available commands
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_models.py -v

# Run with coverage
pytest tests/ --cov=src
```

## Dependencies

Core dependencies:
- **numpy, pandas, scipy**: Numerical computing
- **scikit-learn**: Machine learning
- **pymatgen**: Materials science calculations
- **matminer**: Materials informatics features
- **xgboost**: Gradient boosting
- **optuna**: Hyperparameter optimization
- **shap**: Model interpretability
- **torch, torch-geometric**: Deep learning
- **matplotlib, seaborn**: Visualization

See `requirements.txt` for complete list with versions.

## System Requirements

- Python 3.8+
- 4GB+ RAM (8GB+ recommended for deep learning)
- 2GB+ disk space (for models and outputs)

## Performance Benchmarks

Expected performance on thermal conductivity dataset (Track A):
- **Regression R² Score**: 0.85-0.92
- **Classification Accuracy**: 0.75-0.85
- **Inference Time**: <1ms per sample

## Troubleshooting

### Import Errors
```bash
# Reinstall dependencies
pip install --upgrade --force-reinstall -r requirements.txt
```

### Memory Issues
```python
# Reduce batch size in config
CONFIG['BATCH_SIZE'] = 32  # Default: 64
```

### Slow Training
```python
# Enable FAST_MODE
CONFIG['FAST_MODE'] = True  # Reduces cross-validation folds
```

## Contributing

See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines on:
- Code style and formatting
- Testing requirements
- Pull request process
- Reporting issues

## Results and Reports

- **Methodology**: See [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
- **Results Summary**: See [reports/RESULTS.md](reports/RESULTS.md)
- **Final Presentation**: See [Final_Thermal_Presentation_Structured.pdf](Final_Thermal_Presentation_Structured.pdf)

## License

MIT License - see LICENSE file for details.

## Citation

If you use this work in your research, please cite:

```bibtex
@software{akshat2024thermal,
  author = {Akshat M},
  title = {Thermal Conductivity Predictive Modeling},
  year = {2024},
  url = {https://github.com/akshatm24/Predictive-Modeling-on-Materials}
}
```

## Authors

- **Akshat M** - Initial work and full pipeline implementation

## Acknowledgments

- PyMatGen team for materials science calculations
- Matminer contributors for feature engineering tools
- Scikit-learn community for machine learning algorithms
- SHAP development team for interpretability methods

## Contact

For questions, issues, or collaboration:
- GitHub Issues: [Project Issues](https://github.com/akshatm24/Predictive-Modeling-on-Materials/issues)
- Email: akshatm24@example.com

---

**Last Updated**: June 24, 2024
**Project Version**: 1.0.0
**Status**: Active Development