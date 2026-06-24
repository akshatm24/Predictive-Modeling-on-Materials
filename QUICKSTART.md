# Quick Start Guide

Get the thermal conductivity prediction pipeline running in 5 minutes!

## 1. Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- 4GB RAM minimum (8GB recommended)

## 2. Installation

```bash
# Clone the repository
git clone https://github.com/akshatm24/Predictive-Modeling-on-Materials.git
cd Predictive-Modeling-on-Materials

# Install dependencies
pip install -r requirements.txt

# Or install with development tools
pip install -e ".[dev,jupyter]"
```

## 3. Prepare Your Data

Place your thermal conductivity dataset at:
```
data/raw/thermal_data.xlsx
```

Required columns:
- `composition`: Material composition (e.g., "NaCl", "Cu2O")
- `TC_300`: Thermal conductivity at 300K in W/m-K

Example format:
```
composition | TC_300
NaCl        | 5.5
Cu2O        | 3.2
MgO         | 45.0
```

## 4. Run the Pipeline

### Option A: Full Pipeline
```bash
python run_pipeline.py
```

This runs all steps:
1. Data preparation and validation
2. Track A model training (internal descriptors)
3. Track B model training (matminer features)
4. Model interpretability analysis
5. SHAP explanations

### Option B: Step-by-Step with Make
```bash
# Prepare data
make data

# Train models
make models

# Evaluate and visualize
make evaluate
make visualize
```

### Option C: Individual Scripts
```bash
# Data preparation
python scripts/step_data_preparation.py

# Model training
python scripts/step_track_a_models.py
python scripts/step_track_b_models.py

# Analysis
python scripts/step_interpretability.py
python scripts/step_shap_analysis.py
```

## 5. View Results

After running the pipeline, check:

- **Models**: `outputs/models/`
- **Results**: `outputs/results/`
- **Plots**: `plots/`
- **Reports**: `reports/`
- **Logs**: `outputs/logs/`

## 6. Interactive Analysis

Explore results in Jupyter notebooks:

```bash
jupyter notebook notebooks/01_EDA_and_Preprocessing.ipynb
```

## 7. Configuration

Customize behavior by editing `src/utils/config.py`:

```python
# Number of cross-validation folds
N_SPLITS = 5

# Random seed for reproducibility
SEED = 42

# Number of trials for hyperparameter optimization
OPTUNA_N_TRIALS = 50
```

## 8. Python API Usage

Use the package in your own code:

```python
from src.utils import set_seed, get_logger
from src.data import load_thermal_data, prepare_data
from src.models.base import RegressionModel

# Setup
set_seed(42)
logger = get_logger(__name__)

# Load and prepare data
df = load_thermal_data("data/raw/thermal_data.xlsx")
X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

logger.info(f"Training on {len(X_train)} samples")
logger.info(f"Testing on {len(X_test)} samples")
```

## 9. Troubleshooting

### Missing dependencies
```bash
pip install --upgrade --force-reinstall -r requirements.txt
```

### Data file not found
```
Error: Data file not found at data/raw/thermal_data.xlsx
```
Ensure you've placed thermal_data.xlsx in the data/raw/ directory.

### Slow execution
Enable FAST_MODE:
```python
# In src/utils/config.py
FAST_MODE = True  # Uses fewer cross-validation folds
```

### Memory issues
Reduce batch size in config:
```python
CGCNN_BATCH_SIZE = 16  # Smaller batches
```

## 10. Next Steps

- [ ] Read the [main README](README.md) for complete documentation
- [ ] Check [CONTRIBUTING.md](docs/CONTRIBUTING.md) for development guidelines
- [ ] Review [MODELS.md](docs/MODELS.md) for model architecture details
- [ ] Explore notebooks in `notebooks/` directory
- [ ] Submit issues or PRs to improve the project

## Getting Help

- Check [FAQ in README](README.md#troubleshooting)
- Review [documentation](docs/)
- Open a [GitHub Issue](https://github.com/akshatm24/Predictive-Modeling-on-Materials/issues)
- Check existing [GitHub Discussions](https://github.com/akshatm24/Predictive-Modeling-on-Materials/discussions)

## Additional Commands

```bash
# Run tests
make test

# Format code
make format

# Check code style
make lint

# Clean up artifacts
make clean

# View all commands
make help
```

## Performance Benchmarks

Expected results on thermal conductivity dataset:
- Regression R² Score: **0.85-0.92**
- Classification Accuracy: **0.75-0.85**
- Inference Time: **<1ms per sample**

---

**Ready to go!** Questions? See [README.md](README.md) or open an issue.
