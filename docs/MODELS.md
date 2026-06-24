# Model Architecture and Implementation

## Overview

The project implements multiple machine learning approaches for thermal conductivity prediction:

### Track A: Internal Descriptors
Uses fundamental material properties and elemental features.

**Models:**
- **ExtraTreesRegressor**: Regression model using extremely randomized trees
- **ExtraTreesClassifier**: Classification into Low/Medium/High categories
- **PCA**: Dimensionality reduction and variance analysis

**Typical Performance:**
- Regression R² Score: 0.85-0.92
- Classification Accuracy: 0.75-0.85
- Feature Count: 30-50

### Track B: Matminer Features
Leverages composition-based features from matminer library.

**Models:**
- **GradientBoostingRegressor**: Gradient boosting for continuous predictions
- **GradientBoostingClassifier**: Classification with gradient boosting
- **Feature Engineering**: Automatic composition feature generation

**Typical Performance:**
- Regression R² Score: 0.80-0.90
- Classification Accuracy: 0.70-0.82
- Feature Count: 100+

### Track C: External Validation (Optional)
Integration with Materials Project API for cross-validation.

### Deep Learning: CGCNN
Crystal Graph Convolutional Neural Networks for structure-based prediction.

**Architecture:**
- Graph convolution layers: 3
- Hidden dimensions: 64
- Training epochs: 100
- Batch size: 32

## Model Hyperparameters

### Track A Defaults
```python
ExtraTreesRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
)
```

### Track B Defaults
```python
GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=5,
    random_state=42,
)
```

## Hyperparameter Optimization

The project uses **Optuna** for Bayesian hyperparameter optimization.

**Configuration:**
- Number of trials: 50 (default, 10 in FAST_MODE)
- Sampler: Tree-structured Parzen Estimator (TPE)
- Optimization timeout: 3600 seconds
- Objective metric: Validation R² score

### Optimization Example
```python
from src.models.optimization import optimize_hyperparameters

best_params = optimize_hyperparameters(
    X_train, y_train,
    model_type="GradientBoostingRegressor",
    n_trials=50,
)
```

## Model Interpretability

### SHAP (SHapley Additive exPlanations)
Provides unified measure of feature importance:
- **Beeswarm plots**: Distribution of feature impacts
- **Waterfall plots**: Individual prediction explanations
- **Dependence plots**: Feature-target relationships
- **Force plots**: Additive feature contributions

Configuration:
```python
SHAP_SAMPLE_SIZE = 100          # Samples for explanation
SHAP_BACKGROUND_SIZE = 50        # Background dataset size
```

### Permutation Importance
Alternative importance metric based on feature permutation.

### Partial Dependence Plots (PDP)
Shows marginal effect of each feature on predictions.

## Cross-Validation Strategy

**Group K-Fold Cross-Validation:**
- Number of folds: 5 (default) or 3 (FAST_MODE)
- Respects material groupings
- Prevents data leakage

**Stratified Splitting:**
- TC_300 categorized into Low/Medium/High
- Ensures balanced distribution across splits

## Ensemble Methods

### Stacking Ensemble
Combines multiple base learners:
- Level 0: ExtraTreesRegressor, GradientBoostingRegressor, LinearRegression
- Level 1: RidgeCV meta-learner

### Voting Ensemble
Simple averaging or weighted voting of model predictions.

## Evaluation Metrics

### Regression
- **R² Score**: Coefficient of determination
- **MAE**: Mean absolute error
- **RMSE**: Root mean squared error
- **MAPE**: Mean absolute percentage error

### Classification
- **Accuracy**: Overall correctness
- **Precision/Recall**: Per-class performance
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown

## Model Persistence

### Saving Models
```python
from src.utils import save_model

save_model(trained_model, "outputs/models/model_final.pkl")
```

### Loading Models
```python
from src.utils import load_model

model = load_model("outputs/models/model_final.pkl")
```

## Production Considerations

### Inference Performance
- Expected latency: <1ms per sample
- Batch inference supported
- GPU acceleration available for CGCNN

### Model Validation
- Cross-validation scores reported
- Test set evaluation
- External validation with Materials Project

### Model Monitoring
- Track prediction confidence
- Monitor feature distributions
- Alert on out-of-distribution inputs

---

For implementation details, see source code in `src/models/`
