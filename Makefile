.PHONY: help setup install lint format test clean pipeline data models evaluate visualize docs

PYTHON := python3
PIP := pip3

help:
	@echo "Thermal Conductivity Prediction - Available Commands"
	@echo "======================================================"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make setup              - Install dependencies"
	@echo "  make install            - Install package in editable mode"
	@echo ""
	@echo "Development:"
	@echo "  make lint               - Run code linting (flake8)"
	@echo "  make format             - Auto-format code (black)"
	@echo "  make test               - Run test suite"
	@echo "  make clean              - Clean build artifacts and cache"
	@echo ""
	@echo "Pipeline:"
	@echo "  make pipeline           - Run full end-to-end pipeline"
	@echo "  make data               - Prepare and preprocess data"
	@echo "  make models             - Train all models"
	@echo "  make evaluate           - Evaluate trained models"
	@echo "  make visualize          - Generate visualizations"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs               - Build documentation"
	@echo "  make help               - Show this help message"

setup:
	@echo "Installing dependencies..."
	$(PIP) install -r requirements.txt
	@echo "Dependencies installed successfully"

install:
	@echo "Installing package in editable mode..."
	$(PIP) install -e .
	@echo "Package installed successfully"

lint:
	@echo "Running flake8 linter..."
	$(PYTHON) -m flake8 src/ scripts/ tests/ --max-line-length=100 --extend-ignore=E203,W503
	@echo "Linting complete"

format:
	@echo "Formatting code with black..."
	$(PYTHON) -m black src/ scripts/ tests/ --line-length=100
	@echo "Code formatted successfully"

test:
	@echo "Running tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short
	@echo "Tests complete"

test-coverage:
	@echo "Running tests with coverage..."
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=html
	@echo "Coverage report generated in htmlcov/index.html"

clean:
	@echo "Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".coverage" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .eggs/
	@echo "Cleanup complete"

data:
	@echo "Preparing data..."
	$(PYTHON) scripts/step_data_preparation.py
	@echo "Data preparation complete"

models: data
	@echo "Training models..."
	$(PYTHON) scripts/step_track_a_models.py
	$(PYTHON) scripts/step_track_b_models.py
	@echo "Model training complete"

evaluate:
	@echo "Evaluating models..."
	$(PYTHON) scripts/step_interpretability.py
	@echo "Model evaluation complete"

visualize:
	@echo "Generating visualizations..."
	$(PYTHON) scripts/step_shap_analysis.py
	@echo "Visualization generation complete"

pipeline: setup data models evaluate visualize
	@echo ""
	@echo "=========================================="
	@echo "Full pipeline execution complete!"
	@echo "=========================================="
	@echo "Results saved to:"
	@echo "  - outputs/models/"
	@echo "  - outputs/results/"
	@echo "  - plots/"
	@echo "  - reports/"

docs:
	@echo "Building documentation..."
	@mkdir -p docs/html
	@echo "Documentation build complete"

notebook:
	@echo "Starting Jupyter notebook server..."
	$(PYTHON) -m jupyter notebook notebooks/

check: lint test
	@echo "All checks passed!"

.DEFAULT_GOAL := help
