# Contributing Guidelines

Thank you for your interest in contributing to the Thermal Conductivity Prediction project! This document provides guidelines for contributing code, documentation, and improvements.

## Getting Started

1. **Fork the Repository**: Create your own fork of the project.
2. **Clone Locally**: `git clone https://github.com/yourusername/Predictive-Modeling-on-Materials.git`
3. **Create a Branch**: `git checkout -b feature/your-feature-name`
4. **Install Development Dependencies**: `make setup` and `pip install -e ".[dev]"`

## Development Workflow

### Code Style

We follow PEP 8 standards with the following tools:
- **Black**: Code formatting (100 character line length)
- **Flake8**: Linting and style checking
- **isort**: Import sorting

Format your code:
```bash
make format
make lint
```

### Making Changes

1. Keep changes focused and atomic
2. Add tests for new functionality
3. Update docstrings and comments
4. Run tests locally: `make test`
5. Ensure all tests pass before submitting

### Testing

Write tests for all new features:

```python
# tests/test_my_feature.py
import pytest
from src.my_module import my_function

def test_my_function():
    result = my_function(input_value)
    assert result == expected_output
```

Run tests with:
```bash
pytest tests/ -v
pytest tests/ -v --cov=src  # With coverage
```

## Commit Guidelines

- Use clear, descriptive commit messages
- Start with a verb: "Add", "Fix", "Update", "Refactor", "Remove"
- Example: `Add feature for materials composition validation`
- Keep commits focused on a single logical change

## Documentation

- Update README.md if behavior changes
- Add docstrings to all functions and classes
- Update relevant documentation in `/docs`
- Use clear, concise language

### Docstring Format

Follow Google-style docstrings:

```python
def predict_thermal_conductivity(composition: str, model: str = "track_a") -> float:
    """
    Predict thermal conductivity for a given composition.
    
    Args:
        composition: Chemical composition string (e.g., "NaCl")
        model: Model to use ("track_a" or "track_b")
        
    Returns:
        Predicted thermal conductivity value at 300K
        
    Raises:
        ValueError: If composition is invalid
    """
    pass
```

## Pull Request Process

1. **Create PR against `main`** with a descriptive title
2. **Reference related issues**: "Closes #123"
3. **Describe changes**: Explain what was changed and why
4. **Include testing**: Show that tests pass
5. **Update documentation**: If needed
6. **Link related work**: Reference similar issues/PRs

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] All tests pass locally
- [ ] New tests added for new functionality
- [ ] Documentation updated
- [ ] No new dependencies added (or justified)
- [ ] Commit messages are clear

## Code Review

We appreciate constructive feedback. Reviews may include:
- Style and formatting suggestions
- Performance optimization opportunities
- Testing recommendations
- Documentation improvements

Be respectful and professional in discussions.

## Areas for Contribution

### High Priority
- [ ] Feature engineering improvements
- [ ] Model implementation and optimization
- [ ] Documentation and examples
- [ ] Bug fixes
- [ ] Test coverage

### Would Welcome
- [ ] Visualization enhancements
- [ ] Performance optimizations
- [ ] Additional datasets or examples
- [ ] Integration with external APIs
- [ ] Support for additional material properties

## Reporting Issues

Use GitHub Issues to report bugs. Include:
- Clear description of the issue
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
- Relevant error messages or logs

## Project Structure

Understanding the project layout:
```
src/
  data/         - Data loading and preprocessing
  models/       - Model implementations
  features/     - Feature engineering
  utils/        - Utilities and helpers
  visualization/ - Plotting functions
scripts/        - Standalone pipeline scripts
tests/          - Test suite
docs/           - Documentation
notebooks/      - Jupyter notebooks
```

## Questions?

- Check existing issues and documentation
- Open a GitHub Discussion
- Review related PRs and commits

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Help others learn and grow
- Focus on the ideas, not the person

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing!**
