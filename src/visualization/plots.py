"""Visualization utilities for plots and charts."""

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Union

from src.utils.logging import get_logger

logger = get_logger(__name__)


def set_plot_style(style: str = "whitegrid", palette: str = "husl") -> None:
    """
    Set consistent matplotlib and seaborn styling.
    
    Args:
        style: Seaborn style ("whitegrid", "darkgrid", "white", "dark").
        palette: Color palette to use.
    """
    sns.set_style(style)
    sns.set_palette(palette)
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["font.size"] = 10
    logger.info(f"Plot style set to {style} with {palette} palette")


def save_plot(
    fig: plt.Figure,
    path: Union[str, Path],
    dpi: int = 300,
    bbox_inches: str = "tight",
) -> None:
    """
    Save a matplotlib figure.
    
    Args:
        fig: Figure object to save.
        path: Output path.
        dpi: Resolution in dots per inch.
        bbox_inches: Bounding box setting.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    logger.info(f"Plot saved to {path}")


def plot_predictions_vs_actual(
    y_true: list,
    y_pred: list,
    title: str = "Predictions vs Actual",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Create a predictions vs actual plot.
    
    Args:
        y_true: True values.
        y_pred: Predicted values.
        title: Plot title.
        save_path: Optional path to save the plot.
        
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(y_true, y_pred, alpha=0.6)
    ax.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], "r--", lw=2)
    
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    
    if save_path:
        save_plot(fig, save_path)
    
    return fig


def plot_feature_importance(
    importances: dict,
    title: str = "Feature Importance",
    top_n: int = 20,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Create a feature importance plot.
    
    Args:
        importances: Dictionary of feature names and importance scores.
        title: Plot title.
        top_n: Number of top features to display.
        save_path: Optional path to save the plot.
        
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sort and select top features
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, scores = zip(*sorted_imp)
    
    ax.barh(features, scores)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.invert_yaxis()
    
    if save_path:
        save_plot(fig, save_path)
    
    return fig
