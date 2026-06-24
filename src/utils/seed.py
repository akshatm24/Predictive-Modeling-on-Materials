"""Random seed management for reproducibility."""

import numpy as np
import random
from typing import Optional


def set_seed(seed: Optional[int] = None) -> None:
    """
    Set random seed for all libraries to ensure reproducibility.
    
    Args:
        seed: Random seed value. If None, uses default from config.
    """
    if seed is None:
        from src.utils.config import Config
        seed = Config.SEED
    
    # Set seed for standard random module
    random.seed(seed)
    
    # Set seed for NumPy
    np.random.seed(seed)
    
    # Set seed for scikit-learn
    import sklearn
    sklearn.utils.check_random_state(seed)
    
    # Set seed for PyTorch if available
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Additional PyTorch settings for reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    # Set seed for TensorFlow if available
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_random_state(seed: Optional[int] = None) -> np.random.RandomState:
    """
    Get a RandomState object for reproducible random operations.
    
    Args:
        seed: Random seed value. If None, uses default from config.
        
    Returns:
        np.random.RandomState: A RandomState object with the given seed.
    """
    if seed is None:
        from src.utils.config import Config
        seed = Config.SEED
    
    return np.random.RandomState(seed)
