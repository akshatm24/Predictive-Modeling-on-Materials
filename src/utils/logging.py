"""Logging configuration and utilities."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    log_file: Optional[Path] = None,
    level: str = "INFO",
    name: str = "thermal_conductivity",
) -> logging.Logger:
    """
    Set up logging for the project.
    
    Args:
        log_file: Optional file path for logging output.
        level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR").
        name: Logger name.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level))
    console_format = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level))
        file_format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(
    name: str = "thermal_conductivity",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Get a logger instance, optionally with file output.
    
    Args:
        name: Logger name.
        log_file: Optional file path for logging.
        
    Returns:
        logging.Logger: Logger instance.
    """
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        setup_logging(log_file=log_file, name=name)
    
    return logger
