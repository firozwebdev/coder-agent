"""Logging utilities for the coding agent."""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional

from ..config import get_config


def setup_logging(config_override: Optional[dict] = None) -> logging.Logger:
    """Setup logging configuration."""
    
    config = get_config()
    log_config = config.logging
    
    if config_override:
        for key, value in config_override.items():
            setattr(log_config, key, value)
    
    # Create logs directory
    log_file = Path(log_config.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("coding_agent")
    logger.setLevel(getattr(logging, log_config.level.upper()))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        log_config.file,
        maxBytes=log_config.max_size_mb * 1024 * 1024,
        backupCount=log_config.backup_count
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


def get_logger(name: str = "coding_agent") -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)
