"""
Configuration Module for Transformer Streamlit App
===================================================
Handles configuration management with support for dynamic updates
from the Streamlit UI.
"""

from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class TransformerConfig:
    """Configuration dataclass for the transformer model."""
    
    # Model architecture
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    
    # Training parameters
    batch_size: int = 8
    num_epochs: int = 10
    lr: float = 1e-4
    seq_len: int = 128
    
    # Data configuration
    lang_src: str = "source"
    lang_tgt: str = "target"
    
    # Paths
    model_folder: str = "weights"
    model_basename: str = "transformer_"
    tokenizer_file: str = "tokenizer_{0}.json"
    
    # Runtime
    preload: Optional[str] = None
    device: str = "auto"
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'TransformerConfig':
        """Create config from dictionary."""
        # Filter only valid fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)
    
    def save(self, path: str):
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'TransformerConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


def get_config(config_dict: Optional[dict] = None) -> dict:
    """
    Get configuration dictionary.
    
    Args:
        config_dict: Optional dictionary to override defaults
        
    Returns:
        Configuration dictionary
    """
    default_config = {
        "batch_size": 8,
        "num_epochs": 10,
        "lr": 1e-4,
        "seq_len": 128,
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 4,
        "d_ff": 1024,
        "dropout": 0.1,
        "lang_src": "source",
        "lang_tgt": "target",
        "model_folder": "weights",
        "model_basename": "transformer_",
        "tokenizer_file": "tokenizer_{0}.json",
        "preload": None,
        "experiment_name": "runs/transformer"
    }
    
    if config_dict:
        default_config.update(config_dict)
    
    return default_config


def get_weights_file_path(config: dict, epoch: str) -> str:
    """
    Get the path to weights file for a specific epoch.
    
    Args:
        config: Configuration dictionary
        epoch: Epoch number as string
        
    Returns:
        Path to weights file
    """
    model_folder = config.get('model_folder', 'weights')
    model_basename = config.get('model_basename', 'transformer_')
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)


def latest_weights_file_path(config: dict) -> Optional[str]:
    """
    Find the latest weights file in the weights folder.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Path to latest weights file or None if not found
    """
    model_folder = config.get('model_folder', 'weights')
    model_basename = config.get('model_basename', 'transformer_')
    model_pattern = f"{model_basename}*"
    
    weights_files = list(Path(model_folder).glob(model_pattern))
    
    if len(weights_files) == 0:
        return None
    
    weights_files.sort()
    return str(weights_files[-1])


def ensure_directories(config: dict):
    """
    Ensure all required directories exist.
    
    Args:
        config: Configuration dictionary
    """
    model_folder = config.get('model_folder', 'weights')
    Path(model_folder).mkdir(parents=True, exist_ok=True)
    
    experiment_name = config.get('experiment_name', 'runs/transformer')
    Path(experiment_name).mkdir(parents=True, exist_ok=True)
