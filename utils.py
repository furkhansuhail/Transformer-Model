"""
Utility Module for Transformer App
===================================
Common helper functions and utilities used across the application.

Author: Furkhan
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
import os


def get_device() -> torch.device:
    """
    Get the best available computing device.
    
    Returns:
        torch.device: CUDA, MPS, or CPU device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_device_info() -> Dict[str, Any]:
    """
    Get detailed information about the available device.
    
    Returns:
        Dictionary with device information
    """
    device = get_device()
    info = {
        'device': str(device),
        'device_type': device.type
    }
    
    if device.type == 'cuda':
        info.update({
            'gpu_name': torch.cuda.get_device_name(0),
            'gpu_memory_total': torch.cuda.get_device_properties(0).total_memory / 1e9,
            'gpu_memory_allocated': torch.cuda.memory_allocated(0) / 1e9,
            'gpu_memory_cached': torch.cuda.memory_reserved(0) / 1e9,
            'cuda_version': torch.version.cuda
        })
    
    return info


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


def format_number(num: int) -> str:
    """
    Format large numbers with K, M, B suffixes.
    
    Args:
        num: Number to format
        
    Returns:
        Formatted string
    """
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


def save_config(config: Dict, path: str):
    """
    Save configuration to JSON file.
    
    Args:
        config: Configuration dictionary
        path: Output path
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)


def load_config(path: str) -> Dict:
    """
    Load configuration from JSON file.
    
    Args:
        path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(path, 'r') as f:
        return json.load(f)


def cleanup_checkpoints(model_folder: str, keep_last: int = 5):
    """
    Remove old checkpoints, keeping only the most recent ones.
    
    Args:
        model_folder: Folder containing checkpoints
        keep_last: Number of checkpoints to keep
    """
    checkpoints = sorted(Path(model_folder).glob("*.pt"))
    
    # Always keep best_model.pt
    checkpoints = [c for c in checkpoints if c.name != "best_model.pt"]
    
    if len(checkpoints) > keep_last:
        for checkpoint in checkpoints[:-keep_last]:
            checkpoint.unlink()
            print(f"Removed old checkpoint: {checkpoint}")


def estimate_training_time(
    num_samples: int,
    batch_size: int,
    num_epochs: int,
    samples_per_second: float
) -> Dict[str, float]:
    """
    Estimate total training time.
    
    Args:
        num_samples: Total number of training samples
        batch_size: Batch size
        num_epochs: Number of epochs
        samples_per_second: Processing speed
        
    Returns:
        Dictionary with time estimates
    """
    total_samples = num_samples * num_epochs
    total_seconds = total_samples / samples_per_second
    
    return {
        'total_seconds': total_seconds,
        'total_minutes': total_seconds / 60,
        'total_hours': total_seconds / 3600,
        'per_epoch_minutes': (num_samples / samples_per_second) / 60
    }


def create_sample_csv(output_path: str, num_samples: int = 100):
    """
    Create a sample parallel corpus CSV for testing.
    
    Args:
        output_path: Path for output CSV
        num_samples: Number of sample pairs to create
    """
    import pandas as pd
    
    # Sample English-Italian pairs
    templates = [
        ("Hello, how are you?", "Ciao, come stai?"),
        ("Good morning!", "Buongiorno!"),
        ("Thank you very much.", "Grazie mille."),
        ("I love programming.", "Amo programmare."),
        ("The weather is nice today.", "Il tempo è bello oggi."),
        ("What is your name?", "Come ti chiami?"),
        ("I am learning Italian.", "Sto imparando l'italiano."),
        ("This is a test.", "Questo è un test."),
        ("How much does it cost?", "Quanto costa?"),
        ("Where is the station?", "Dov'è la stazione?"),
    ]
    
    # Expand templates
    data = []
    for i in range(num_samples):
        src, tgt = templates[i % len(templates)]
        data.append({'source': src, 'target': tgt})
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Created sample CSV with {num_samples} pairs: {output_path}")


def validate_config(config: Dict) -> Tuple[bool, List[str]]:
    """
    Validate configuration parameters.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    # Check d_model divisibility
    if config.get('d_model', 256) % config.get('n_heads', 8) != 0:
        errors.append(f"d_model ({config['d_model']}) must be divisible by n_heads ({config['n_heads']})")
    
    # Check sequence length
    if config.get('seq_len', 128) < 10:
        errors.append("seq_len must be at least 10")
    
    # Check batch size
    if config.get('batch_size', 8) < 1:
        errors.append("batch_size must be at least 1")
    
    # Check learning rate
    if config.get('lr', 1e-4) <= 0:
        errors.append("learning rate must be positive")
    
    # Check epochs
    if config.get('num_epochs', 10) < 1:
        errors.append("num_epochs must be at least 1")
    
    return len(errors) == 0, errors


class ProgressTracker:
    """
    Track training progress with ETA estimation.
    """
    
    def __init__(self, total_steps: int):
        """
        Initialize tracker.
        
        Args:
            total_steps: Total number of steps
        """
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = None
        self.step_times = []
    
    def start(self):
        """Start tracking."""
        import time
        self.start_time = time.time()
    
    def step(self):
        """Record a step completion."""
        import time
        self.current_step += 1
        
        if self.start_time:
            elapsed = time.time() - self.start_time
            self.step_times.append(elapsed / self.current_step)
    
    @property
    def progress(self) -> float:
        """Get current progress (0-1)."""
        return self.current_step / self.total_steps if self.total_steps > 0 else 0
    
    @property
    def eta_seconds(self) -> float:
        """Estimate time remaining in seconds."""
        if not self.step_times:
            return 0
        
        avg_step_time = sum(self.step_times[-10:]) / len(self.step_times[-10:])
        remaining_steps = self.total_steps - self.current_step
        return avg_step_time * remaining_steps
    
    @property
    def eta_formatted(self) -> str:
        """Get formatted ETA string."""
        eta = self.eta_seconds
        if eta < 60:
            return f"{eta:.0f}s"
        elif eta < 3600:
            return f"{eta / 60:.1f}m"
        else:
            return f"{eta / 3600:.1f}h"


def tensor_to_list(tensor: torch.Tensor) -> List:
    """
    Convert tensor to Python list.
    
    Args:
        tensor: PyTorch tensor
        
    Returns:
        Python list
    """
    return tensor.detach().cpu().numpy().tolist()


def batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Move all tensors in a batch to the specified device.
    
    Args:
        batch: Dictionary of tensors
        device: Target device
        
    Returns:
        Batch with tensors on device
    """
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


if __name__ == "__main__":
    # Test utilities
    print("Device Info:")
    print(get_device_info())
    
    print("\nValidating sample config:")
    config = {
        'd_model': 256,
        'n_heads': 8,
        'seq_len': 128,
        'batch_size': 8,
        'lr': 1e-4,
        'num_epochs': 10
    }
    is_valid, errors = validate_config(config)
    print(f"Valid: {is_valid}")
    if errors:
        print(f"Errors: {errors}")
    
    print("\nCreating sample CSV...")
    create_sample_csv("sample_data.csv", 50)
