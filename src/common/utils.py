"""
Common utility functions for the lyric2music project.
"""

import os
import json
import yaml
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, file_path: Union[str, Path]) -> None:
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        file_path: Output file path
    """
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(file_path: Union[str, Path]) -> Any:
    """
    Load data from JSON file.
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded data
    """
    with open(file_path, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, file_path: Union[str, Path]) -> None:
    """
    Save data to pickle file.
    
    Args:
        data: Data to save
        file_path: Output file path
    """
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(file_path: Union[str, Path]) -> Any:
    """
    Load data from pickle file.
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded data
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count total number of parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Total parameter count
    """
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """
    Count trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Trainable parameter count
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """
    Get the best available device (CUDA if available, otherwise CPU).
    
    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def move_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Move tensor to specified device.
    
    Args:
        tensor: Input tensor
        device: Target device
        
    Returns:
        Tensor on target device
    """
    return tensor.to(device)


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def create_timestamp() -> str:
    """
    Create timestamp string for file naming.
    
    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_va_timeline(
    lyrics_va: List[Tuple[float, float]], 
    music_va: List[Tuple[float, float]], 
    output_path: Union[str, Path],
    title: str = "Valence-Arousal Timeline"
) -> None:
    """
    Plot valence-arousal timeline comparison.
    
    Args:
        lyrics_va: List of (valence, arousal) tuples for lyrics
        music_va: List of (valence, arousal) tuples for music
        output_path: Path to save plot
        title: Plot title
    """
    plt.figure(figsize=(12, 6))
    
    # Extract valence and arousal values
    lyrics_v = [v for v, a in lyrics_va]
    lyrics_a = [a for v, a in lyrics_va]
    music_v = [v for v, a in music_va]
    music_a = [a for v, a in music_va]
    
    # Create time axis
    time_axis = np.linspace(0, 1, len(lyrics_va))
    
    # Plot valence
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, lyrics_v, 'b-', label='Lyrics', linewidth=2)
    plt.plot(time_axis, music_v, 'r--', label='Music', linewidth=2)
    plt.ylabel('Valence')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot arousal
    plt.subplot(2, 1, 2)
    plt.plot(time_axis, lyrics_a, 'b-', label='Lyrics', linewidth=2)
    plt.plot(time_axis, music_a, 'r--', label='Music', linewidth=2)
    plt.ylabel('Arousal')
    plt.xlabel('Time (normalized)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_va_scatter(
    va_predictions: List[Tuple[float, float]], 
    va_targets: List[Tuple[float, float]], 
    output_path: Union[str, Path],
    title: str = "Valence-Arousal Scatter Plot"
) -> None:
    """
    Plot valence-arousal scatter plot comparing predictions vs targets.
    
    Args:
        va_predictions: List of predicted (valence, arousal) tuples
        va_targets: List of target (valence, arousal) tuples
        output_path: Path to save plot
        title: Plot title
    """
    plt.figure(figsize=(10, 8))
    
    # Extract valence and arousal values
    pred_v = [v for v, a in va_predictions]
    pred_a = [a for v, a in va_predictions]
    target_v = [v for v, a in va_targets]
    target_a = [a for v, a in va_targets]
    
    # Create scatter plot
    plt.scatter(target_v, target_a, c='blue', alpha=0.6, s=50, label='Target')
    plt.scatter(pred_v, pred_a, c='red', alpha=0.6, s=50, label='Predicted')
    
    # Add diagonal line for perfect prediction
    min_val = min(min(target_v), min(pred_v), min(target_a), min(pred_a))
    max_val = max(max(target_v), max(pred_v), max(target_a), max(pred_a))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Prediction')
    
    plt.xlabel('Valence')
    plt.ylabel('Arousal')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def compute_correlation(x: List[float], y: List[float]) -> float:
    """
    Compute Pearson correlation coefficient between two lists.
    
    Args:
        x: First list of values
        y: Second list of values
        
    Returns:
        Correlation coefficient
    """
    return np.corrcoef(x, y)[0, 1]


def normalize_va(valence: float, arousal: float) -> Tuple[float, float]:
    """
    Normalize valence and arousal values to [-1, 1] range.
    
    Args:
        valence: Valence value
        arousal: Arousal value
        
    Returns:
        Normalized (valence, arousal) tuple
    """
    # Assuming input is in [0, 1] range, normalize to [-1, 1]
    norm_v = 2 * valence - 1
    norm_a = 2 * arousal - 1
    return norm_v, norm_a


def denormalize_va(valence: float, arousal: float) -> Tuple[float, float]:
    """
    Denormalize valence and arousal values from [-1, 1] to [0, 1] range.
    
    Args:
        valence: Normalized valence value
        arousal: Normalized arousal value
        
    Returns:
        Denormalized (valence, arousal) tuple
    """
    # Convert from [-1, 1] to [0, 1] range
    denorm_v = (valence + 1) / 2
    denorm_a = (arousal + 1) / 2
    return denorm_v, denorm_a










