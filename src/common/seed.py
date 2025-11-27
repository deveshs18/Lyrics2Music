"""
Reproducibility utilities for setting global seeds across all libraries.
"""

import random
import numpy as np
import torch
from typing import Optional


def set_global_seed(seed: int) -> None:
    """
    Set global seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for additional reproducibility
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_random_state() -> dict:
    """
    Get current random state for all libraries.
    
    Returns:
        Dictionary containing random states
    """
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def set_random_state(state: dict) -> None:
    """
    Restore random state from dictionary.
    
    Args:
        state: Dictionary containing random states
    """
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['torch_cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def seed_worker(worker_id: int) -> None:
    """
    Worker function for DataLoader to ensure reproducibility.
    
    Args:
        worker_id: Worker process ID
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: Optional[int] = None) -> torch.Generator:
    """
    Get a PyTorch generator with specified seed.
    
    Args:
        seed: Random seed (if None, uses current state)
        
    Returns:
        PyTorch generator
    """
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return generator










