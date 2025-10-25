"""
Dataset for music generation training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import pretty_midi
from typing import List, Dict, Any, Tuple, Optional
import random

from src.tokenization.remi import REMITokenizer


class MusicGenerationDataset(Dataset):
    """
    Dataset for music generation training.
    """
    
    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer: REMITokenizer,
        max_sequence_length: int = 1024,
        control_dim: int = 50
    ):
        """
        Initialize dataset.
        
        Args:
            data: List of data samples with 'tokens' and 'controls' keys
            tokenizer: REMI tokenizer
            max_sequence_length: Maximum sequence length
            control_dim: Control token dimension
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self.control_dim = control_dim
        
        # Special tokens
        self.pad_token_id = tokenizer.get_pad_token_id()
        self.eos_token_id = tokenizer.get_eos_token_id()
        self.sos_token_id = tokenizer.get_sos_token_id()
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with input and target tensors
        """
        sample = self.data[idx]
        tokens = sample['tokens']
        controls = sample['controls']
        
        # Truncate or pad sequence
        if len(tokens) > self.max_sequence_length - 1:
            tokens = tokens[:self.max_sequence_length - 1]
        
        # Add EOS token
        tokens = tokens + [self.eos_token_id]
        
        # Pad sequence
        if len(tokens) < self.max_sequence_length:
            tokens = tokens + [self.pad_token_id] * (self.max_sequence_length - len(tokens))
        
        # Create input and target sequences
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        
        # Create attention mask
        attention_mask = (input_ids != self.pad_token_id).long()
        
        # Encode controls
        control_tokens = self.tokenizer.encode_controls(controls)
        control_tensor = torch.zeros(self.control_dim, dtype=torch.float32)
        for i, token_id in enumerate(control_tokens[:self.control_dim]):
            control_tensor[i] = token_id
        
        return {
            'input_ids': input_ids,
            'target_ids': target_ids,
            'attention_mask': attention_mask,
            'controls': control_tensor
        }


class MusicGenerationDataModule:
    """
    Data module for music generation training.
    """
    
    def __init__(
        self,
        dataset_path: str,
        tokenizer: REMITokenizer,
        max_sequence_length: int = 1024,
        control_dim: int = 50,
        batch_size: int = 8,
        train_split: float = 0.9,
        val_split: float = 0.1,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize data module.
        
        Args:
            dataset_path: Path to dataset
            tokenizer: REMI tokenizer
            max_sequence_length: Maximum sequence length
            control_dim: Control token dimension
            batch_size: Batch size for training
            train_split: Training split ratio
            val_split: Validation split ratio
            cache_dir: Cache directory
        """
        self.dataset_path = dataset_path
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self.control_dim = control_dim
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.cache_dir = cache_dir
        
        # Load and split data
        self.data = self._load_data()
        self.train_data, self.val_data = self._split_data()
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """
        Load data from dataset path.
        
        Returns:
            List of data samples
        """
        data_path = Path(self.dataset_path)
        
        if data_path.suffix == '.json':
            with open(data_path, 'r') as f:
                data = json.load(f)
        else:
            # Try to load as directory with multiple files
            data = []
            for file_path in data_path.glob('*.json'):
                with open(file_path, 'r') as f:
                    file_data = json.load(f)
                    if isinstance(file_data, list):
                        data.extend(file_data)
                    else:
                        data.append(file_data)
        
        return data
    
    def _split_data(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Split data into train/val sets.
        
        Returns:
            Tuple of (train_data, val_data)
        """
        np.random.seed(42)
        indices = np.random.permutation(len(self.data))
        
        train_size = int(len(self.data) * self.train_split)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        train_data = [self.data[i] for i in train_indices]
        val_data = [self.data[i] for i in val_indices]
        
        return train_data, val_data
    
    def get_train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        dataset = MusicGenerationDataset(
            self.train_data,
            self.tokenizer,
            self.max_sequence_length,
            self.control_dim
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
    
    def get_val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        dataset = MusicGenerationDataset(
            self.val_data,
            self.tokenizer,
            self.max_sequence_length,
            self.control_dim
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )


def create_mock_music_data(output_path: str, num_samples: int = 1000) -> None:
    """
    Create mock music data for testing.
    
    Args:
        output_path: Path to save mock data
        num_samples: Number of samples to generate
    """
    tokenizer = REMITokenizer()
    
    # Sample control parameters
    control_samples = [
        {'key_mode': 'C_MAJOR', 'tempo': 120, 'energy_level': 3, 'note_density': 3},
        {'key_mode': 'A_MINOR', 'tempo': 80, 'energy_level': 2, 'note_density': 2},
        {'key_mode': 'G_MAJOR', 'tempo': 140, 'energy_level': 4, 'note_density': 4},
        {'key_mode': 'E_MINOR', 'tempo': 100, 'energy_level': 3, 'note_density': 3},
        {'key_mode': 'F_MAJOR', 'tempo': 160, 'energy_level': 4, 'note_density': 5},
    ]
    
    # Sample note patterns
    note_patterns = [
        # Simple melody
        [{'start': 0.0, 'end': 0.5, 'pitch': 60, 'velocity': 80, 'track': 'MELODY'},
         {'start': 0.5, 'end': 1.0, 'pitch': 62, 'velocity': 80, 'track': 'MELODY'},
         {'start': 1.0, 'end': 1.5, 'pitch': 64, 'velocity': 80, 'track': 'MELODY'},
         {'start': 1.5, 'end': 2.0, 'pitch': 65, 'velocity': 80, 'track': 'MELODY'}],
        
        # Chord progression
        [{'start': 0.0, 'end': 2.0, 'pitch': 60, 'velocity': 70, 'track': 'CHORDS'},
         {'start': 0.0, 'end': 2.0, 'pitch': 64, 'velocity': 70, 'track': 'CHORDS'},
         {'start': 0.0, 'end': 2.0, 'pitch': 67, 'velocity': 70, 'track': 'CHORDS'}],
        
        # Bass line
        [{'start': 0.0, 'end': 1.0, 'pitch': 36, 'velocity': 90, 'track': 'BASS'},
         {'start': 1.0, 'end': 2.0, 'pitch': 38, 'velocity': 90, 'track': 'BASS'}],
        
        # Drum pattern
        [{'start': 0.0, 'end': 0.1, 'pitch': 36, 'velocity': 100, 'track': 'DRUMS'},
         {'start': 0.5, 'end': 0.6, 'pitch': 38, 'velocity': 80, 'track': 'DRUMS'},
         {'start': 1.0, 'end': 1.1, 'pitch': 36, 'velocity': 100, 'track': 'DRUMS'},
         {'start': 1.5, 'end': 1.6, 'pitch': 38, 'velocity': 80, 'track': 'DRUMS'}]
    ]
    
    mock_data = []
    
    for i in range(num_samples):
        # Randomly select controls and notes
        controls = random.choice(control_samples)
        notes = random.choice(note_patterns)
        
        # Encode notes to tokens
        tokens = encode_midi(notes, tempo=controls['tempo'])
        
        mock_data.append({
            'tokens': tokens,
            'controls': controls
        })
    
    # Save mock data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(mock_data, f, indent=2)
    
    print(f"Created mock music data with {num_samples} samples at {output_path}")


def preprocess_midi_file(midi_path: str, tokenizer: REMITokenizer) -> Dict[str, Any]:
    """
    Preprocess a MIDI file for training.
    
    Args:
        midi_path: Path to MIDI file
        tokenizer: REMI tokenizer
        
    Returns:
        Dictionary with tokens and controls
    """
    try:
        # Load MIDI file
        midi = pretty_midi.PrettyMIDI(midi_path)
        
        # Extract tempo
        tempo = int(midi.estimate_tempo())
        
        # Encode MIDI to tokens
        tokens = tokenizer.encode_midi(midi, tempo)
        
        # Extract basic controls (simplified)
        controls = {
            'key_mode': 'C_MAJOR',  # Would need key detection
            'tempo': tempo,
            'energy_level': 3,  # Would need energy analysis
            'note_density': 3   # Would need density analysis
        }
        
        return {
            'tokens': tokens,
            'controls': controls
        }
    
    except Exception as e:
        print(f"Error processing {midi_path}: {e}")
        return None


def create_training_data_from_midi(
    midi_dir: str, 
    output_path: str, 
    tokenizer: REMITokenizer
) -> None:
    """
    Create training data from MIDI files.
    
    Args:
        midi_dir: Directory containing MIDI files
        output_path: Path to save training data
        tokenizer: REMI tokenizer
    """
    midi_dir = Path(midi_dir)
    training_data = []
    
    # Process all MIDI files
    for midi_file in midi_dir.glob('*.mid'):
        data = preprocess_midi_file(str(midi_file), tokenizer)
        if data:
            training_data.append(data)
    
    # Save training data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"Created training data with {len(training_data)} samples at {output_path}")


# Import the encode_midi function from tokenization
from src.tokenization.remi import encode_midi

