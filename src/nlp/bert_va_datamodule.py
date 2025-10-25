"""
Data module for BERT Valence-Arousal emotion detection.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import json
import re


class BertVADataset(Dataset):
    """
    Dataset for BERT Valence-Arousal emotion detection.
    """
    
    def __init__(
        self, 
        data: List[Dict[str, Any]], 
        tokenizer: AutoTokenizer, 
        max_length: int = 512
    ):
        """
        Initialize dataset.
        
        Args:
            data: List of data samples with 'text' and 'va' keys
            tokenizer: BERT tokenizer
            max_length: Maximum sequence length
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        sample = self.data[idx]
        text = sample['text']
        va = sample['va']  # (valence, arousal) tuple
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(va, dtype=torch.float32)
        }


class BertVADataModule:
    """
    Data module for BERT VA training.
    """
    
    def __init__(
        self,
        dataset_path: str,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 512,
        batch_size: int = 16,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize data module.
        
        Args:
            dataset_path: Path to dataset
            tokenizer_name: Name of tokenizer to use
            max_length: Maximum sequence length
            batch_size: Batch size for training
            train_split: Training split ratio
            val_split: Validation split ratio
            test_split: Test split ratio
            cache_dir: Cache directory for tokenizer
        """
        self.dataset_path = dataset_path
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.cache_dir = cache_dir
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            cache_dir=cache_dir
        )
        
        # Load and split data
        self.data = self._load_data()
        self.train_data, self.val_data, self.test_data = self._split_data()
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """
        Load data from dataset path.
        
        Returns:
            List of data samples
        """
        data_path = Path(self.dataset_path)
        
        if data_path.suffix == '.json' or data_path.name == 'moody_lyrics':
            with open(data_path, 'r') as f:
                data = json.load(f)
        elif data_path.suffix == '.csv':
            df = pd.read_csv(data_path)
            data = df.to_dict('records')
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
        
        # Process data to ensure it has required fields
        processed_data = []
        for sample in data:
            if 'text' in sample and 'va' in sample:
                # Ensure va is a tuple of (valence, arousal)
                if isinstance(sample['va'], list) and len(sample['va']) == 2:
                    sample['va'] = tuple(sample['va'])
                processed_data.append(sample)
        
        return processed_data
    
    def _split_data(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Split data into train/val/test sets.
        
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        np.random.seed(42)
        indices = np.random.permutation(len(self.data))
        
        train_size = int(len(self.data) * self.train_split)
        val_size = int(len(self.data) * self.val_split)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        train_data = [self.data[i] for i in train_indices]
        val_data = [self.data[i] for i in val_indices]
        test_data = [self.data[i] for i in test_indices]
        
        return train_data, val_data, test_data
    
    def get_train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        dataset = BertVADataset(
            self.train_data, 
            self.tokenizer, 
            self.max_length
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
        dataset = BertVADataset(
            self.val_data, 
            self.tokenizer, 
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
    
    def get_test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        dataset = BertVADataset(
            self.test_data, 
            self.tokenizer, 
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )


def create_mock_data(output_path: str, num_samples: int = 1000) -> None:
    """
    Create mock data for testing.
    
    Args:
        output_path: Path to save mock data
        num_samples: Number of samples to generate
    """
    # Sample lyrics with different emotions
    lyrics_samples = [
        "I feel so happy today, dancing in the sunshine",
        "The rain is falling, my heart is breaking",
        "I'm excited about the future, full of energy",
        "I feel calm and peaceful, like a gentle breeze",
        "I'm angry and frustrated, nothing goes right",
        "I feel sad and lonely, missing you so much",
        "I'm surprised and amazed, this is incredible",
        "I feel scared and anxious, what will happen next",
        "I'm confident and proud, I can do anything",
        "I feel relaxed and content, everything is perfect"
    ]
    
    # Corresponding valence-arousal values
    va_values = [
        (0.8, 0.6),   # Happy - high valence, high arousal
        (-0.7, -0.3), # Sad - low valence, low arousal
        (0.6, 0.8),   # Excited - high valence, high arousal
        (0.4, -0.2),  # Calm - moderate valence, low arousal
        (-0.8, 0.7),  # Angry - low valence, high arousal
        (-0.6, -0.4), # Sad - low valence, low arousal
        (0.7, 0.9),   # Surprised - high valence, high arousal
        (-0.5, 0.6),  # Scared - low valence, high arousal
        (0.9, 0.5),   # Confident - high valence, moderate arousal
        (0.5, -0.1)   # Relaxed - moderate valence, low arousal
    ]
    
    # Generate mock data
    mock_data = []
    for i in range(num_samples):
        # Randomly select a lyrics sample
        lyrics_idx = np.random.randint(0, len(lyrics_samples))
        text = lyrics_samples[lyrics_idx]
        
        # Add some variation to the VA values
        base_va = va_values[lyrics_idx]
        valence = base_va[0] + np.random.normal(0, 0.1)
        arousal = base_va[1] + np.random.normal(0, 0.1)
        
        # Clamp values to [-1, 1] range
        valence = np.clip(valence, -1, 1)
        arousal = np.clip(arousal, -1, 1)
        
        mock_data.append({
            'text': text,
            'va': [valence, arousal]
        })
    
    # Save mock data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(mock_data, f, indent=2)
    
    print(f"Created mock data with {num_samples} samples at {output_path}")


def preprocess_lyrics(text: str) -> str:
    """
    Preprocess lyrics text.
    
    Args:
        text: Raw lyrics text
        
    Returns:
        Preprocessed text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:\-\'"]', '', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove multiple consecutive punctuation
    text = re.sub(r'[.,!?;:]{2,}', '.', text)
    
    return text.strip()


def extract_lyrics_sections(text: str) -> List[str]:
    """
    Extract different sections from lyrics (verse, chorus, etc.).
    
    Args:
        text: Raw lyrics text
        
    Returns:
        List of lyrics sections
    """
    # Split by common section markers
    sections = re.split(r'\[(?:verse|chorus|bridge|intro|outro)\d*\]', text, flags=re.IGNORECASE)
    
    # Filter out empty sections
    sections = [section.strip() for section in sections if section.strip()]
    
    # If no sections found, treat entire text as one section
    if not sections:
        sections = [text]
    
    return sections
