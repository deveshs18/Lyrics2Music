"""
Dataset for CNN emotion evaluation from audio.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import librosa
import json
from typing import List, Dict, Any, Tuple, Optional
import random


class CNNAudioDataset(Dataset):
    """
    Dataset for CNN emotion evaluation from audio.
    """
    
    def __init__(
        self,
        data: List[Dict[str, Any]],
        sample_rate: int = 22050,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: float = 30.0
    ):
        """
        Initialize dataset.
        
        Args:
            data: List of data samples with 'audio_path' and 'va' keys
            sample_rate: Audio sample rate
            n_mels: Number of mel bins
            n_fft: FFT window size
            hop_length: Hop length for STFT
            max_duration: Maximum audio duration in seconds
        """
        self.data = data
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.max_samples = int(max_duration * sample_rate)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with spectrogram and labels
        """
        sample = self.data[idx]
        audio_path = sample['audio_path']
        va = sample['va']  # (valence, arousal) tuple
        
        # Load and preprocess audio
        spectrogram = self._load_and_preprocess_audio(audio_path)
        
        # Convert VA to tensor
        va_tensor = torch.tensor(va, dtype=torch.float32)
        
        return {
            'spectrogram': spectrogram,
            'labels': va_tensor
        }
    
    def _load_and_preprocess_audio(self, audio_path: str) -> torch.Tensor:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed spectrogram tensor
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Truncate or pad to max duration
            if len(audio) > self.max_samples:
                audio = audio[:self.max_samples]
            else:
                audio = np.pad(audio, (0, self.max_samples - len(audio)), mode='constant')
            
            # Compute mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Convert to log scale
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize to [0, 1]
            log_mel_spec = (log_mel_spec - log_mel_spec.min()) / (log_mel_spec.max() - log_mel_spec.min())
            
            # Convert to tensor and add channel dimension
            spectrogram = torch.tensor(log_mel_spec, dtype=torch.float32).unsqueeze(0)
            
            return spectrogram
        
        except Exception as e:
            print(f"Error loading audio {audio_path}: {e}")
            # Return zero spectrogram on error
            return torch.zeros(1, self.n_mels, 100, dtype=torch.float32)


class CNNAudioDataModule:
    """
    Data module for CNN audio evaluation.
    """
    
    def __init__(
        self,
        dataset_path: str,
        sample_rate: int = 22050,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: float = 30.0,
        batch_size: int = 32,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize data module.
        
        Args:
            dataset_path: Path to dataset
            sample_rate: Audio sample rate
            n_mels: Number of mel bins
            n_fft: FFT window size
            hop_length: Hop length for STFT
            max_duration: Maximum audio duration
            batch_size: Batch size for training
            train_split: Training split ratio
            val_split: Validation split ratio
            test_split: Test split ratio
            cache_dir: Cache directory
        """
        self.dataset_path = dataset_path
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.cache_dir = cache_dir
        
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
        
        # Process data to ensure it has required fields
        processed_data = []
        for sample in data:
            if 'audio_path' in sample and 'va' in sample:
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
        dataset = CNNAudioDataset(
            self.train_data,
            self.sample_rate,
            self.n_mels,
            self.n_fft,
            self.hop_length,
            self.max_duration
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
        dataset = CNNAudioDataset(
            self.val_data,
            self.sample_rate,
            self.n_mels,
            self.n_fft,
            self.hop_length,
            self.max_duration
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
        dataset = CNNAudioDataset(
            self.test_data,
            self.sample_rate,
            self.n_mels,
            self.n_fft,
            self.hop_length,
            self.max_duration
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )


def create_mock_audio_data(output_path: str, num_samples: int = 1000) -> None:
    """
    Create mock audio data for testing.
    
    Args:
        output_path: Path to save mock data
        num_samples: Number of samples to generate
    """
    # Sample audio files (would be real audio files in practice)
    audio_samples = [
        "data/mock/audio/happy_song.wav",
        "data/mock/audio/sad_song.wav",
        "data/mock/audio/excited_song.wav",
        "data/mock/audio/calm_song.wav",
        "data/mock/audio/angry_song.wav",
        "data/mock/audio/relaxed_song.wav",
        "data/mock/audio/energetic_song.wav",
        "data/mock/audio/melancholy_song.wav",
        "data/mock/audio/upbeat_song.wav",
        "data/mock/audio/somber_song.wav"
    ]
    
    # Corresponding valence-arousal values
    va_values = [
        (0.8, 0.6),   # Happy - high valence, high arousal
        (-0.7, -0.3), # Sad - low valence, low arousal
        (0.6, 0.8),   # Excited - high valence, high arousal
        (0.4, -0.2),  # Calm - moderate valence, low arousal
        (-0.8, 0.7),  # Angry - low valence, high arousal
        (0.5, -0.1),  # Relaxed - moderate valence, low arousal
        (0.7, 0.9),   # Energetic - high valence, high arousal
        (-0.6, -0.4), # Melancholy - low valence, low arousal
        (0.9, 0.5),   # Upbeat - high valence, moderate arousal
        (-0.5, -0.2)  # Somber - low valence, low arousal
    ]
    
    # Generate mock data
    mock_data = []
    for i in range(num_samples):
        # Randomly select an audio sample
        audio_idx = np.random.randint(0, len(audio_samples))
        audio_path = audio_samples[audio_idx]
        
        # Add some variation to the VA values
        base_va = va_values[audio_idx]
        valence = base_va[0] + np.random.normal(0, 0.1)
        arousal = base_va[1] + np.random.normal(0, 0.1)
        
        # Clamp values to [-1, 1] range
        valence = np.clip(valence, -1, 1)
        arousal = np.clip(arousal, -1, 1)
        
        mock_data.append({
            'audio_path': audio_path,
            'va': [valence, arousal]
        })
    
    # Save mock data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(mock_data, f, indent=2)
    
    print(f"Created mock audio data with {num_samples} samples at {output_path}")


def preprocess_audio_file(
    audio_path: str, 
    sample_rate: int = 22050,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    max_duration: float = 30.0
) -> Optional[np.ndarray]:
    """
    Preprocess an audio file for evaluation.
    
    Args:
        audio_path: Path to audio file
        sample_rate: Audio sample rate
        n_mels: Number of mel bins
        n_fft: FFT window size
        hop_length: Hop length for STFT
        max_duration: Maximum audio duration
        
    Returns:
        Preprocessed spectrogram or None if error
    """
    try:
        # Load audio
        audio, sr = librosa.load(audio_path, sr=sample_rate)
        
        # Truncate or pad to max duration
        max_samples = int(max_duration * sample_rate)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        else:
            audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
        
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [0, 1]
        log_mel_spec = (log_mel_spec - log_mel_spec.min()) / (log_mel_spec.max() - log_mel_spec.min())
        
        return log_mel_spec
    
    except Exception as e:
        print(f"Error preprocessing audio {audio_path}: {e}")
        return None

