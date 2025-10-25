"""
CNN model for emotion evaluation from audio spectrograms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple, Optional
import numpy as np


class EmotionCNN(nn.Module):
    """
    CNN model for predicting Valence-Arousal from audio spectrograms.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,  # Valence and Arousal
        conv_layers: List[Dict[str, int]] = None,
        dropout: float = 0.3,
        activation: str = "relu"
    ):
        """
        Initialize Emotion CNN.
        
        Args:
            input_channels: Number of input channels (1 for log-mel spectrogram)
            num_classes: Number of output classes (2 for VA)
            conv_layers: List of convolution layer configurations
            dropout: Dropout rate
            activation: Activation function name
        """
        super().__init__()
        
        if conv_layers is None:
            conv_layers = [
                {"filters": 32, "kernel_size": 3, "stride": 1, "padding": 1},
                {"filters": 64, "kernel_size": 3, "stride": 2, "padding": 1},
                {"filters": 128, "kernel_size": 3, "stride": 2, "padding": 1}
            ]
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.conv_layers = conv_layers
        self.dropout = dropout
        self.activation = activation
        
        # Build convolutional layers
        self.conv_blocks = nn.ModuleList()
        
        in_channels = input_channels
        for layer_config in conv_layers:
            conv_block = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=layer_config["filters"],
                    kernel_size=layer_config["kernel_size"],
                    stride=layer_config["stride"],
                    padding=layer_config["padding"]
                ),
                nn.BatchNorm2d(layer_config["filters"]),
                self._get_activation(),
                nn.Dropout2d(dropout * 0.5)  # Lower dropout for conv layers
            )
            self.conv_blocks.append(conv_block)
            in_channels = layer_config["filters"]
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_layers[-1]["filters"], 256),
            nn.BatchNorm1d(256),
            self._get_activation(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            self._get_activation(),
            nn.Dropout(dropout),
            
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _get_activation(self) -> nn.Module:
        """Get activation function."""
        if self.activation == "relu":
            return nn.ReLU()
        elif self.activation == "leaky_relu":
            return nn.LeakyReLU(0.2)
        elif self.activation == "gelu":
            return nn.GELU()
        else:
            return nn.ReLU()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input spectrogram tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Apply convolutional blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Apply fully connected layers
        x = self.fc_layers(x)
        
        return x
    
    def predict_emotion(self, spectrogram: torch.Tensor) -> Tuple[float, float]:
        """
        Predict emotion from spectrogram.
        
        Args:
            spectrogram: Input spectrogram tensor
            
        Returns:
            Tuple of (valence, arousal) predictions
        """
        self.eval()
        with torch.no_grad():
            if spectrogram.dim() == 3:
                spectrogram = spectrogram.unsqueeze(0)  # Add batch dimension
            
            output = self.forward(spectrogram)
            valence, arousal = output[0].cpu().numpy()
            
            return float(valence), float(arousal)


class EmotionCNNTrainer:
    """
    Trainer for Emotion CNN model.
    """
    
    def __init__(self, model: EmotionCNN, device: torch.device):
        """
        Initialize trainer.
        
        Args:
            model: Emotion CNN model
            device: Device to run training on
        """
        self.model = model.to(device)
        self.device = device
    
    def train_epoch(
        self, 
        train_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            optimizer: Optimizer
            criterion: Loss function
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            spectrograms = batch['spectrogram'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(spectrograms)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate_epoch(
        self, 
        val_loader: torch.utils.data.DataLoader,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            criterion: Loss function
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                spectrograms = batch['spectrogram'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(spectrograms)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'val_loss': avg_loss}


def predict_music_va(
    audio_path: str, 
    model_path: str = None,
    sample_rate: int = 22050,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512
) -> Tuple[float, float]:
    """
    Predict Valence-Arousal from audio file.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to trained model (optional)
        sample_rate: Audio sample rate
        n_mels: Number of mel bins
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        Tuple of (valence, arousal) predictions
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = EmotionCNN(
        input_channels=1,
        num_classes=2,
        dropout=0.3
    )
    
    if model_path and Path(model_path).exists():
        # Load trained model
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
    else:
        # Use random initialization for demo
        model.to(device)
    
    # Preprocess audio
    from src.eval.cnn_dataset import preprocess_audio_file
    
    spectrogram = preprocess_audio_file(
        audio_path, 
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )
    
    if spectrogram is None:
        return 0.0, 0.0
    
    # Convert to tensor
    spectrogram_tensor = torch.tensor(spectrogram, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Predict emotion
    valence, arousal = model.predict_emotion(spectrogram_tensor)
    
    return valence, arousal


def create_mock_emotion_cnn_data(
    output_path: str, 
    num_samples: int = 1000,
    n_mels: int = 128,
    hop_length: int = 512
) -> None:
    """
    Create mock data for CNN emotion evaluation.
    
    Args:
        output_path: Path to save mock data
        num_samples: Number of samples to generate
        n_mels: Number of mel bins
        hop_length: Hop length for STFT
    """
    from src.eval.cnn_dataset import create_mock_audio_data
    
    # Create mock audio data
    create_mock_audio_data(output_path, num_samples)
    
    print(f"Created mock CNN emotion data with {num_samples} samples at {output_path}")


def evaluate_emotion_alignment(
    lyrics_va: List[Tuple[float, float]], 
    music_va: List[Tuple[float, float]]
) -> Dict[str, float]:
    """
    Evaluate emotion alignment between lyrics and music.
    
    Args:
        lyrics_va: List of (valence, arousal) from lyrics
        music_va: List of (valence, arousal) from music
        
    Returns:
        Dictionary of alignment metrics
    """
    from src.common.metrics import compute_emotion_alignment_score, compute_va_rmse
    
    # Compute alignment scores
    alignment_scores = []
    for l_va, m_va in zip(lyrics_va, music_va):
        score = compute_emotion_alignment_score(l_va, m_va)
        alignment_scores.append(score)
    
    # Compute RMSE
    valence_rmse, arousal_rmse = compute_va_rmse(lyrics_va, music_va)
    
    return {
        'mean_alignment_score': np.mean(alignment_scores),
        'std_alignment_score': np.std(alignment_scores),
        'valence_rmse': valence_rmse,
        'arousal_rmse': arousal_rmse,
        'overall_rmse': (valence_rmse + arousal_rmse) / 2
    }

