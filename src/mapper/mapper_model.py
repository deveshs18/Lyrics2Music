"""
VA-to-controls mapping model for converting emotion to musical parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple
import numpy as np


class VAControlMapper(nn.Module):
    """
    Neural network for mapping Valence-Arousal to musical controls.
    """
    
    def __init__(
        self,
        input_dim: int = 2,  # Valence and Arousal
        hidden_dims: List[int] = [128, 128],
        output_dims: Dict[str, int] = None,
        dropout: float = 0.2,
        activation: str = "relu"
    ):
        """
        Initialize VA Control Mapper.
        
        Args:
            input_dim: Input dimension (2 for VA)
            hidden_dims: List of hidden layer dimensions
            output_dims: Dictionary of output dimensions for each control
            dropout: Dropout rate
            activation: Activation function name
        """
        super().__init__()
        
        if output_dims is None:
            output_dims = {
                'key_mode': 24,  # 12 major + 12 minor keys
                'tempo_bin': 8,  # 8 tempo bins
                'note_density': 5,  # 5 density levels
                'energy_level': 4,  # 4 energy levels
                'instrument_palette': 6  # 6 instrument categories
            }
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dims = output_dims
        self.dropout = dropout
        self.activation = activation
        
        # Build network layers
        self.layers = nn.ModuleList()
        
        # Input layer
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            self.layers.append(nn.Linear(prev_dim, hidden_dim))
            prev_dim = hidden_dim
        
        # Output layers for each control
        self.output_layers = nn.ModuleDict()
        for control_name, output_dim in output_dims.items():
            self.output_layers[control_name] = nn.Linear(prev_dim, output_dim)
        
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)
        
        # Activation function
        if activation == "relu":
            self.activation_fn = nn.ReLU()
        elif activation == "tanh":
            self.activation_fn = nn.Tanh()
        elif activation == "sigmoid":
            self.activation_fn = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, va_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            va_input: Input tensor of shape (batch_size, 2) with (valence, arousal)
            
        Returns:
            Dictionary of control predictions
        """
        x = va_input
        
        # Pass through hidden layers
        for layer in self.layers:
            x = layer(x)
            x = self.activation_fn(x)
            x = self.dropout_layer(x)
        
        # Generate outputs for each control
        outputs = {}
        for control_name, output_layer in self.output_layers.items():
            outputs[control_name] = output_layer(x)
        
        return outputs
    
    def predict_controls(self, va_input: torch.Tensor) -> Dict[str, Any]:
        """
        Predict musical controls from VA input.
        
        Args:
            va_input: Input tensor of shape (batch_size, 2) with (valence, arousal)
            
        Returns:
            Dictionary of predicted controls
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(va_input)
            
            # Convert logits to predictions
            predictions = {}
            for control_name, logits in outputs.items():
                if control_name == 'key_mode':
                    # Convert to key names
                    key_indices = torch.argmax(logits, dim=-1)
                    predictions[control_name] = self._index_to_key(key_indices)
                elif control_name == 'tempo_bin':
                    # Convert to tempo values
                    tempo_indices = torch.argmax(logits, dim=-1)
                    predictions[control_name] = self._index_to_tempo(tempo_indices)
                elif control_name == 'note_density':
                    # Convert to density values
                    density_indices = torch.argmax(logits, dim=-1)
                    predictions[control_name] = self._index_to_density(density_indices)
                elif control_name == 'energy_level':
                    # Convert to energy values
                    energy_indices = torch.argmax(logits, dim=-1)
                    predictions[control_name] = self._index_to_energy(energy_indices)
                elif control_name == 'instrument_palette':
                    # Convert to instrument categories
                    instrument_indices = torch.argmax(logits, dim=-1)
                    predictions[control_name] = self._index_to_instrument(instrument_indices)
            
            return predictions
    
    def _index_to_key(self, indices: torch.Tensor) -> List[str]:
        """Convert key indices to key names."""
        key_names = [
            'C_MAJOR', 'C#_MAJOR', 'D_MAJOR', 'D#_MAJOR', 'E_MAJOR', 'F_MAJOR',
            'F#_MAJOR', 'G_MAJOR', 'G#_MAJOR', 'A_MAJOR', 'A#_MAJOR', 'B_MAJOR',
            'C_MINOR', 'C#_MINOR', 'D_MINOR', 'D#_MINOR', 'E_MINOR', 'F_MINOR',
            'F#_MINOR', 'G_MINOR', 'G#_MINOR', 'A_MINOR', 'A#_MINOR', 'B_MINOR'
        ]
        return [key_names[idx.item()] for idx in indices]
    
    def _index_to_tempo(self, indices: torch.Tensor) -> List[int]:
        """Convert tempo indices to tempo values."""
        tempo_values = [60, 80, 100, 120, 140, 160, 180, 200]
        return [tempo_values[idx.item()] for idx in indices]
    
    def _index_to_density(self, indices: torch.Tensor) -> List[int]:
        """Convert density indices to density values."""
        density_values = [1, 2, 3, 4, 5]  # Notes per beat
        return [density_values[idx.item()] for idx in indices]
    
    def _index_to_energy(self, indices: torch.Tensor) -> List[int]:
        """Convert energy indices to energy values."""
        energy_values = [1, 2, 3, 4]  # Energy levels
        return [energy_values[idx.item()] for idx in indices]
    
    def _index_to_instrument(self, indices: torch.Tensor) -> List[str]:
        """Convert instrument indices to instrument categories."""
        instrument_categories = [
            'PIANO', 'STRINGS', 'BRASS', 'WOODWIND', 'PERCUSSION', 'SYNTH'
        ]
        return [instrument_categories[idx.item()] for idx in indices]


def map_va_to_controls(va_seq: List[Tuple[float, float]], model_path: str = None) -> List[Dict[str, Any]]:
    """
    Map valence-arousal sequence to musical controls.
    
    Args:
        va_seq: List of (valence, arousal) tuples
        model_path: Path to trained model (optional)
        
    Returns:
        List of control dictionaries
    """
    if model_path and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Initialize model
    model = VAControlMapper()
    
    if model_path:
        # Load trained model
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
    else:
        # Use random initialization for demo
        model.to(device)
    
    # Convert VA sequence to tensor
    va_tensor = torch.tensor(va_seq, dtype=torch.float32).to(device)
    
    # Predict controls
    predictions = model.predict_controls(va_tensor)
    
    # Convert to list of dictionaries
    controls = []
    for i in range(len(va_seq)):
        control = {}
        for control_name, values in predictions.items():
            control[control_name] = values[i]
        controls.append(control)
    
    return controls


def create_mock_va_data(num_samples: int = 1000) -> List[Tuple[float, float, Dict[str, Any]]]:
    """
    Create mock VA data with corresponding controls for training.
    
    Args:
        num_samples: Number of samples to generate
        
    Returns:
        List of (valence, arousal, controls) tuples
    """
    data = []
    
    for _ in range(num_samples):
        # Generate random VA values
        valence = np.random.uniform(-1, 1)
        arousal = np.random.uniform(-1, 1)
        
        # Generate corresponding controls based on VA values
        controls = {}
        
        # Key mode based on valence
        if valence >= 0:
            key_mode = np.random.choice(['C_MAJOR', 'G_MAJOR', 'D_MAJOR', 'A_MAJOR', 'E_MAJOR'])
        else:
            key_mode = np.random.choice(['A_MINOR', 'E_MINOR', 'B_MINOR', 'F#_MINOR', 'C#_MINOR'])
        
        # Tempo based on arousal
        if arousal >= 0.5:
            tempo = np.random.choice([160, 180, 200])
        elif arousal >= 0:
            tempo = np.random.choice([120, 140])
        elif arousal >= -0.5:
            tempo = np.random.choice([80, 100])
        else:
            tempo = 60
        
        # Note density based on arousal
        if arousal >= 0.3:
            note_density = np.random.choice([4, 5])
        elif arousal >= -0.3:
            note_density = np.random.choice([2, 3])
        else:
            note_density = np.random.choice([1, 2])
        
        # Energy level based on both valence and arousal
        energy_score = (valence + arousal) / 2
        if energy_score >= 0.5:
            energy_level = 4
        elif energy_score >= 0:
            energy_level = 3
        elif energy_score >= -0.5:
            energy_level = 2
        else:
            energy_level = 1
        
        # Instrument palette based on valence
        if valence >= 0:
            instrument_palette = np.random.choice(['PIANO', 'STRINGS', 'BRASS'])
        else:
            instrument_palette = np.random.choice(['WOODWIND', 'PERCUSSION', 'SYNTH'])
        
        controls = {
            'key_mode': key_mode,
            'tempo': tempo,
            'note_density': note_density,
            'energy_level': energy_level,
            'instrument_palette': instrument_palette
        }
        
        data.append((valence, arousal, controls))
    
    return data


def compute_control_loss(
    predictions: Dict[str, torch.Tensor], 
    targets: Dict[str, torch.Tensor]
) -> torch.Tensor:
    """
    Compute loss for control predictions.
    
    Args:
        predictions: Dictionary of predicted control logits
        targets: Dictionary of target control indices
        
    Returns:
        Total control loss
    """
    total_loss = 0.0
    num_controls = 0
    
    for control_name in predictions.keys():
        if control_name in targets:
            pred_logits = predictions[control_name]
            target_indices = targets[control_name]
            
            # Convert target indices to one-hot if needed
            if target_indices.dim() == 1:
                target_indices = target_indices.long()
            
            # Compute cross-entropy loss
            loss = F.cross_entropy(pred_logits, target_indices)
            total_loss += loss
            num_controls += 1
    
    return total_loss / num_controls if num_controls > 0 else torch.tensor(0.0)
