"""
Music generation transformer model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple
import math
import numpy as np


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (seq_len, batch_size, d_model)
            
        Returns:
            Tensor with positional encoding added
        """
        return x + self.pe[:x.size(0), :]


class MusicTransformer(nn.Module):
    """
    Transformer model for music generation.
    """
    
    def __init__(
        self,
        vocab_size: int = 500,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        control_dim: int = 50
    ):
        """
        Initialize music transformer.
        
        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ff: Feed-forward dimension
            max_seq_len: Maximum sequence length
            dropout: Dropout rate
            control_dim: Control token dimension
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.control_dim = control_dim
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Control embedding
        self.control_embedding = nn.Linear(control_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='relu',
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Control adherence layers
        self.control_adherence = nn.ModuleDict({
            'key_mode': nn.Linear(d_model, 24),  # 12 major + 12 minor keys
            'tempo': nn.Linear(d_model, 1),      # Tempo regression
            'energy': nn.Linear(d_model, 4),     # Energy levels
            'density': nn.Linear(d_model, 5)     # Note density levels
        })
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.1)
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: Optional[torch.Tensor] = None,
        controls: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs (seq_len, batch_size)
            attention_mask: Attention mask (batch_size, seq_len)
            controls: Control tokens (batch_size, control_dim)
            labels: Target token IDs (seq_len, batch_size)
            
        Returns:
            Dictionary of model outputs
        """
        seq_len, batch_size = input_ids.shape
        
        # Token embeddings
        token_emb = self.token_embedding(input_ids)  # (seq_len, batch_size, d_model)
        
        # Control embeddings
        if controls is not None:
            control_emb = self.control_embedding(controls)  # (batch_size, d_model)
            # Broadcast control embedding to all positions
            control_emb = control_emb.unsqueeze(0).expand(seq_len, -1, -1)
            # Add control information to token embeddings
            token_emb = token_emb + control_emb
        
        # Add positional encoding
        token_emb = self.pos_encoding(token_emb)
        
        # Apply dropout
        token_emb = self.dropout(token_emb)
        
        # Create padding mask
        if attention_mask is not None:
            # Convert attention mask to padding mask for transformer
            padding_mask = (attention_mask == 0)  # True for padding tokens
        else:
            padding_mask = None
        
        # Transformer forward pass
        transformer_output = self.transformer(
            token_emb, 
            src_key_padding_mask=padding_mask
        )
        
        # Output projection
        logits = self.output_projection(transformer_output)  # (seq_len, batch_size, vocab_size)
        
        # Compute losses
        losses = {}
        total_loss = 0.0
        
        # Main language modeling loss
        if labels is not None:
            # Reshape for cross-entropy
            logits_flat = logits.view(-1, self.vocab_size)
            labels_flat = labels.view(-1)
            
            # Mask out padding tokens
            if attention_mask is not None:
                mask = attention_mask.view(-1).bool()
                logits_flat = logits_flat[mask]
                labels_flat = labels_flat[mask]
            
            lm_loss = F.cross_entropy(logits_flat, labels_flat)
            losses['lm_loss'] = lm_loss
            total_loss += lm_loss
        
        # Control adherence losses
        if controls is not None:
            # Use the last hidden state for control prediction
            last_hidden = transformer_output[-1]  # (batch_size, d_model)
            
            # Key mode adherence
            key_mode_logits = self.control_adherence['key_mode'](last_hidden)
            # This would need target key mode labels for training
            
            # Tempo adherence
            tempo_pred = self.control_adherence['tempo'](last_hidden)
            # This would need target tempo labels for training
            
            # Energy adherence
            energy_logits = self.control_adherence['energy'](last_hidden)
            # This would need target energy labels for training
            
            # Density adherence
            density_logits = self.control_adherence['density'](last_hidden)
            # This would need target density labels for training
        
        losses['total_loss'] = total_loss
        
        return {
            'logits': logits,
            'losses': losses,
            'hidden_states': transformer_output
        }
    
    def generate(
        self,
        controls: torch.Tensor,
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        num_beams: int = 4,
        do_sample: bool = True,
        pad_token_id: int = 0,
        eos_token_id: int = 1
    ) -> torch.Tensor:
        """
        Generate music tokens from controls.
        
        Args:
            controls: Control tokens (batch_size, control_dim)
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            num_beams: Number of beams for beam search
            do_sample: Whether to use sampling
            pad_token_id: Padding token ID
            eos_token_id: End-of-sequence token ID
            
        Returns:
            Generated token sequences (batch_size, max_length)
        """
        self.eval()
        batch_size = controls.shape[0]
        device = controls.device
        
        # Initialize with start token
        input_ids = torch.full((1, batch_size), pad_token_id, dtype=torch.long, device=device)
        
        with torch.no_grad():
            for _ in range(max_length):
                # Forward pass
                outputs = self.forward(
                    input_ids=input_ids,
                    controls=controls,
                    attention_mask=None
                )
                
                # Get next token logits
                next_token_logits = outputs['logits'][-1]  # (batch_size, vocab_size)
                
                # Apply temperature
                next_token_logits = next_token_logits / temperature
                
                if do_sample:
                    # Apply top-k filtering
                    if top_k > 0:
                        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                        next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                        next_token_logits.scatter_(1, top_k_indices, top_k_logits)
                    
                    # Apply top-p filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        
                        # Remove tokens with cumulative probability above the threshold
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        
                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        next_token_logits[indices_to_remove] = float('-inf')
                    
                    # Sample next token
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    # Greedy decoding
                    next_token = torch.argmax(next_token_logits, dim=-1)
                
                # Append next token
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=0)
                
                # Check for EOS tokens
                if (next_token == eos_token_id).all():
                    break
        
        return input_ids.transpose(0, 1)  # (batch_size, seq_len)


def generate_tokens_from_controls(
    controls: List[Dict[str, Any]], 
    bars: int = 16,
    model_path: str = None
) -> List[int]:
    """
    Generate music tokens from control parameters.
    
    Args:
        controls: List of control dictionaries
        bars: Number of bars to generate
        model_path: Path to trained model (optional)
        
    Returns:
        List of generated tokens
    """
    if model_path and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Initialize model
    model = MusicTransformer()
    
    if model_path:
        # Load trained model
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
    else:
        # Use random initialization for demo
        model.to(device)
    
    # Convert controls to tensor
    control_tensor = torch.zeros(1, 50, dtype=torch.float32).to(device)
    # This is a simplified control encoding - would need proper encoding
    
    # Generate tokens
    generated_tokens = model.generate(
        controls=control_tensor,
        max_length=bars * 16,  # Approximate tokens per bar
        temperature=0.8,
        do_sample=True
    )
    
    return generated_tokens[0].cpu().tolist()


def save_tokens_as_midi(tokens: List[int], output_path: str) -> None:
    """
    Save generated tokens as MIDI file.
    
    Args:
        tokens: List of generated tokens
        output_path: Path to save MIDI file
    """
    from src.tokenization.remi import decode_tokens_to_midi
    
    # Decode tokens to MIDI
    midi = decode_tokens_to_midi(tokens)
    
    # Save MIDI file
    midi.write(output_path)
    print(f"MIDI file saved to {output_path}")

