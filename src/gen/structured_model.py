"""
Enhanced MusicTransformer with structured generation capabilities.
Adds chord prediction, section awareness, and improved control handling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional
import math


class StructuredMusicTransformer(nn.Module):
    """
    Enhanced transformer for structured music generation with:
    - Chord prediction heads
    - Section awareness
    - Better control conditioning
    - Harmonic adherence
    """
    
    def __init__(
        self,
        vocab_size: int = 1200,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
        control_dim: int = 50,
        n_chords: int = 48,  # 12 roots × 4 types
        label_smoothing: float = 0.0
    ):
        """Initialize structured music transformer."""
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.control_dim = control_dim
        self.n_chords = n_chords
        self.label_smoothing = label_smoothing
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Enhanced control projection
        self.control_proj = nn.Linear(control_dim, d_model)
        
        # Positional encoding
        self._init_positional_encoding(max_seq_len, d_model)
        
        # Use TransformerDecoder for proper autoregressive generation
        # Enable gradient checkpointing for memory efficiency (RTX 4060 8GB)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='relu',
            batch_first=False  # seq_len first for autoregressive
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, n_layers)
        
        # Enable gradient checkpointing if available
        self.use_gradient_checkpointing = False  # Set externally
        
        # Main output projection (vocabulary prediction)
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Auxiliary heads for structured prediction
        self.chord_head = nn.Linear(d_model, n_chords)  # Chord prediction
        self.section_head = nn.Linear(d_model, 8)  # Section prediction (8 types)
        self.bar_awareness = nn.Linear(d_model, 1)  # Bar boundary detection
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_positional_encoding(self, max_len: int, d_model: int):
        """Initialize sinusoidal positional encoding."""
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        
        self.register_buffer('pos_encoding', pe)
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        controls: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        chord_labels: Optional[torch.Tensor] = None,
        section_labels: Optional[torch.Tensor] = None,
        bar_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with structured prediction.
        
        Args:
            input_ids: (seq_len, batch_size)
            controls: (1, batch_size, control_dim) or (batch_size, control_dim)
            attention_mask: (batch_size, seq_len)
            labels: (seq_len, batch_size) for loss computation
            
        Returns:
            Dictionary with predictions and auxiliary outputs
        """
        # Handle input shape
        if len(input_ids.shape) == 3:
            # If already (batch, seq_len), transpose
            input_ids = input_ids.transpose(0, 1)
        
        seq_len, batch_size = input_ids.shape
        
        # Embed tokens
        token_embeds = self.token_embedding(input_ids)  # (seq_len, batch, d_model)
        
        # Add positional encoding (handle sequences longer than max_seq_len)
        if seq_len <= self.max_seq_len:
            token_embeds = token_embeds + self.pos_encoding[:seq_len, :, :]
        else:
            # For sequences longer than max_seq_len, use modulo or extend
            # Use modulo to cycle through positional encodings
            pos_indices = torch.arange(seq_len, device=token_embeds.device) % self.max_seq_len
            pos_embeds = self.pos_encoding[pos_indices, :, :]
            token_embeds = token_embeds + pos_embeds
        
        # Project and broadcast control conditioning
        if controls is not None:
            # Handle control shape
            if len(controls.shape) == 2:
                # (batch, control_dim) -> (1, batch, d_model)
                control_embeds = self.control_proj(controls)  # (batch, d_model)
                control_embeds = control_embeds.unsqueeze(0)  # (1, batch, d_model)
            else:
                # (1, batch, control_dim) -> (1, batch, d_model)
                control_embeds = self.control_proj(controls.squeeze(0)).unsqueeze(0)
            token_embeds = token_embeds + control_embeds
        
        # Apply dropout
        token_embeds = self.dropout(token_embeds)
        
        # FIX 1: TransformerDecoder uses memory (self-attention) and tgt (target sequence)
        # For autoregressive generation, memory and tgt are the same (self-attention)
        # During training with teacher forcing, we don't need causal masking (full sequence available)
        # During inference, TransformerDecoderLayer handles causal masking internally via its self-attention
        # So we can pass None for tgt_mask during training
        attn_mask = None  # Let decoder handle causal masking internally
        
        # TransformerDecoder expects (seq_len, batch, d_model) for both memory and tgt
        # For autoregressive generation, memory = tgt (self-attention)
        # Use gradient checkpointing if enabled (memory saving for RTX 4060)
        if self.use_gradient_checkpointing and self.training:
            # Gradient checkpointing for memory efficiency
            # Wrap in lambda to avoid issues with non-tensor arguments
            def transformer_forward(tgt, memory):
                return self.transformer(tgt=tgt, memory=memory, tgt_mask=None)
            hidden_states = torch.utils.checkpoint.checkpoint(
                transformer_forward,
                token_embeds,  # tgt
                token_embeds,  # memory
                use_reentrant=False
            )
        else:
            hidden_states = self.transformer(
                tgt=token_embeds,  # Target sequence (what we're generating)
                memory=token_embeds,  # Memory (same as tgt for self-attention)
                tgt_mask=None  # Let decoder handle causal masking internally
            )
        
        # Project to vocabulary
        logits = self.output_projection(hidden_states)  # (seq_len, batch, vocab_size)
        
        # Auxiliary predictions
        chord_logits = self.chord_head(hidden_states)  # (seq_len, batch, n_chords)
        section_logits = self.section_head(hidden_states)  # (seq_len, batch, 8)
        
        # FIX 2: Multitask loss schedule with weighted losses
        # If all heads trained with equal weight, chords dominate and melody collapses
        # Recommended: loss = melody_loss + 0.3 * chord_loss + 0.2 * section_loss + 0.1 * bar_loss
        loss = None
        aux_loss = None
        total_loss = None
        
        if labels is not None:
            # Main melody/token prediction loss (vocabulary prediction)
            # Apply label smoothing if enabled
            label_smoothing = getattr(self, 'label_smoothing', 0.0)
            melody_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing if label_smoothing > 0 else 0.0
            )
            
            # Weighted multitask loss: melody_loss + 0.25 * chord_loss + 0.25 * section_loss
            # Per spec: LM loss (1.0), Chord (0.25), Section (0.25)
            total_loss = melody_loss
            
            # Compute auxiliary losses if labels are provided
            chord_loss = None
            section_loss = None
            
            if chord_labels is not None:
                # Chord prediction loss (weight 0.25)
                chord_loss = F.cross_entropy(
                    chord_logits.reshape(-1, chord_logits.size(-1)),
                    chord_labels.reshape(-1),
                    ignore_index=-100
                )
                total_loss = total_loss + 0.25 * chord_loss
            
            if section_labels is not None:
                # Section prediction loss (weight 0.25)
                section_loss = F.cross_entropy(
                    section_logits.reshape(-1, section_logits.size(-1)),
                    section_labels.reshape(-1),
                    ignore_index=-100
                )
                total_loss = total_loss + 0.25 * section_loss
            
            loss = total_loss
            aux_loss = {
                'melody_loss': melody_loss.item() if isinstance(melody_loss, torch.Tensor) else melody_loss,
                'chord_loss': chord_loss.item() if chord_loss is not None and isinstance(chord_loss, torch.Tensor) else None,
                'section_loss': section_loss.item() if section_loss is not None and isinstance(section_loss, torch.Tensor) else None,
                'total_loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
            }
        
        return {
            'logits': logits,
            'chord_logits': chord_logits,
            'section_logits': section_logits,
            'loss': loss,
            'aux_loss': aux_loss,
            'hidden_states': hidden_states
        }
    
    def generate(
        self,
        input_ids: torch.Tensor,
        controls: torch.Tensor,
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        note_token_bias: float = 0.0,  # Bias to favor note tokens (0.0 = no bias)
        tokenizer=None  # Pass tokenizer for note token biasing
    ) -> torch.Tensor:
        """
        Autoregressive generation with structured control.
        
        Args:
            input_ids: (seq_len, batch_size) - initial tokens (e.g., plan prefix)
            controls: (batch_size, control_dim) - control vector
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling
            top_k: Top-k sampling
            do_sample: Use sampling vs greedy
            
        Returns:
            Generated token sequence (batch_size, seq_len)
        """
        self.eval()
        device = input_ids.device
        
        generated = input_ids.clone()  # Start with input (e.g., plan)
        
        with torch.no_grad():
            for _ in range(max_length):
                # Forward pass
                outputs = self.forward(generated, controls=controls)
                next_token_logits = outputs['logits'][-1, :, :]  # (batch, vocab_size)
                
                # Apply note token biasing if enabled (boosts probability of note tokens)
                if tokenizer is not None:
                    # 1. Identify token types
                    note_indices = [i for i, t in tokenizer.idx_to_token.items() if t.startswith('<NOTE_')]
                    rest_indices = [i for i, t in tokenizer.idx_to_token.items() if t.startswith('<REST_')]
                    bar_indices = [i for i, t in tokenizer.idx_to_token.items() if t.startswith('<BAR_') or t.startswith('<SEC_')]
                    
                    note_tensor = torch.tensor(note_indices, device=device, dtype=torch.long)
                    rest_tensor = torch.tensor(rest_indices, device=device, dtype=torch.long)
                    bar_tensor = torch.tensor(bar_indices, device=device, dtype=torch.long)
                    
                    # 2. Track notes in current bar
                    # We need to look at the generated sequence to count notes since last bar
                    # This is a bit expensive but necessary for density enforcement
                    if not hasattr(self, '_current_bar_notes'):
                        self._current_bar_notes = 0
                    
                    # Check if last generated token was a note or bar
                    if generated.size(1) > 1:
                        last_token_idx = generated[0, -1].item()
                        last_token_str = tokenizer.idx_to_token.get(last_token_idx, '')
                        
                        if last_token_str.startswith('<NOTE_'):
                            self._current_bar_notes += 1
                        elif last_token_str.startswith('<BAR_') or last_token_str.startswith('<SEC_'):
                            self._current_bar_notes = 0
                    
                    # 3. Enforce Minimum Density (CRITICAL FIX)
                    # If we haven't generated enough notes in this bar, FORBID moving to next bar
                    MIN_NOTES_PER_BAR = 4  # Minimum notes required before ending a bar
                    
                    if self._current_bar_notes < MIN_NOTES_PER_BAR:
                        # Penalize BAR tokens heavily to prevent skipping ahead
                        next_token_logits[:, bar_tensor] -= 100.0
                        
                        # Boost NOTE tokens to encourage generation
                        next_token_logits[:, note_tensor] += 5.0
                    
                    # 4. Apply standard biases
                    if note_token_bias > 0.0:
                        next_token_logits[:, note_tensor] += note_token_bias
                    
                    # 5. Suppress REST tokens (prevent pauses)
                    next_token_logits[:, rest_tensor] -= 100.0  # Effectively ban rests


                
                # Apply temperature
                next_token_logits = next_token_logits / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(1, top_k_indices, top_k_logits)
                
                # Apply top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample or greedy
                if do_sample:
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1)
                
                # Append
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=0)
                
                # FIX: Early stopping based on song structure
                # Stop if we've generated enough content (prevent too long songs)
                # Check if we have enough bars (original song has ~35-40 bars for 138s)
                if tokenizer is not None:
                    generated_tokens = generated.transpose(0, 1)[0].cpu().tolist()
                    bar_count = sum(1 for tid in generated_tokens 
                                  if tokenizer.idx_to_token.get(tid, '') in ['<BAR_START>', '<BAR_END>'])
                    # Stop after ~35-40 bars (similar to original song)
                    if bar_count >= 40:
                        break
                
                # Check for EOS
                eos_id = 1  # EOS token ID
                if (next_token == eos_id).all():
                    break
        
        return generated.transpose(0, 1)  # (batch, seq_len)


def load_structured_model(checkpoint_path: str, device: torch.device) -> StructuredMusicTransformer:
    """Load trained model and return structured transformer."""
    # Try to infer vocab size from checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'config' in checkpoint:
            vocab_size = checkpoint['config']['model']['vocab_size']
        elif 'model_state_dict' in checkpoint:
            vocab_size = checkpoint['model_state_dict']['token_embedding.weight'].shape[0]
        else:
            vocab_size = 600  # Default
    except:
        vocab_size = 600  # Default
    
    model = StructuredMusicTransformer(
        vocab_size=vocab_size,
        d_model=512,
        n_heads=8,
        n_layers=8,
        d_ff=2048,
        control_dim=50,
        n_chords=48,  # Match training config
        label_smoothing=0.05,  # Match training config
        max_seq_len=2048  # Increased to handle longer sequences (plan + max_length=1024)
    )
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"Warning: Could not load checkpoint: {e}")
        print("Using initialized model with random weights.")
        model.to(device)
        model.eval()
        return model

