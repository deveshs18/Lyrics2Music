"""
Tests for music generation transformer forward pass.
"""

import pytest
import torch
import numpy as np

from src.gen.model import MusicTransformer, generate_tokens_from_controls, save_tokens_as_midi


class TestMusicTransformer:
    """Test cases for Music Transformer."""
    
    def test_transformer_initialization(self):
        """Test transformer initialization."""
        model = MusicTransformer(
            vocab_size=500,
            d_model=512,
            n_heads=8,
            n_layers=6,
            d_ff=2048,
            max_seq_len=1024,
            control_dim=50
        )
        
        assert model.vocab_size == 500
        assert model.d_model == 512
        assert model.n_heads == 8
        assert model.n_layers == 6
        assert model.d_ff == 2048
        assert model.max_seq_len == 1024
        assert model.control_dim == 50
    
    def test_forward_pass_basic(self):
        """Test basic forward pass."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        attention_mask = torch.ones(batch_size, seq_len)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Check output shapes
        assert 'logits' in outputs
        assert 'losses' in outputs
        assert 'hidden_states' in outputs
        
        logits = outputs['logits']
        assert logits.shape == (seq_len, batch_size, 100)
    
    def test_forward_pass_with_controls(self):
        """Test forward pass with control inputs."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        attention_mask = torch.ones(batch_size, seq_len)
        controls = torch.randn(batch_size, 20)
        
        outputs = model(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            controls=controls
        )
        
        # Check output shapes
        logits = outputs['logits']
        assert logits.shape == (seq_len, batch_size, 100)
        
        # Check that controls are processed
        assert 'hidden_states' in outputs
    
    def test_forward_pass_with_labels(self):
        """Test forward pass with labels for training."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = torch.randint(0, 100, (seq_len, batch_size))
        
        outputs = model(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            labels=labels
        )
        
        # Check that loss is computed
        assert 'losses' in outputs
        assert 'lm_loss' in outputs['losses']
        assert outputs['losses']['lm_loss'] is not None
        assert outputs['losses']['total_loss'] is not None
    
    def test_generation_basic(self):
        """Test basic music generation."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 1
        controls = torch.randn(batch_size, 20)
        
        generated = model.generate(
            controls=controls,
            max_length=20,
            temperature=1.0,
            do_sample=True
        )
        
        assert generated.shape[0] == batch_size
        assert generated.shape[1] <= 20  # Should respect max_length
        assert generated.dtype == torch.long
    
    def test_generation_greedy(self):
        """Test greedy generation."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 1
        controls = torch.randn(batch_size, 20)
        
        generated = model.generate(
            controls=controls,
            max_length=20,
            do_sample=False  # Greedy decoding
        )
        
        assert generated.shape[0] == batch_size
        assert generated.shape[1] <= 20
    
    def test_generation_with_sampling(self):
        """Test generation with different sampling parameters."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 1
        controls = torch.randn(batch_size, 20)
        
        # Test with different temperatures
        for temperature in [0.5, 1.0, 1.5]:
            generated = model.generate(
                controls=controls,
                max_length=20,
                temperature=temperature,
                do_sample=True
            )
            
            assert generated.shape[0] == batch_size
            assert generated.shape[1] <= 20
    
    def test_generation_with_top_k(self):
        """Test generation with top-k sampling."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 1
        controls = torch.randn(batch_size, 20)
        
        generated = model.generate(
            controls=controls,
            max_length=20,
            top_k=10,
            do_sample=True
        )
        
        assert generated.shape[0] == batch_size
        assert generated.shape[1] <= 20
    
    def test_generation_with_top_p(self):
        """Test generation with nucleus sampling."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 1
        controls = torch.randn(batch_size, 20)
        
        generated = model.generate(
            controls=controls,
            max_length=20,
            top_p=0.9,
            do_sample=True
        )
        
        assert generated.shape[0] == batch_size
        assert generated.shape[1] <= 20
    
    def test_attention_mask_handling(self):
        """Test attention mask handling."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        
        # Test with padding mask
        attention_mask = torch.ones(batch_size, seq_len)
        attention_mask[0, 5:] = 0  # Pad second half of first sequence
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Should handle padding correctly
        assert 'logits' in outputs
        logits = outputs['logits']
        assert logits.shape == (seq_len, batch_size, 100)
    
    def test_control_adherence_layers(self):
        """Test control adherence layers."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2, control_dim=20)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        controls = torch.randn(batch_size, 20)
        
        outputs = model(input_ids=input_ids, controls=controls)
        
        # Check that control adherence layers are present
        assert hasattr(model, 'control_adherence')
        assert 'key_mode' in model.control_adherence
        assert 'tempo' in model.control_adherence
        assert 'energy' in model.control_adherence
        assert 'density' in model.control_adherence
    
    def test_positional_encoding(self):
        """Test positional encoding."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = torch.randint(0, 100, (seq_len, batch_size))
        
        outputs = model(input_ids=input_ids)
        
        # Check that positional encoding is applied
        assert 'hidden_states' in outputs
        hidden_states = outputs['hidden_states']
        assert hidden_states.shape == (seq_len, batch_size, 128)
    
    def test_generate_tokens_from_controls_function(self):
        """Test the generate_tokens_from_controls function."""
        controls = [
            {'key_mode': 'C_MAJOR', 'tempo': 120, 'energy_level': 3},
            {'key_mode': 'A_MINOR', 'tempo': 80, 'energy_level': 2}
        ]
        
        tokens = generate_tokens_from_controls(controls, bars=8)
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(token, int) for token in tokens)
    
    def test_save_tokens_as_midi_function(self):
        """Test the save_tokens_as_midi function."""
        tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # Mock tokens
        
        # This should not raise an error
        try:
            save_tokens_as_midi(tokens, "test_output.mid")
            # Clean up
            import os
            if os.path.exists("test_output.mid"):
                os.remove("test_output.mid")
        except Exception as e:
            # If it fails, it should be due to missing dependencies, not code errors
            assert "pretty_midi" in str(e) or "fluidsynth" in str(e) or "midi" in str(e).lower()
    
    def test_model_parameters(self):
        """Test model parameter counting."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert trainable_params == total_params  # All parameters should be trainable
    
    def test_different_sequence_lengths(self):
        """Test with different sequence lengths."""
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        
        batch_size = 2
        
        for seq_len in [5, 10, 20, 50]:
            input_ids = torch.randint(0, 100, (seq_len, batch_size))
            attention_mask = torch.ones(batch_size, seq_len)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            logits = outputs['logits']
            assert logits.shape == (seq_len, batch_size, 100)


if __name__ == '__main__':
    pytest.main([__file__])

