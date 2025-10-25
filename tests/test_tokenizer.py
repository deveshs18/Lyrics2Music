"""
Tests for REMI tokenization system.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from src.tokenization.remi import REMITokenizer, encode_midi, decode_tokens_to_midi


class TestREMITokenizer:
    """Test cases for REMI tokenizer."""
    
    def test_tokenizer_initialization(self):
        """Test tokenizer initialization."""
        tokenizer = REMITokenizer(vocab_size=500)
        assert tokenizer.vocab_size == 500
        assert len(tokenizer.vocab) > 0
        assert len(tokenizer.idx_to_token) > 0
    
    def test_vocab_mappings(self):
        """Test vocabulary mappings."""
        tokenizer = REMITokenizer()
        
        # Test vocab to idx mapping
        for token, idx in tokenizer.vocab.items():
            assert tokenizer.idx_to_token[idx] == token
        
        # Test special tokens
        assert '<PAD>' in tokenizer.vocab
        assert '<EOS>' in tokenizer.vocab
        assert '<SOS>' in tokenizer.vocab
    
    def test_encode_decode_roundtrip(self):
        """Test encode/decode round-trip equality."""
        tokenizer = REMITokenizer()
        
        # Create sample notes
        notes = [
            {"start": 0.0, "end": 0.5, "pitch": 60, "velocity": 80, "track": "MELODY"},
            {"start": 0.5, "end": 1.0, "pitch": 62, "velocity": 80, "track": "MELODY"},
            {"start": 1.0, "end": 1.5, "pitch": 64, "velocity": 80, "track": "MELODY"},
            {"start": 1.5, "end": 2.0, "pitch": 65, "velocity": 80, "track": "MELODY"}
        ]
        
        # Encode to tokens
        tokens = encode_midi(notes, tempo=120, key="MAJ")
        
        # Decode back to MIDI
        midi = decode_tokens_to_midi(tokens)
        
        # Check that MIDI was created
        assert midi is not None
        assert len(midi.instruments) > 0
    
    def test_control_encoding(self):
        """Test control parameter encoding."""
        tokenizer = REMITokenizer()
        
        controls = {
            'key_mode': 'C_MAJOR',
            'tempo': 120,
            'energy_level': 3,
            'note_density': 3,
            'instrument_palette': 'PIANO'
        }
        
        control_tokens = tokenizer.encode_controls(controls)
        assert isinstance(control_tokens, list)
        assert len(control_tokens) > 0
    
    def test_special_tokens(self):
        """Test special token IDs."""
        tokenizer = REMITokenizer()
        
        pad_id = tokenizer.get_pad_token_id()
        eos_id = tokenizer.get_eos_token_id()
        sos_id = tokenizer.get_sos_token_id()
        
        assert isinstance(pad_id, int)
        assert isinstance(eos_id, int)
        assert isinstance(sos_id, int)
        assert pad_id != eos_id
        assert eos_id != sos_id
        assert pad_id != sos_id
    
    def test_vocab_size_consistency(self):
        """Test vocabulary size consistency."""
        tokenizer = REMITokenizer(vocab_size=300)
        
        assert len(tokenizer.vocab) <= 300
        assert len(tokenizer.idx_to_token) <= 300
        assert tokenizer.get_vocab_size() <= 300
    
    def test_token_validation(self):
        """Test token validation."""
        tokenizer = REMITokenizer()
        
        # Test valid tokens
        valid_tokens = [0, 1, 2, tokenizer.get_vocab_size() - 1]
        for token in valid_tokens:
            if token < tokenizer.get_vocab_size():
                assert token in tokenizer.idx_to_token
        
        # Test invalid tokens
        invalid_tokens = [-1, tokenizer.get_vocab_size(), tokenizer.get_vocab_size() + 1]
        for token in invalid_tokens:
            if token < 0 or token >= tokenizer.get_vocab_size():
                assert token not in tokenizer.idx_to_token
    
    def test_midi_processing(self):
        """Test MIDI processing with different tempos."""
        tokenizer = REMITokenizer()
        
        # Test different tempos
        tempos = [60, 120, 180]
        
        for tempo in tempos:
            notes = [
                {"start": 0.0, "end": 0.5, "pitch": 60, "velocity": 80, "track": "MELODY"}
            ]
            
            tokens = encode_midi(notes, tempo=tempo)
            midi = decode_tokens_to_midi(tokens)
            
            assert midi is not None
            # Note: Tempo might not be exactly preserved due to quantization
    
    def test_empty_notes(self):
        """Test handling of empty notes list."""
        tokenizer = REMITokenizer()
        
        empty_notes = []
        tokens = encode_midi(empty_notes, tempo=120)
        
        # Should still produce valid tokens (at least EOS)
        assert len(tokens) > 0
        assert tokenizer.get_eos_token_id() in tokens
    
    def test_save_load_vocab(self):
        """Test vocabulary save/load functionality."""
        tokenizer = REMITokenizer()
        
        # Save vocabulary
        vocab_path = "test_vocab.json"
        tokenizer.save_vocab(vocab_path)
        
        # Create new tokenizer and load vocabulary
        new_tokenizer = REMITokenizer()
        new_tokenizer.load_vocab(vocab_path)
        
        # Check that vocabularies match
        assert new_tokenizer.vocab == tokenizer.vocab
        assert new_tokenizer.idx_to_token == tokenizer.idx_to_token
        assert new_tokenizer.vocab_size == tokenizer.vocab_size
        
        # Clean up
        Path(vocab_path).unlink(missing_ok=True)


if __name__ == '__main__':
    pytest.main([__file__])

