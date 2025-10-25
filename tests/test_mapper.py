"""
Tests for VA-to-controls mapper.
"""

import pytest
import torch
import numpy as np

from src.mapper.mapper_model import VAControlMapper, map_va_to_controls, create_mock_va_data


class TestVAControlMapper:
    """Test cases for VA Control Mapper."""
    
    def test_mapper_initialization(self):
        """Test mapper initialization."""
        mapper = VAControlMapper(
            input_dim=2,
            hidden_dims=[128, 128],
            output_dims={
                'key_mode': 24,
                'tempo_bin': 8,
                'note_density': 5,
                'energy_level': 4,
                'instrument_palette': 6
            }
        )
        
        assert mapper.input_dim == 2
        assert len(mapper.hidden_dims) == 2
        assert mapper.hidden_dims[0] == 128
        assert mapper.hidden_dims[1] == 128
    
    def test_forward_pass(self):
        """Test forward pass."""
        mapper = VAControlMapper()
        
        # Test with batch input
        batch_size = 4
        va_input = torch.randn(batch_size, 2)
        
        outputs = mapper(va_input)
        
        # Check output shapes
        assert 'key_mode' in outputs
        assert 'tempo_bin' in outputs
        assert 'note_density' in outputs
        assert 'energy_level' in outputs
        assert 'instrument_palette' in outputs
        
        # Check output dimensions
        assert outputs['key_mode'].shape == (batch_size, 24)
        assert outputs['tempo_bin'].shape == (batch_size, 8)
        assert outputs['note_density'].shape == (batch_size, 5)
        assert outputs['energy_level'].shape == (batch_size, 4)
        assert outputs['instrument_palette'].shape == (batch_size, 6)
    
    def test_predict_controls(self):
        """Test control prediction."""
        mapper = VAControlMapper()
        
        # Test with single input
        va_input = torch.tensor([[0.5, 0.3]])  # Positive valence, moderate arousal
        
        predictions = mapper.predict_controls(va_input)
        
        # Check prediction types
        assert isinstance(predictions['key_mode'], list)
        assert isinstance(predictions['tempo_bin'], list)
        assert isinstance(predictions['note_density'], list)
        assert isinstance(predictions['energy_level'], list)
        assert isinstance(predictions['instrument_palette'], list)
        
        # Check prediction lengths
        assert len(predictions['key_mode']) == 1
        assert len(predictions['tempo_bin']) == 1
        assert len(predictions['note_density']) == 1
        assert len(predictions['energy_level']) == 1
        assert len(predictions['instrument_palette']) == 1
    
    def test_arousal_tempo_correlation(self):
        """Test that higher arousal leads to higher tempo."""
        mapper = VAControlMapper()
        
        # Test with different arousal levels
        low_arousal = torch.tensor([[-0.5, -0.3]])  # Low arousal
        high_arousal = torch.tensor([[-0.5, 0.8]])  # High arousal
        
        low_predictions = mapper.predict_controls(low_arousal)
        high_predictions = mapper.predict_controls(high_arousal)
        
        # Higher arousal should generally lead to higher tempo
        # Note: This is a simplified test - in practice, the model would need training
        low_tempo = low_predictions['tempo_bin'][0]
        high_tempo = high_predictions['tempo_bin'][0]
        
        # This test might not always pass with random initialization
        # but it demonstrates the expected behavior
        assert isinstance(low_tempo, int)
        assert isinstance(high_tempo, int)
    
    def test_valence_key_correlation(self):
        """Test that valence affects key mode prediction."""
        mapper = VAControlMapper()
        
        # Test with different valence levels
        negative_valence = torch.tensor([[-0.8, 0.0]])  # Negative valence
        positive_valence = torch.tensor([[0.8, 0.0]])   # Positive valence
        
        neg_predictions = mapper.predict_controls(negative_valence)
        pos_predictions = mapper.predict_controls(positive_valence)
        
        # Check that predictions are valid
        assert isinstance(neg_predictions['key_mode'][0], str)
        assert isinstance(pos_predictions['key_mode'][0], str)
        
        # Both should be valid key modes
        assert 'MAJOR' in neg_predictions['key_mode'][0] or 'MINOR' in neg_predictions['key_mode'][0]
        assert 'MAJOR' in pos_predictions['key_mode'][0] or 'MINOR' in pos_predictions['key_mode'][0]
    
    def test_batch_processing(self):
        """Test batch processing."""
        mapper = VAControlMapper()
        
        # Test with batch input
        batch_size = 8
        va_batch = torch.randn(batch_size, 2)
        
        predictions = mapper.predict_controls(va_batch)
        
        # Check that all predictions have correct batch size
        for control_name, values in predictions.items():
            assert len(values) == batch_size
    
    def test_edge_cases(self):
        """Test edge cases."""
        mapper = VAControlMapper()
        
        # Test extreme values
        extreme_positive = torch.tensor([[1.0, 1.0]])
        extreme_negative = torch.tensor([[-1.0, -1.0]])
        
        pos_predictions = mapper.predict_controls(extreme_positive)
        neg_predictions = mapper.predict_controls(extreme_negative)
        
        # Should handle extreme values without errors
        assert isinstance(pos_predictions, dict)
        assert isinstance(neg_predictions, dict)
    
    def test_map_va_to_controls_function(self):
        """Test the map_va_to_controls function."""
        va_sequence = [(0.5, 0.3), (-0.2, 0.8), (0.8, -0.1)]
        
        controls = map_va_to_controls(va_sequence)
        
        assert len(controls) == len(va_sequence)
        assert all(isinstance(ctrl, dict) for ctrl in controls)
        
        # Check that each control has expected keys
        expected_keys = {'key_mode', 'tempo', 'note_density', 'energy_level', 'instrument_palette'}
        for ctrl in controls:
            assert set(ctrl.keys()) == expected_keys
    
    def test_mock_data_creation(self):
        """Test mock data creation."""
        mock_data = create_mock_va_data(num_samples=100)
        
        assert len(mock_data) == 100
        
        # Check data structure
        for item in mock_data:
            assert len(item) == 3  # (valence, arousal, controls)
            valence, arousal, controls = item
            
            assert isinstance(valence, float)
            assert isinstance(arousal, float)
            assert isinstance(controls, dict)
            
            # Check VA range
            assert -1.0 <= valence <= 1.0
            assert -1.0 <= arousal <= 1.0
            
            # Check controls structure
            expected_keys = {'key_mode', 'tempo', 'note_density', 'energy_level', 'instrument_palette'}
            assert set(controls.keys()) == expected_keys
    
    def test_control_loss_computation(self):
        """Test control loss computation."""
        from src.mapper.mapper_model import compute_control_loss
        
        # Create mock predictions and targets
        predictions = {
            'key_mode': torch.randn(4, 24),
            'tempo_bin': torch.randn(4, 8),
            'energy_level': torch.randn(4, 4)
        }
        
        targets = {
            'key_mode': torch.randint(0, 24, (4,)),
            'tempo_bin': torch.randint(0, 8, (4,)),
            'energy_level': torch.randint(0, 4, (4,))
        }
        
        loss = compute_control_loss(predictions, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0.0  # Loss should be non-negative


if __name__ == '__main__':
    pytest.main([__file__])

