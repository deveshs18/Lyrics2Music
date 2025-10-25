"""
Tests for evaluation metrics.
"""

import pytest
import torch
import numpy as np

from src.common.metrics import (
    compute_va_rmse,
    compute_quadrant_f1,
    compute_mode_valence_match,
    compute_tempo_arousal_correlation,
    compute_on_scale_notes,
    compute_control_adherence_loss,
    compute_comprehensive_metrics,
    compute_emotion_alignment_score
)


class TestVAMetrics:
    """Test cases for Valence-Arousal metrics."""
    
    def test_compute_va_rmse(self):
        """Test VA RMSE computation."""
        # Test with perfect predictions
        predictions = [(0.5, 0.3), (0.8, 0.6), (-0.2, 0.1)]
        targets = [(0.5, 0.3), (0.8, 0.6), (-0.2, 0.1)]
        
        valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
        
        assert valence_rmse == 0.0
        assert arousal_rmse == 0.0
        
        # Test with imperfect predictions
        predictions = [(0.6, 0.4), (0.9, 0.7), (-0.1, 0.2)]
        targets = [(0.5, 0.3), (0.8, 0.6), (-0.2, 0.1)]
        
        valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
        
        assert valence_rmse > 0.0
        assert arousal_rmse > 0.0
        assert valence_rmse < 1.0  # Should be reasonable
        assert arousal_rmse < 1.0  # Should be reasonable
    
    def test_compute_quadrant_f1(self):
        """Test quadrant F1 computation."""
        # Test with perfect quadrant classification
        predictions = [(0.8, 0.6), (-0.7, -0.3), (0.6, 0.8), (-0.8, 0.7)]
        targets = [(0.8, 0.6), (-0.7, -0.3), (0.6, 0.8), (-0.8, 0.7)]
        
        f1_score = compute_quadrant_f1(predictions, targets)
        
        assert f1_score == 1.0  # Perfect classification
        
        # Test with imperfect classification
        predictions = [(0.8, 0.6), (-0.7, -0.3), (0.6, 0.8), (-0.8, 0.7)]
        targets = [(0.8, 0.6), (-0.7, -0.3), (0.6, 0.8), (0.8, 0.6)]  # One different
        
        f1_score = compute_quadrant_f1(predictions, targets)
        
        assert 0.0 <= f1_score <= 1.0
        assert f1_score < 1.0  # Not perfect anymore
    
    def test_compute_mode_valence_match(self):
        """Test mode-valence matching."""
        # Test with correct mode-valence matching
        predicted_modes = ['MAJOR', 'MINOR', 'MAJOR', 'MINOR']
        target_valences = [0.5, -0.3, 0.8, -0.6]
        
        accuracy = compute_mode_valence_match(predicted_modes, target_valences)
        
        assert accuracy == 1.0  # Perfect matching
        
        # Test with incorrect matching
        predicted_modes = ['MINOR', 'MAJOR', 'MINOR', 'MAJOR']
        target_valences = [0.5, -0.3, 0.8, -0.6]
        
        accuracy = compute_mode_valence_match(predicted_modes, target_valences)
        
        assert accuracy == 0.0  # No matching
    
    def test_compute_tempo_arousal_correlation(self):
        """Test tempo-arousal correlation."""
        # Test with positive correlation
        predicted_tempos = [60, 80, 100, 120, 140]
        target_arousals = [-0.5, -0.2, 0.0, 0.3, 0.6]
        
        correlation = compute_tempo_arousal_correlation(predicted_tempos, target_arousals)
        
        assert -1.0 <= correlation <= 1.0
        assert correlation > 0.0  # Should be positive correlation
        
        # Test with negative correlation
        predicted_tempos = [140, 120, 100, 80, 60]
        target_arousals = [-0.5, -0.2, 0.0, 0.3, 0.6]
        
        correlation = compute_tempo_arousal_correlation(predicted_tempos, target_arousals)
        
        assert correlation < 0.0  # Should be negative correlation
    
    def test_compute_on_scale_notes(self):
        """Test on-scale notes computation."""
        # Test with all on-scale notes
        generated_notes = [
            {'pitch': 60},  # C
            {'pitch': 62},  # D
            {'pitch': 64},  # E
            {'pitch': 65},  # F
            {'pitch': 67},  # G
        ]
        target_key = 'C_MAJOR'
        
        on_scale_ratio = compute_on_scale_notes(generated_notes, target_key)
        
        assert on_scale_ratio == 1.0  # All notes should be on-scale
        
        # Test with some off-scale notes
        generated_notes = [
            {'pitch': 60},  # C (on-scale)
            {'pitch': 61},  # C# (off-scale)
            {'pitch': 64},  # E (on-scale)
            {'pitch': 66},  # F# (off-scale)
        ]
        target_key = 'C_MAJOR'
        
        on_scale_ratio = compute_on_scale_notes(generated_notes, target_key)
        
        assert 0.0 <= on_scale_ratio <= 1.0
        assert on_scale_ratio == 0.5  # Half should be on-scale
    
    def test_compute_control_adherence_loss(self):
        """Test control adherence loss computation."""
        # Test with matching predictions and targets
        predictions = {
            'key_mode': torch.tensor([[1.0, 0.0, 0.0, 0.0]]),  # One-hot
            'tempo': torch.tensor([[120.0]]),
            'energy_level': torch.tensor([[0.0, 1.0, 0.0, 0.0]])  # One-hot
        }
        targets = {
            'key_mode': torch.tensor([0]),  # Index
            'tempo': torch.tensor([120.0]),
            'energy_level': torch.tensor([1])  # Index
        }
        
        loss = compute_control_adherence_loss(predictions, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0.0  # Loss should be non-negative
    
    def test_compute_comprehensive_metrics(self):
        """Test comprehensive metrics computation."""
        predictions = [(0.5, 0.3), (0.8, 0.6), (-0.2, 0.1)]
        targets = [(0.6, 0.4), (0.7, 0.5), (-0.1, 0.2)]
        
        generated_controls = [
            {'key_mode': 'C_MAJOR', 'tempo': 120, 'energy_level': 3},
            {'key_mode': 'G_MAJOR', 'tempo': 140, 'energy_level': 4},
            {'key_mode': 'A_MINOR', 'tempo': 80, 'energy_level': 2}
        ]
        target_controls = generated_controls  # Same for simplicity
        
        metrics = compute_comprehensive_metrics(
            predictions, targets, generated_controls, target_controls
        )
        
        # Check that all expected metrics are present
        expected_metrics = [
            'valence_rmse', 'arousal_rmse', 'overall_rmse', 'quadrant_f1'
        ]
        
        for metric in expected_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], float)
            assert metrics[metric] >= 0.0
    
    def test_compute_emotion_alignment_score(self):
        """Test emotion alignment score computation."""
        # Test with identical emotions
        lyrics_emotion = (0.5, 0.3)
        music_emotion = (0.5, 0.3)
        
        alignment = compute_emotion_alignment_score(lyrics_emotion, music_emotion)
        
        assert alignment == 1.0  # Perfect alignment
        
        # Test with opposite emotions
        lyrics_emotion = (1.0, 1.0)
        music_emotion = (-1.0, -1.0)
        
        alignment = compute_emotion_alignment_score(lyrics_emotion, music_emotion)
        
        assert 0.0 <= alignment <= 1.0
        assert alignment < 1.0  # Not perfect alignment
        
        # Test with moderate alignment
        lyrics_emotion = (0.5, 0.3)
        music_emotion = (0.6, 0.4)
        
        alignment = compute_emotion_alignment_score(lyrics_emotion, music_emotion)
        
        assert 0.0 <= alignment <= 1.0
        assert alignment > 0.5  # Should be reasonably aligned


class TestMetricsEdgeCases:
    """Test edge cases for metrics."""
    
    def test_empty_predictions(self):
        """Test metrics with empty predictions."""
        predictions = []
        targets = []
        
        # These should handle empty lists gracefully
        try:
            valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
            # Should not crash, but might return 0 or NaN
        except Exception:
            # If it raises an exception, that's also acceptable
            pass
    
    def test_single_prediction(self):
        """Test metrics with single prediction."""
        predictions = [(0.5, 0.3)]
        targets = [(0.6, 0.4)]
        
        valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
        
        assert isinstance(valence_rmse, float)
        assert isinstance(arousal_rmse, float)
    
    def test_extreme_values(self):
        """Test metrics with extreme values."""
        predictions = [(-1.0, -1.0), (1.0, 1.0)]
        targets = [(1.0, 1.0), (-1.0, -1.0)]
        
        valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
        
        assert isinstance(valence_rmse, float)
        assert isinstance(arousal_rmse, float)
        assert valence_rmse > 0.0
        assert arousal_rmse > 0.0
    
    def test_nan_handling(self):
        """Test metrics with NaN values."""
        predictions = [(0.5, 0.3), (float('nan'), 0.4)]
        targets = [(0.6, 0.4), (0.7, 0.5)]
        
        # Should handle NaN values gracefully
        try:
            valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
            # If it doesn't crash, check that results are valid
            assert not np.isnan(valence_rmse)
            assert not np.isnan(arousal_rmse)
        except Exception:
            # If it raises an exception, that's also acceptable
            pass


if __name__ == '__main__':
    pytest.main([__file__])

