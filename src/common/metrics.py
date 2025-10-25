"""
Evaluation metrics for the lyric2music project.
"""

import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.metrics import mean_squared_error, f1_score, accuracy_score
from scipy.stats import pearsonr
import torch
import torch.nn.functional as F


def compute_va_rmse(
    predictions: List[Tuple[float, float]], 
    targets: List[Tuple[float, float]]
) -> Tuple[float, float]:
    """
    Compute RMSE for valence and arousal predictions.
    
    Args:
        predictions: List of predicted (valence, arousal) tuples
        targets: List of target (valence, arousal) tuples
        
    Returns:
        Tuple of (valence_rmse, arousal_rmse)
    """
    pred_v = np.array([v for v, a in predictions])
    pred_a = np.array([a for v, a in predictions])
    target_v = np.array([v for v, a in targets])
    target_a = np.array([a for v, a in targets])
    
    valence_rmse = np.sqrt(mean_squared_error(target_v, pred_v))
    arousal_rmse = np.sqrt(mean_squared_error(target_a, pred_a))
    
    return valence_rmse, arousal_rmse


def compute_quadrant_f1(
    predictions: List[Tuple[float, float]], 
    targets: List[Tuple[float, float]]
) -> float:
    """
    Compute F1 score for VA quadrant classification.
    
    Args:
        predictions: List of predicted (valence, arousal) tuples
        targets: List of target (valence, arousal) tuples
        
    Returns:
        F1 score for quadrant classification
    """
    def get_quadrant(v, a):
        if v >= 0 and a >= 0:
            return 0  # High V, High A
        elif v >= 0 and a < 0:
            return 1  # High V, Low A
        elif v < 0 and a >= 0:
            return 2  # Low V, High A
        else:
            return 3  # Low V, Low A
    
    pred_quadrants = [get_quadrant(v, a) for v, a in predictions]
    target_quadrants = [get_quadrant(v, a) for v, a in targets]
    
    return f1_score(target_quadrants, pred_quadrants, average='weighted')


def compute_mode_valence_match(
    predicted_modes: List[str], 
    target_valences: List[float]
) -> float:
    """
    Compute accuracy of mode-valence matching.
    
    Args:
        predicted_modes: List of predicted musical modes (MAJOR/MINOR)
        target_valences: List of target valence values
        
    Returns:
        Mode-valence match accuracy
    """
    # Convert valence to expected mode
    expected_modes = ['MAJOR' if v >= 0 else 'MINOR' for v in target_valences]
    
    # Convert predicted modes to uppercase for comparison
    pred_modes_upper = [mode.upper() for mode in predicted_modes]
    
    return accuracy_score(expected_modes, pred_modes_upper)


def compute_tempo_arousal_correlation(
    predicted_tempos: List[int], 
    target_arousals: List[float]
) -> float:
    """
    Compute correlation between tempo and arousal.
    
    Args:
        predicted_tempos: List of predicted tempo values
        target_arousals: List of target arousal values
        
    Returns:
        Pearson correlation coefficient
    """
    correlation, _ = pearsonr(predicted_tempos, target_arousals)
    return correlation


def compute_on_scale_notes(
    generated_notes: List[Dict[str, Any]], 
    target_key: str
) -> float:
    """
    Compute percentage of notes that are in the target key.
    
    Args:
        generated_notes: List of note dictionaries with 'pitch' key
        target_key: Target musical key (e.g., 'C_MAJOR', 'A_MINOR')
        
    Returns:
        Percentage of on-scale notes
    """
    # Define major and minor scales
    major_scale = [0, 2, 4, 5, 7, 9, 11]  # C, D, E, F, G, A, B
    minor_scale = [0, 2, 3, 5, 7, 8, 10]  # C, D, Eb, F, G, Ab, Bb
    
    # Extract key and mode
    key_parts = target_key.split('_')
    key_name = key_parts[0]
    mode = key_parts[1] if len(key_parts) > 1 else 'MAJOR'
    
    # Map key names to semitone offsets
    key_offsets = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
        'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11
    }
    
    if key_name not in key_offsets:
        return 0.0
    
    key_offset = key_offsets[key_name]
    scale = major_scale if mode == 'MAJOR' else minor_scale
    
    # Count on-scale notes
    on_scale_count = 0
    total_notes = len(generated_notes)
    
    if total_notes == 0:
        return 0.0
    
    for note in generated_notes:
        pitch = note.get('pitch', 0)
        # Convert MIDI pitch to scale degree
        scale_degree = (pitch - key_offset) % 12
        if scale_degree in scale:
            on_scale_count += 1
    
    return on_scale_count / total_notes


def compute_control_adherence_loss(
    generated_controls: List[Dict[str, Any]], 
    target_controls: List[Dict[str, Any]]
) -> torch.Tensor:
    """
    Compute control adherence loss for generated music.
    
    Args:
        generated_controls: List of generated control dictionaries
        target_controls: List of target control dictionaries
        
    Returns:
        Control adherence loss tensor
    """
    total_loss = 0.0
    num_controls = len(generated_controls)
    
    if num_controls == 0:
        return torch.tensor(0.0)
    
    for gen_ctrl, target_ctrl in zip(generated_controls, target_controls):
        # Key mode loss (categorical)
        if 'key_mode' in gen_ctrl and 'key_mode' in target_ctrl:
            key_loss = F.cross_entropy(
                torch.tensor(gen_ctrl['key_mode']).unsqueeze(0),
                torch.tensor(target_ctrl['key_mode']).unsqueeze(0)
            )
            total_loss += key_loss
        
        # Tempo loss (regression)
        if 'tempo' in gen_ctrl and 'tempo' in target_ctrl:
            tempo_loss = F.mse_loss(
                torch.tensor(gen_ctrl['tempo']).float(),
                torch.tensor(target_ctrl['tempo']).float()
            )
            total_loss += tempo_loss
        
        # Energy level loss (categorical)
        if 'energy_level' in gen_ctrl and 'energy_level' in target_ctrl:
            energy_loss = F.cross_entropy(
                torch.tensor(gen_ctrl['energy_level']).unsqueeze(0),
                torch.tensor(target_ctrl['energy_level']).unsqueeze(0)
            )
            total_loss += energy_loss
    
    return total_loss / num_controls


def compute_comprehensive_metrics(
    predictions: List[Tuple[float, float]], 
    targets: List[Tuple[float, float]],
    generated_controls: List[Dict[str, Any]] = None,
    target_controls: List[Dict[str, Any]] = None
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        predictions: List of predicted (valence, arousal) tuples
        targets: List of target (valence, arousal) tuples
        generated_controls: List of generated control dictionaries
        target_controls: List of target control dictionaries
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    
    # Basic VA metrics
    valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
    metrics['valence_rmse'] = valence_rmse
    metrics['arousal_rmse'] = arousal_rmse
    metrics['overall_rmse'] = (valence_rmse + arousal_rmse) / 2
    
    # Quadrant F1 score
    metrics['quadrant_f1'] = compute_quadrant_f1(predictions, targets)
    
    # Control adherence metrics
    if generated_controls and target_controls:
        # Mode-valence match
        predicted_modes = [ctrl.get('key_mode', 'MAJOR') for ctrl in generated_controls]
        target_valences = [v for v, a in targets]
        metrics['mode_valence_match'] = compute_mode_valence_match(
            predicted_modes, target_valences
        )
        
        # Tempo-arousal correlation
        predicted_tempos = [ctrl.get('tempo', 120) for ctrl in generated_controls]
        target_arousals = [a for v, a in targets]
        metrics['tempo_arousal_correlation'] = compute_tempo_arousal_correlation(
            predicted_tempos, target_arousals
        )
        
        # On-scale notes
        target_keys = [ctrl.get('key_mode', 'C_MAJOR') for ctrl in target_controls]
        generated_notes = []  # This would need to be extracted from generated music
        metrics['on_scale_notes'] = compute_on_scale_notes(generated_notes, target_keys[0])
    
    return metrics


def compute_emotion_alignment_score(
    lyrics_emotion: Tuple[float, float], 
    music_emotion: Tuple[float, float]
) -> float:
    """
    Compute emotion alignment score between lyrics and music.
    
    Args:
        lyrics_emotion: (valence, arousal) from lyrics
        music_emotion: (valence, arousal) from music
        
    Returns:
        Alignment score (0-1, higher is better)
    """
    # Compute Euclidean distance in VA space
    distance = np.sqrt(
        (lyrics_emotion[0] - music_emotion[0])**2 + 
        (lyrics_emotion[1] - music_emotion[1])**2
    )
    
    # Convert distance to similarity score (0-1)
    # Maximum possible distance in [-1,1] space is sqrt(8) ≈ 2.83
    max_distance = np.sqrt(8)
    alignment_score = 1.0 - (distance / max_distance)
    
    return max(0.0, alignment_score)

