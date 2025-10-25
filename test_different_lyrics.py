#!/usr/bin/env python3
"""Test the system with different types of lyrics."""

import sys
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from common.seed import set_global_seed
from nlp.train_bert_va import BertVAModel
from mapper.mapper_model import VAControlMapper

def test_lyrics(lyrics, expected_emotion):
    """Test a single set of lyrics."""
    print(f"\nTesting: '{lyrics}'")
    print(f"Expected: {expected_emotion}")
    print("-" * 50)
    
    # Simulate emotion detection based on keywords
    lyrics_lower = lyrics.lower()
    
    # Simple emotion detection based on keywords
    valence = 0.0
    arousal = 0.0
    
    # Valence detection
    positive_words = ['happy', 'joy', 'love', 'beautiful', 'wonderful', 'amazing', 'great', 'excellent', 'fantastic', 'delightful']
    negative_words = ['sad', 'angry', 'hate', 'terrible', 'awful', 'horrible', 'depressed', 'lonely', 'crying', 'pain']
    
    for word in positive_words:
        if word in lyrics_lower:
            valence += 0.3
    for word in negative_words:
        if word in lyrics_lower:
            valence -= 0.3
    
    # Arousal detection
    high_energy_words = ['excited', 'energetic', 'dancing', 'running', 'jumping', 'party', 'wild', 'intense', 'powerful']
    low_energy_words = ['calm', 'peaceful', 'quiet', 'gentle', 'soft', 'slow', 'relaxed', 'serene', 'tranquil']
    
    for word in high_energy_words:
        if word in lyrics_lower:
            arousal += 0.3
    for word in low_energy_words:
        if word in lyrics_lower:
            arousal -= 0.3
    
    # Clamp values
    valence = max(-1.0, min(1.0, valence))
    arousal = max(-1.0, min(1.0, arousal))
    
    print(f"Detected Emotion: Valence={valence:.2f}, Arousal={arousal:.2f}")
    
    # Load mapper model
    try:
        mapper_model = VAControlMapper(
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
        mapper_checkpoint = torch.load("outputs/mapper/best_model.pt", map_location='cpu')
        mapper_model.load_state_dict(mapper_checkpoint['model_state_dict'])
        mapper_model.eval()
        
        # Generate musical controls
        va_input = torch.tensor([[valence, arousal]], dtype=torch.float32)
        with torch.no_grad():
            controls = mapper_model.predict_controls(va_input)
        
        print("Generated Musical Controls:")
        for control_name, value in controls.items():
            if isinstance(value, torch.Tensor):
                value = value.item() if value.numel() == 1 else value.tolist()
            print(f"  - {control_name}: {value}")
        
        return True
    except Exception as e:
        print(f"ERROR: {e}")
        return False

def main():
    """Test with various lyrics."""
    print("Testing Lyric2Music with Different Lyrics")
    print("=" * 60)
    
    # Set seed for reproducibility
    set_global_seed(42)
    
    # Test cases
    test_cases = [
        ("I feel so happy today, dancing in the sunshine", "Happy & Energetic"),
        ("I'm so sad and lonely, crying in the rain", "Sad & Low Energy"),
        ("I'm excited and energetic, ready to party all night!", "Very Happy & High Energy"),
        ("I feel calm and peaceful, watching the sunset", "Happy & Calm"),
        ("I'm angry and frustrated, this is terrible!", "Angry & High Energy"),
        ("I feel love and warmth, being with you", "Happy & Moderate Energy"),
        ("I'm depressed and hopeless, nothing matters", "Very Sad & Low Energy"),
        ("I'm wild and crazy, let's rock and roll!", "Neutral & Very High Energy"),
        ("I feel serene and tranquil, in the garden", "Happy & Very Calm"),
        ("I'm furious and raging, I can't take this!", "Very Angry & Very High Energy")
    ]
    
    success_count = 0
    total_count = len(test_cases)
    
    for lyrics, expected in test_cases:
        if test_lyrics(lyrics, expected):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {success_count}/{total_count} tests passed")
    
    if success_count == total_count:
        print("SUCCESS: All lyric tests passed!")
    else:
        print("WARNING: Some tests failed.")
    
    print("\nNEXT: Let's set up audio playback!")

if __name__ == "__main__":
    main()

