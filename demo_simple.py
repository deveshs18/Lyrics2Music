#!/usr/bin/env python3
"""
Simple demo script that works without MIDI dependencies.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_basic_imports():
    """Test basic imports without MIDI dependencies."""
    print("Testing basic imports...")
    
    try:
        from common.seed import set_global_seed
        print("OK: Common utilities work")
    except Exception as e:
        print(f"ERROR: Common utilities error: {e}")
        return False
    
    try:
        from common.utils import setup_logging
        print("OK: Utils work")
    except Exception as e:
        print(f"ERROR: Utils error: {e}")
        return False
    
    try:
        from common.metrics import compute_va_rmse
        print("OK: Metrics work")
    except Exception as e:
        print(f"ERROR: Metrics error: {e}")
        return False
    
    return True

def test_mapper():
    """Test VA-to-controls mapper."""
    print("\nTesting VA-to-controls mapper...")
    
    try:
        from mapper.mapper_model import map_va_to_controls
        va_sequence = [(0.5, 0.3), (-0.2, 0.8)]
        controls = map_va_to_controls(va_sequence)
        print(f"OK: Mapper works: {len(controls)} controls generated")
        return True
    except Exception as e:
        print(f"ERROR: Mapper error: {e}")
        return False

def test_emotion_detection():
    """Test emotion detection (without BERT)."""
    print("\nTesting emotion detection...")
    
    try:
        from nlp.bert_va_datamodule import extract_lyrics_sections, preprocess_lyrics
        
        lyrics = "I feel so happy today, dancing in the sunshine"
        sections = extract_lyrics_sections(lyrics)
        processed = preprocess_lyrics(sections[0])
        
        print(f"OK: Emotion detection works: {len(sections)} sections, processed: '{processed[:50]}...'")
        return True
    except Exception as e:
        print(f"ERROR: Emotion detection error: {e}")
        return False

def test_music_generation():
    """Test music generation (without MIDI)."""
    print("\nTesting music generation...")
    
    try:
        from gen.model import MusicTransformer
        
        model = MusicTransformer(vocab_size=100, d_model=128, n_heads=4, n_layers=2)
        print(f"OK: Music generation model created with {sum(p.numel() for p in model.parameters())} parameters")
        return True
    except Exception as e:
        print(f"ERROR: Music generation error: {e}")
        return False

def test_evaluation():
    """Test evaluation metrics."""
    print("\nTesting evaluation metrics...")
    
    try:
        from common.metrics import compute_va_rmse, compute_quadrant_f1
        
        predictions = [(0.5, 0.3), (0.8, 0.6)]
        targets = [(0.6, 0.4), (0.7, 0.5)]
        
        valence_rmse, arousal_rmse = compute_va_rmse(predictions, targets)
        f1_score = compute_quadrant_f1(predictions, targets)
        
        print(f"OK: Evaluation metrics work: VA-RMSE=({valence_rmse:.3f}, {arousal_rmse:.3f}), F1={f1_score:.3f}")
        return True
    except Exception as e:
        print(f"ERROR: Evaluation error: {e}")
        return False

def run_simple_demo():
    """Run a simple demo without MIDI dependencies."""
    print("Lyric2Music Simple Demo")
    print("=" * 50)
    
    # Test all components
    tests = [
        test_basic_imports,
        test_mapper,
        test_emotion_detection,
        test_music_generation,
        test_evaluation
    ]
    
    passed = 0
    for test in tests:
        if test():
            passed += 1
    
    print(f"\nResults: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("SUCCESS: All tests passed! The system is working correctly.")
        print("\nNext steps:")
        print("1. Install FluidSynth for full MIDI support")
        print("2. Download a SoundFont file")
        print("3. Run the full demo: python -m demo.app --lyrics 'Your lyrics here'")
    else:
        print("WARNING: Some tests failed. Check the errors above.")
    
    return passed == len(tests)

if __name__ == "__main__":
    run_simple_demo()
