#!/usr/bin/env python3
"""
Working demo that shows the complete pipeline without MIDI dependencies.
"""

import sys
import os
import json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def run_complete_demo():
    """Run the complete lyric2music pipeline."""
    print("Lyric2Music Complete Pipeline Demo")
    print("=" * 50)
    
    # Input lyrics
    lyrics = "I feel so happy today, dancing in the sunshine"
    print(f"Input lyrics: '{lyrics}'")
    print()
    
    # Step 1: Process lyrics and extract emotions
    print("Step 1: Processing lyrics and detecting emotions...")
    try:
        from nlp.bert_va_datamodule import extract_lyrics_sections, preprocess_lyrics
        
        sections = extract_lyrics_sections(lyrics)
        processed_sections = []
        
        for i, section in enumerate(sections):
            processed_text = preprocess_lyrics(section)
            # Simulate emotion detection (in real system, this would use BERT)
            valence = 0.8 if "happy" in processed_text.lower() else 0.0
            arousal = 0.6 if "dancing" in processed_text.lower() else 0.0
            
            processed_sections.append({
                'text': processed_text,
                'section_id': i,
                'valence': valence,
                'arousal': arousal,
                'emotion': 'happy' if valence > 0.5 else 'neutral'
            })
        
        print(f"  - Extracted {len(processed_sections)} sections")
        print(f"  - Detected emotions: {[s['emotion'] for s in processed_sections]}")
        print(f"  - Valence-Arousal: {[(s['valence'], s['arousal']) for s in processed_sections]}")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    
    # Step 2: Generate musical controls
    print("Step 2: Generating musical controls...")
    try:
        from mapper.mapper_model import map_va_to_controls
        
        va_sequence = [(s['valence'], s['arousal']) for s in processed_sections]
        controls = map_va_to_controls(va_sequence)
        
        print(f"  - Generated {len(controls)} control sets")
        for i, ctrl in enumerate(controls):
            print(f"  - Control {i+1}: {ctrl}")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    
    # Step 3: Generate music tokens
    print("Step 3: Generating music tokens...")
    try:
        from gen.model import generate_tokens_from_controls
        
        tokens = generate_tokens_from_controls(controls, bars=8)
        
        print(f"  - Generated {len(tokens)} music tokens")
        print(f"  - Sample tokens: {tokens[:20]}...")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    
    # Step 4: Simulate audio rendering
    print("Step 4: Simulating audio rendering...")
    try:
        # In a real system, this would render MIDI to audio
        print(f"  - Would render {len(tokens)} tokens to MIDI")
        print(f"  - Would convert MIDI to WAV/MP3 audio")
        print(f"  - Audio duration: ~{len(tokens) * 0.1:.1f} seconds")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    
    # Step 5: Evaluate emotion alignment
    print("Step 5: Evaluating emotion alignment...")
    try:
        from common.metrics import compute_va_rmse, compute_quadrant_f1, compute_emotion_alignment_score
        
        lyrics_va = [(s['valence'], s['arousal']) for s in processed_sections]
        # Simulate music emotion evaluation (in real system, this would use CNN)
        music_va = [(0.7, 0.5)]  # Simulated music emotions (same length as lyrics_va)
        
        # Compute metrics
        valence_rmse, arousal_rmse = compute_va_rmse(lyrics_va, music_va)
        f1_score = compute_quadrant_f1(lyrics_va, music_va)
        alignment_scores = [compute_emotion_alignment_score(l_va, m_va) for l_va, m_va in zip(lyrics_va, music_va)]
        
        print(f"  - Lyrics emotions: {lyrics_va}")
        print(f"  - Music emotions: {music_va}")
        print(f"  - Valence RMSE: {valence_rmse:.3f}")
        print(f"  - Arousal RMSE: {arousal_rmse:.3f}")
        print(f"  - Quadrant F1: {f1_score:.3f}")
        print(f"  - Alignment scores: {[f'{s:.3f}' for s in alignment_scores]}")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    
    # Step 6: Generate output summary
    print("Step 6: Generating output summary...")
    try:
        output_dir = "demo_output"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results
        results = {
            'input_lyrics': lyrics,
            'processed_sections': processed_sections,
            'controls': controls,
            'tokens': tokens,
            'metrics': {
                'valence_rmse': float(valence_rmse),
                'arousal_rmse': float(arousal_rmse),
                'quadrant_f1': float(f1_score),
                'alignment_scores': [float(s) for s in alignment_scores]
            }
        }
        
        with open(f"{output_dir}/results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"  - Results saved to {output_dir}/results.json")
        print(f"  - Generated {len(tokens)} music tokens")
        print(f"  - Emotion alignment: {np.mean(alignment_scores):.3f}")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    
    print()
    print("SUCCESS: Complete pipeline executed successfully!")
    print("=" * 50)
    print("Summary:")
    print(f"- Input: '{lyrics}'")
    print(f"- Sections: {len(processed_sections)}")
    print(f"- Controls: {len(controls)}")
    print(f"- Tokens: {len(tokens)}")
    print(f"- Emotion alignment: {np.mean(alignment_scores):.3f}")
    print()
    print("Next steps:")
    print("1. Install FluidSynth for real MIDI rendering")
    print("2. Download SoundFont for audio generation")
    print("3. Train models with real data for better results")
    
    return True

if __name__ == "__main__":
    run_complete_demo()
