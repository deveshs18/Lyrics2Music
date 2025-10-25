#!/usr/bin/env python3
"""Simple audio demo that creates MIDI files you can play."""

import sys
import torch
import numpy as np
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

from common.seed import set_global_seed
from nlp.train_bert_va import BertVAModel
from mapper.mapper_model import VAControlMapper

def create_simple_midi(controls, lyrics):
    """Create a simple MIDI file from controls."""
    try:
        import mido
    except ImportError:
        print("Installing mido for MIDI creation...")
        os.system("pip install mido")
        import mido
    
    # Create a new MIDI file
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    
    # Set tempo
    tempo_map = {60: 60, 80: 80, 100: 100, 120: 120, 140: 140, 160: 160, 180: 180, 200: 200}
    tempo = tempo_map.get(controls['tempo_bin'][0], 120)
    
    # Add tempo change
    track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(tempo)))
    
    # Add some simple notes based on controls
    key_mode = controls['key_mode'][0]
    energy = controls['energy_level'][0]
    density = controls['note_density'][0]
    
    # Simple chord progression based on key
    if 'MAJOR' in key_mode:
        # Major chord progression (C major)
        chords = [(60, 64, 67), (62, 65, 69), (64, 67, 71), (65, 69, 72)]  # C, D, E, F
    else:
        # Minor chord progression (A minor)
        chords = [(57, 60, 64), (59, 62, 65), (60, 64, 67), (62, 65, 69)]  # Am, Bm, C, Dm
    
    # Add notes for 8 measures
    for measure in range(8):
        for i, chord in enumerate(chords):
            # Note on
            for note in chord:
                velocity = 60 + energy * 15  # Higher energy = louder
                track.append(mido.Message('note_on', channel=0, note=note, velocity=velocity, time=0))
            
            # Note off after some time
            note_duration = 480 * density // 4  # Adjust duration based on density
            for note in chord:
                track.append(mido.Message('note_off', channel=0, note=note, velocity=0, time=note_duration))
    
    return mid

def generate_music_from_lyrics(lyrics):
    """Generate music from lyrics."""
    print(f"\nGenerating music for: '{lyrics}'")
    print("-" * 50)
    
    # Set seed
    set_global_seed(42)
    
    # Simple emotion detection
    lyrics_lower = lyrics.lower()
    valence = 0.0
    arousal = 0.0
    
    # Detect emotions based on keywords
    positive_words = ['happy', 'joy', 'love', 'beautiful', 'wonderful', 'amazing', 'great', 'excellent', 'fantastic', 'delightful', 'dancing', 'sunshine']
    negative_words = ['sad', 'angry', 'hate', 'terrible', 'awful', 'horrible', 'depressed', 'lonely', 'crying', 'pain', 'frustrated']
    
    high_energy_words = ['excited', 'energetic', 'dancing', 'running', 'jumping', 'party', 'wild', 'intense', 'powerful', 'crazy', 'raging']
    low_energy_words = ['calm', 'peaceful', 'quiet', 'gentle', 'soft', 'slow', 'relaxed', 'serene', 'tranquil', 'watching']
    
    # Calculate valence
    for word in positive_words:
        if word in lyrics_lower:
            valence += 0.2
    for word in negative_words:
        if word in lyrics_lower:
            valence -= 0.2
    
    # Calculate arousal
    for word in high_energy_words:
        if word in lyrics_lower:
            arousal += 0.2
    for word in low_energy_words:
        if word in lyrics_lower:
            arousal -= 0.2
    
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
        
        # Generate controls
        va_input = torch.tensor([[valence, arousal]], dtype=torch.float32)
        with torch.no_grad():
            controls = mapper_model.predict_controls(va_input)
        
        print("Generated Musical Controls:")
        for name, value in controls.items():
            if isinstance(value, torch.Tensor):
                value = value.item() if value.numel() == 1 else value.tolist()
            print(f"  - {name}: {value}")
        
        # Create MIDI
        mid = create_simple_midi(controls, lyrics)
        
        # Save MIDI file
        output_dir = Path("demo_output")
        output_dir.mkdir(exist_ok=True)
        
        # Create filename from lyrics
        safe_lyrics = "".join(c for c in lyrics[:30] if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_lyrics = safe_lyrics.replace(' ', '_')
        midi_path = output_dir / f"{safe_lyrics}.mid"
        
        mid.save(midi_path)
        print(f"MIDI saved to: {midi_path}")
        
        return midi_path
        
    except Exception as e:
        print(f"ERROR: {e}")
        return None

def main():
    """Main demo function."""
    print("Lyric2Music Simple Audio Demo")
    print("=" * 40)
    print("This will create MIDI files that you can play!")
    print()
    
    # Test with different lyrics
    test_lyrics = [
        "I feel so happy today, dancing in the sunshine",
        "I'm so sad and lonely, crying in the rain", 
        "I'm excited and energetic, ready to party!",
        "I feel calm and peaceful, watching the sunset",
        "I'm angry and frustrated, this is terrible!",
        "I feel love and warmth, being with you"
    ]
    
    print("Generating music for test lyrics...")
    generated_files = []
    
    for lyrics in test_lyrics:
        try:
            midi_path = generate_music_from_lyrics(lyrics)
            if midi_path:
                generated_files.append(midi_path)
        except Exception as e:
            print(f"ERROR generating music for '{lyrics}': {e}")
        print()
    
    print("=" * 40)
    print("GENERATION COMPLETE!")
    print(f"Created {len(generated_files)} MIDI files:")
    for file_path in generated_files:
        print(f"  - {file_path}")
    
    print("\nHOW TO LISTEN TO YOUR MUSIC:")
    print("1. Install a MIDI player:")
    print("   - VLC Media Player (free)")
    print("   - Windows Media Player")
    print("   - Online: https://onlinesequencer.net/")
    print()
    print("2. Open the .mid files in demo_output/ folder")
    print("3. Each file represents the emotion of different lyrics!")
    print()
    print("4. For better audio quality, install FluidSynth:")
    print("   - Download from: https://github.com/FluidSynth/fluidsynth/releases")
    print("   - Extract to C:\\tools\\fluidsynth\\")
    print("   - Add to PATH")

if __name__ == "__main__":
    main()

