#!/usr/bin/env python3
"""Process lyrics from a text file and generate music."""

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

def detect_emotion(lyrics):
    """Detect emotion from lyrics."""
    lyrics_lower = lyrics.lower()
    valence = 0.0
    arousal = 0.0
    
    # Detect emotions based on keywords
    positive_words = ['happy', 'joy', 'love', 'beautiful', 'wonderful', 'amazing', 'great', 'excellent', 'fantastic', 'delightful', 'dancing', 'sunshine', 'smile', 'laugh', 'cheerful', 'bright', 'warm', 'sweet', 'perfect', 'awesome', 'brilliant', 'magical']
    negative_words = ['sad', 'angry', 'hate', 'terrible', 'awful', 'horrible', 'depressed', 'lonely', 'crying', 'pain', 'frustrated', 'upset', 'mad', 'furious', 'devastated', 'broken', 'hurt', 'sorrow', 'disappointed', 'miserable', 'gloomy', 'dark']
    
    high_energy_words = ['excited', 'energetic', 'dancing', 'running', 'jumping', 'party', 'wild', 'intense', 'powerful', 'crazy', 'raging', 'thrilling', 'adrenaline', 'pumping', 'fast', 'quick', 'rush', 'explosive', 'dynamic', 'vibrant', 'lively']
    low_energy_words = ['calm', 'peaceful', 'quiet', 'gentle', 'soft', 'slow', 'relaxed', 'serene', 'tranquil', 'watching', 'still', 'silent', 'mellow', 'chill', 'easy', 'smooth', 'peaceful', 'meditative', 'soothing', 'gentle']
    
    # Calculate valence
    for word in positive_words:
        if word in lyrics_lower:
            valence += 0.15
    for word in negative_words:
        if word in lyrics_lower:
            valence -= 0.15
    
    # Calculate arousal
    for word in high_energy_words:
        if word in lyrics_lower:
            arousal += 0.15
    for word in low_energy_words:
        if word in lyrics_lower:
            arousal -= 0.15
    
    # Clamp values
    valence = max(-1.0, min(1.0, valence))
    arousal = max(-1.0, min(1.0, arousal))
    
    return valence, arousal

def generate_music_from_lyrics(lyrics):
    """Generate music from lyrics."""
    print(f"\nAnalyzing: '{lyrics}'")
    print("-" * 50)
    
    # Set seed
    set_global_seed(42)
    
    # Detect emotions
    valence, arousal = detect_emotion(lyrics)
    
    # Interpret emotions
    emotion_desc = ""
    if valence > 0.3:
        emotion_desc += "Happy/Positive"
    elif valence < -0.3:
        emotion_desc += "Sad/Negative"
    else:
        emotion_desc += "Neutral"
    
    if arousal > 0.3:
        emotion_desc += " & High Energy"
    elif arousal < -0.3:
        emotion_desc += " & Low Energy"
    else:
        emotion_desc += " & Moderate Energy"
    
    print(f"Detected Emotion: {emotion_desc}")
    print(f"Valence: {valence:.2f}, Arousal: {arousal:.2f}")
    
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
        
        print("\nGenerated Musical Controls:")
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
        print(f"\nMIDI saved to: {midi_path}")
        
        return midi_path
        
    except Exception as e:
        print(f"ERROR: {e}")
        return None

def main():
    """Process lyrics from text file."""
    print("Lyric2Music Text File Processor")
    print("=" * 40)
    
    # Check if lyrics file exists
    lyrics_file = Path("lyrics_input.txt")
    if not lyrics_file.exists():
        print("ERROR: lyrics_input.txt not found!")
        print("Please create lyrics_input.txt with your lyrics.")
        return
    
    # Read lyrics from file
    try:
        with open(lyrics_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract lyrics (skip comments and empty lines)
        lines = content.split('\n')
        lyrics_lines = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                lyrics_lines.append(line)
        
        if not lyrics_lines:
            print("ERROR: No lyrics found in lyrics_input.txt!")
            print("Please add your lyrics to the file (lines not starting with #)")
            return
        
        lyrics = ' '.join(lyrics_lines)
        print(f"Found lyrics: {lyrics}")
        
    except Exception as e:
        print(f"ERROR reading lyrics file: {e}")
        return
    
    # Generate music
    midi_path = generate_music_from_lyrics(lyrics)
    
    if midi_path:
        print(f"\nSUCCESS! Your music is ready!")
        print(f"File: {midi_path}")
        print("\nTo listen:")
        print("1. Open the file with VLC Media Player or Windows Media Player")
        print("2. Or upload to https://onlinesequencer.net/")
        print("\nTo generate music for different lyrics:")
        print("1. Edit lyrics_input.txt")
        print("2. Run: python process_lyrics.py")
    else:
        print("Sorry, there was an error generating music.")

if __name__ == "__main__":
    main()

