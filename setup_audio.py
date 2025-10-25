#!/usr/bin/env python3
"""Setup audio playback for Lyric2Music."""

import os
import sys
import subprocess
import requests
from pathlib import Path

def download_fluidsynth():
    """Download FluidSynth for Windows."""
    print("Setting up FluidSynth for Windows...")
    print("=" * 40)
    
    # FluidSynth download URL (you'll need to download manually)
    print("MANUAL DOWNLOAD REQUIRED:")
    print("1. Go to: https://github.com/FluidSynth/fluidsynth/releases")
    print("2. Download: fluidsynth-2.2.4-win64.zip")
    print("3. Extract to: C:\\tools\\fluidsynth\\")
    print("4. Add C:\\tools\\fluidsynth\\bin to your PATH")
    print("5. Run this script again")
    
    # Check if FluidSynth is already installed
    try:
        result = subprocess.run(['fluidsynth', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("SUCCESS: FluidSynth is already installed!")
            print(f"Version: {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        print("FluidSynth not found in PATH")
    
    return False

def download_soundfont():
    """Download a SoundFont for audio synthesis."""
    print("\nDownloading SoundFont...")
    print("-" * 30)
    
    soundfont_dir = Path("data/soundfonts")
    soundfont_dir.mkdir(exist_ok=True)
    
    # Download a free SoundFont
    soundfont_url = "https://musical-artifacts.com/artifacts/1000/GeneralUser_GS_1.471.sf2"
    soundfont_path = soundfont_dir / "GeneralUser_GS_1.471.sf2"
    
    if soundfont_path.exists():
        print("SUCCESS: SoundFont already downloaded!")
        return True
    
    print("Downloading GeneralUser SoundFont...")
    try:
        response = requests.get(soundfont_url, stream=True)
        response.raise_for_status()
        
        with open(soundfont_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"SUCCESS: SoundFont downloaded to {soundfont_path}")
        return True
    except Exception as e:
        print(f"ERROR: Failed to download SoundFont: {e}")
        return False

def create_audio_demo():
    """Create a simple audio demo."""
    print("\nCreating Audio Demo...")
    print("-" * 30)
    
    demo_code = '''#!/usr/bin/env python3
"""Simple audio demo for Lyric2Music."""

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

def create_simple_midi(controls):
    """Create a simple MIDI file from controls."""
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
    
    # Simple chord progression
    if 'MAJOR' in key_mode:
        # Major chord progression
        chords = [(60, 64, 67), (62, 65, 69), (64, 67, 71), (65, 69, 72)]  # C, D, E, F
    else:
        # Minor chord progression
        chords = [(60, 63, 67), (62, 65, 69), (63, 67, 70), (65, 69, 72)]  # Cm, Dm, Em, Fm
    
    # Add notes
    for i, chord in enumerate(chords):
        # Note on
        for note in chord:
            track.append(mido.Message('note_on', channel=0, note=note, velocity=60 + energy * 10, time=0))
        
        # Note off after some time
        for note in chord:
            track.append(mido.Message('note_off', channel=0, note=note, velocity=0, time=480 * density))
    
    return mid

def generate_music_from_lyrics(lyrics):
    """Generate music from lyrics."""
    print(f"Generating music for: '{lyrics}'")
    
    # Set seed
    set_global_seed(42)
    
    # Simple emotion detection
    lyrics_lower = lyrics.lower()
    valence = 0.0
    arousal = 0.0
    
    # Detect emotions
    if any(word in lyrics_lower for word in ['happy', 'joy', 'love', 'beautiful']):
        valence = 0.7
    elif any(word in lyrics_lower for word in ['sad', 'lonely', 'crying']):
        valence = -0.5
    
    if any(word in lyrics_lower for word in ['excited', 'energetic', 'dancing', 'party']):
        arousal = 0.6
    elif any(word in lyrics_lower for word in ['calm', 'peaceful', 'quiet']):
        arousal = -0.3
    
    print(f"Detected: Valence={valence:.1f}, Arousal={arousal:.1f}")
    
    # Load mapper model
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
    
    print("Generated controls:")
    for name, value in controls.items():
        if isinstance(value, torch.Tensor):
            value = value.item() if value.numel() == 1 else value.tolist()
        print(f"  {name}: {value}")
    
    # Create MIDI
    mid = create_simple_midi(controls)
    
    # Save MIDI file
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)
    
    midi_path = output_dir / "generated_music.mid"
    mid.save(midi_path)
    print(f"MIDI saved to: {midi_path}")
    
    return midi_path

def main():
    """Main demo function."""
    print("Lyric2Music Audio Demo")
    print("=" * 30)
    
    # Test with different lyrics
    test_lyrics = [
        "I feel so happy today, dancing in the sunshine",
        "I'm so sad and lonely, crying in the rain",
        "I'm excited and energetic, ready to party!",
        "I feel calm and peaceful, watching the sunset"
    ]
    
    for lyrics in test_lyrics:
        try:
            midi_path = generate_music_from_lyrics(lyrics)
            print(f"SUCCESS: Generated {midi_path}")
        except Exception as e:
            print(f"ERROR: {e}")
        print()
    
    print("To play the MIDI files:")
    print("1. Install a MIDI player (like VLC or Windows Media Player)")
    print("2. Open the .mid files in demo_output/")
    print("3. Or use an online MIDI player")

if __name__ == "__main__":
    main()
'''
    
    with open("audio_demo.py", "w") as f:
        f.write(demo_code)
    
    print("SUCCESS: Audio demo created!")

def main():
    """Main setup function."""
    print("Setting up Audio Playback for Lyric2Music")
    print("=" * 50)
    
    # Check FluidSynth
    fluidsynth_ok = download_fluidsynth()
    
    # Download SoundFont
    soundfont_ok = download_soundfont()
    
    # Create demo
    create_audio_demo()
    
    print("\n" + "=" * 50)
    print("SETUP COMPLETE!")
    print("\nNEXT STEPS:")
    print("1. Download FluidSynth manually (see instructions above)")
    print("2. Run: python audio_demo.py")
    print("3. Open the generated MIDI files to listen!")

if __name__ == "__main__":
    main()

