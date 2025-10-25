#!/usr/bin/env python3
"""Prepare real datasets for training."""

import json
import os
from pathlib import Path
import pandas as pd

def prepare_moody_lyrics():
    """Prepare MoodyLyrics dataset."""
    print("Preparing MoodyLyrics dataset...")
    
    # This would process the real MoodyLyrics data
    # For now, we'll create a template
    template = {
        "instructions": [
            "1. Download MoodyLyrics from: https://github.com/midas-research/moodylyrics",
            "2. Extract the CSV file",
            "3. Convert to our format:",
            "   - text: lyrics",
            "   - va: [valence, arousal] (normalized to -1 to 1)"
        ]
    }
    
    with open("data/real/moody_lyrics_instructions.json", "w") as f:
        json.dump(template, f, indent=2)
    
    print("SUCCESS: MoodyLyrics preparation instructions created")

def prepare_lakh_midi():
    """Prepare Lakh MIDI dataset."""
    print("Preparing Lakh MIDI dataset...")
    
    template = {
        "instructions": [
            "1. Download Lakh MIDI from: https://colinraffel.com/projects/lmd/",
            "2. Extract MIDI files to data/real/lakh_midi/",
            "3. Convert to our format:",
            "   - Process MIDI files to REMI tokens",
            "   - Create control parameters for each song"
        ]
    }
    
    with open("data/real/lakh_midi_instructions.json", "w") as f:
        json.dump(template, f, indent=2)
    
    print("SUCCESS: Lakh MIDI preparation instructions created")

def prepare_emopia():
    """Prepare EMOPIA dataset."""
    print("Preparing EMOPIA dataset...")
    
    template = {
        "instructions": [
            "1. Download EMOPIA from: https://github.com/annahung31/EMOPIA",
            "2. Extract MIDI files to data/real/emopia/",
            "3. Convert to our format:",
            "   - Process MIDI files to REMI tokens",
            "   - Map emotion labels to VA values"
        ]
    }
    
    with open("data/real/emopia_instructions.json", "w") as f:
        json.dump(template, f, indent=2)
    
    print("SUCCESS: EMOPIA preparation instructions created")

def main():
    """Main preparation function."""
    print("Preparing Real Datasets for Lyric2Music")
    print("=" * 50)
    
    # Create directories
    os.makedirs("data/real", exist_ok=True)
    
    # Prepare each dataset
    prepare_moody_lyrics()
    prepare_lakh_midi()
    prepare_emopia()
    
    print("\n" + "=" * 50)
    print("NEXT STEPS:")
    print("1. Download the real datasets using the instructions above")
    print("2. Run: python train_with_real_data.py")
    print("3. Test: python test_real_pipeline.py")

if __name__ == "__main__":
    main()
