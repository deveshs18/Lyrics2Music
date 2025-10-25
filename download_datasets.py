#!/usr/bin/env python3
"""Download real datasets for training."""

import os
import requests
import zipfile
from pathlib import Path

def download_file(url, filename):
    """Download a file from URL."""
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    with open(filename, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Downloaded {filename}")

def download_datasets():
    """Download real datasets."""
    print("Downloading Real Datasets for Lyric2Music")
    print("=" * 50)
    
    # Create data directory
    os.makedirs("data/real", exist_ok=True)
    
    # 1. MoodyLyrics Dataset (Lyrics + Emotions)
    print("\n1. MoodyLyrics Dataset (Lyrics + Emotions)")
    print("   - Download from: https://github.com/midas-research/moodylyrics")
    print("   - Contains: Lyrics with Valence/Arousal labels")
    print("   - Size: ~10,000 songs")
    
    # 2. Lakh MIDI Dataset (Music)
    print("\n2. Lakh MIDI Dataset (Music)")
    print("   - Download from: https://colinraffel.com/projects/lmd/")
    print("   - Contains: 176,581 MIDI files")
    print("   - Size: ~1.7GB")
    
    # 3. EMOPIA Dataset (Emotion-labeled MIDI)
    print("\n3. EMOPIA Dataset (Emotion-labeled MIDI)")
    print("   - Download from: https://github.com/annahung31/EMOPIA")
    print("   - Contains: MIDI files with emotion labels")
    print("   - Size: ~1,000 songs")
    
    print("\n" + "=" * 50)
    print("MANUAL DOWNLOAD REQUIRED:")
    print("1. Go to the URLs above")
    print("2. Download the datasets")
    print("3. Extract to data/real/ directory")
    print("4. Run: python prepare_real_data.py")

if __name__ == "__main__":
    download_datasets()

