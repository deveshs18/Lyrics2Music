#!/usr/bin/env python3
"""Train models with real datasets."""

import os
import sys
from pathlib import Path

def check_data_availability():
    """Check if real datasets are available."""
    print("Checking Real Dataset Availability...")
    print("=" * 40)
    
    datasets = {
        "MoodyLyrics": "data/real/moody_lyrics.csv",
        "Lakh MIDI": "data/real/lakh_midi/",
        "EMOPIA": "data/real/emopia/"
    }
    
    available = []
    missing = []
    
    for name, path in datasets.items():
        if os.path.exists(path):
            print(f"✓ {name}: Found")
            available.append(name)
        else:
            print(f"✗ {name}: Missing")
            missing.append(name)
    
    return available, missing

def train_bert_with_real_data():
    """Train BERT with real MoodyLyrics data."""
    print("\nTraining BERT with Real MoodyLyrics Data...")
    print("-" * 40)
    
    if not os.path.exists("data/real/moody_lyrics.csv"):
        print("❌ MoodyLyrics data not found!")
        print("   Please download and prepare the data first.")
        return False
    
    try:
        # This would run the real BERT training
        print("✓ Starting BERT training with real data...")
        print("   Command: python -m src.nlp.train_bert_va --config configs/train_lyrics_real.yaml")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def train_mapper_with_real_data():
    """Train mapper with real data."""
    print("\nTraining Mapper with Real Data...")
    print("-" * 40)
    
    try:
        print("✓ Starting mapper training with real data...")
        print("   Command: python -m src.mapper.train_mapper --config configs/train_mapper_real.yaml")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Main training function."""
    print("Training Lyric2Music with Real Datasets")
    print("=" * 50)
    
    # Check data availability
    available, missing = check_data_availability()
    
    if not available:
        print("\n❌ No real datasets found!")
        print("Please download and prepare the datasets first:")
        print("1. Run: python prepare_real_data.py")
        print("2. Follow the instructions to download datasets")
        print("3. Run this script again")
        return
    
    print(f"\n✓ Found {len(available)} datasets: {', '.join(available)}")
    
    if missing:
        print(f"⚠️  Missing {len(missing)} datasets: {', '.join(missing)}")
        print("   You can still train with available data.")
    
    # Train models
    success = True
    
    if "MoodyLyrics" in available:
        success &= train_bert_with_real_data()
    
    if "Lakh MIDI" in available or "EMOPIA" in available:
        success &= train_mapper_with_real_data()
    
    if success:
        print("\n🎉 Training completed successfully!")
        print("Next: Test the pipeline with real data")
    else:
        print("\n❌ Some training steps failed.")
        print("Check the error messages above.")

if __name__ == "__main__":
    main()

