#!/usr/bin/env python3
"""
Combine three datasets: Lakh MIDI, POP909, and Pop-K.
Creates a massive pop-focused training dataset.
"""

import json
import random
from pathlib import Path
from typing import List, Dict


def load_dataset(file_path: Path) -> List[Dict]:
    """Load dataset from JSON file."""
    if not file_path.exists():
        print(f"Warning: {file_path} not found")
        return []
    
    with open(file_path, 'r') as f:
        return json.load(f)


def combine_three_datasets(
    lakh_dir: Path,
    pop909_dir: Path,
    popk_dir: Path,
    output_dir: Path,
    lakh_ratio: float = 0.1,
    pop909_ratio: float = 0.1,
    popk_ratio: float = 0.8
):
    """
    Combine Lakh MIDI, POP909, and Pop-K datasets.
    
    Args:
        lakh_dir: Directory with Lakh MIDI data
        pop909_dir: Directory with POP909 data
        popk_dir: Directory with Pop-K data
        output_dir: Output directory
        lakh_ratio: Ratio of Lakh MIDI data (0.1 = 10%)
        pop909_ratio: Ratio of POP909 data (0.1 = 10%)
        popk_ratio: Ratio of Pop-K data (0.8 = 80%)
    """
    print("="*70)
    print("COMBINING THREE DATASETS: Lakh + POP909 + Pop-K")
    print("="*70)
    
    # Load datasets
    print("\nLoading datasets...")
    lakh_train = load_dataset(lakh_dir / "train_data.json")
    lakh_val = load_dataset(lakh_dir / "val_data.json")
    lakh_test = load_dataset(lakh_dir / "test_data.json")
    
    pop909_train = load_dataset(pop909_dir / "train_data.json")
    pop909_val = load_dataset(pop909_dir / "val_data.json")
    pop909_test = load_dataset(pop909_dir / "test_data.json")
    
    popk_train = load_dataset(popk_dir / "train_data.json")
    popk_val = load_dataset(popk_dir / "val_data.json")
    popk_test = load_dataset(popk_dir / "test_data.json")
    
    print(f"  Lakh MIDI: {len(lakh_train)} train, {len(lakh_val)} val, {len(lakh_test)} test")
    print(f"  POP909:    {len(pop909_train)} train, {len(pop909_val)} val, {len(pop909_test)} test")
    print(f"  Pop-K:     {len(popk_train)} train, {len(popk_val)} val, {len(popk_test)} test")
    
    # Calculate how many samples to take from each
    def combine_split(lakh_data, pop909_data, popk_data, split_name):
        """Combine a single split (train/val/test)."""
        # Calculate target sizes based on the largest dataset (Pop-K)
        total_target = max(len(lakh_data), len(pop909_data), len(popk_data))
        
        # If Pop-K is the largest, use it as base
        if len(popk_data) >= len(lakh_data) and len(popk_data) >= len(pop909_data):
            total_target = len(popk_data)
        
        lakh_target = int(total_target * lakh_ratio)
        pop909_target = int(total_target * pop909_ratio)
        popk_target = int(total_target * popk_ratio)
        
        # Sample from each dataset
        lakh_sample = random.sample(lakh_data, min(lakh_target, len(lakh_data)))
        pop909_sample = random.sample(pop909_data, min(pop909_target, len(pop909_data)))
        popk_sample = random.sample(popk_data, min(popk_target, len(popk_data)))
        
        # Combine and shuffle
        combined = lakh_sample + pop909_sample + popk_sample
        random.shuffle(combined)
        
        print(f"\n{split_name}:")
        print(f"  Lakh MIDI: {len(lakh_sample)} ({len(lakh_sample)/len(combined)*100:.1f}%)")
        print(f"  POP909:    {len(pop909_sample)} ({len(pop909_sample)/len(combined)*100:.1f}%)")
        print(f"  Pop-K:     {len(popk_sample)} ({len(popk_sample)/len(combined)*100:.1f}%)")
        print(f"  Total:     {len(combined)}")
        
        return combined
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Combine splits
    print("\nCombining datasets...")
    combined_train = combine_split(lakh_train, pop909_train, popk_train, "Train")
    combined_val = combine_split(lakh_val, pop909_val, popk_val, "Validation")
    combined_test = combine_split(lakh_test, pop909_test, popk_test, "Test")
    
    # Save combined datasets
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving to {output_dir}...")
    with open(output_dir / "train_data.json", 'w') as f:
        json.dump(combined_train, f)
    
    with open(output_dir / "val_data.json", 'w') as f:
        json.dump(combined_val, f)
    
    with open(output_dir / "test_data.json", 'w') as f:
        json.dump(combined_test, f)
    
    # Save metadata
    metadata = {
        'lakh_ratio': lakh_ratio,
        'pop909_ratio': pop909_ratio,
        'popk_ratio': popk_ratio,
        'train_size': len(combined_train),
        'val_size': len(combined_val),
        'test_size': len(combined_test),
        'total_size': len(combined_train) + len(combined_val) + len(combined_test)
    }
    
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "="*70)
    print("DATASET COMBINATION COMPLETE")
    print("="*70)
    print(f"Total samples: {metadata['total_size']}")
    print(f"  Classical (Lakh): ~{lakh_ratio*100:.0f}%")
    print(f"  Modern Pop (POP909): ~{pop909_ratio*100:.0f}%")
    print(f"  Modern Pop (Pop-K): ~{popk_ratio*100:.0f}%")
    print(f"\nOutput: {output_dir}")
    print("\nNext step: Train the model")
    print("  python train_structured_model.py")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--lakh_dir", type=str, default="runs/lakh_training", 
                       help="Lakh MIDI data directory")
    parser.add_argument("--pop909_dir", type=str, default="runs/pop909",
                       help="POP909 data directory")
    parser.add_argument("--popk_dir", type=str, default="runs/popk",
                       help="Pop-K data directory")
    parser.add_argument("--output_dir", type=str, default="runs/combined_all_pop",
                       help="Output directory")
    parser.add_argument("--lakh_ratio", type=float, default=0.1,
                       help="Ratio of Lakh MIDI data (0.1 = 10%)")
    parser.add_argument("--pop909_ratio", type=float, default=0.1,
                       help="Ratio of POP909 data (0.1 = 10%)")
    parser.add_argument("--popk_ratio", type=float, default=0.8,
                       help="Ratio of Pop-K data (0.8 = 80%)")
    
    args = parser.parse_args()
    
    combine_three_datasets(
        Path(args.lakh_dir),
        Path(args.pop909_dir),
        Path(args.popk_dir),
        Path(args.output_dir),
        lakh_ratio=args.lakh_ratio,
        pop909_ratio=args.pop909_ratio,
        popk_ratio=args.popk_ratio
    )
