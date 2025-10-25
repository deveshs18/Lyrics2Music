#!/usr/bin/env python3
"""Prepare MoodyLyrics dataset for VA regression training."""

import pandas as pd
import json
import os
from pathlib import Path
import re
from transformers import AutoTokenizer

def clean_lyrics(lyrics):
    """Clean lyrics text."""
    if pd.isna(lyrics) or not isinstance(lyrics, str):
        return ""
    
    # Remove extra whitespace and normalize
    lyrics = re.sub(r'\s+', ' ', lyrics.strip())
    
    # Remove very short lyrics (less than 10 characters)
    if len(lyrics) < 10:
        return ""
    
    return lyrics

def prepare_moody_lyrics():
    """Prepare MoodyLyrics dataset."""
    print("Preparing MoodyLyrics dataset...")
    
    # Paths
    input_file = Path("MoodyLyrics/MoodyLyrics/ml_balanced.xlsx")
    output_dir = Path("runs/lyrics_va")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Excel file
    print(f"Loading {input_file}...")
    try:
        df = pd.read_excel(input_file)
        print(f"Loaded {len(df)} rows")
        print(f"Columns: {list(df.columns)}")
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return
    
    # Check required columns
    required_cols = ['lyrics', 'valence', 'arousal']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Missing columns: {missing_cols}")
        print(f"Available columns: {list(df.columns)}")
        return
    
    # Clean and filter data
    print("Cleaning lyrics...")
    df['lyrics_clean'] = df['lyrics'].apply(clean_lyrics)
    
    # Filter out empty lyrics
    initial_count = len(df)
    df = df[df['lyrics_clean'] != '']
    print(f"Filtered from {initial_count} to {len(df)} rows after cleaning")
    
    # Check VA ranges
    print(f"Valence range: {df['valence'].min():.3f} to {df['valence'].max():.3f}")
    print(f"Arousal range: {df['arousal'].min():.3f} to {df['arousal'].max():.3f}")
    
    # Tokenize to check length
    print("Tokenizing lyrics...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    def tokenize_lyrics(lyrics):
        tokens = tokenizer.encode(lyrics, add_special_tokens=True, max_length=512, truncation=True)
        return len(tokens)
    
    df['token_length'] = df['lyrics_clean'].apply(tokenize_lyrics)
    
    # Filter by token length (keep reasonable length)
    df = df[df['token_length'] >= 5]  # At least 5 tokens
    print(f"After token length filtering: {len(df)} rows")
    
    # Split data
    print("Splitting data...")
    train_split = 0.8
    val_split = 0.1
    test_split = 0.1
    
    # Shuffle and split
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    n_train = int(len(df) * train_split)
    n_val = int(len(df) * val_split)
    
    train_df = df[:n_train]
    val_df = df[n_train:n_train + n_val]
    test_df = df[n_train + n_val:]
    
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # Save splits
    def save_split(df, split_name):
        data = []
        for _, row in df.iterrows():
            data.append({
                'lyrics': row['lyrics_clean'],
                'valence': float(row['valence']),
                'arousal': float(row['arousal']),
                'token_length': int(row['token_length'])
            })
        
        output_file = output_dir / f"{split_name}.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"Saved {len(data)} samples to {output_file}")
    
    save_split(train_df, "train")
    save_split(val_df, "val")
    save_split(test_df, "test")
    
    # Save statistics
    stats = {
        'total_samples': len(df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'valence_range': [float(df['valence'].min()), float(df['valence'].max())],
        'arousal_range': [float(df['arousal'].min()), float(df['arousal'].max())],
        'avg_token_length': float(df['token_length'].mean()),
        'max_token_length': int(df['token_length'].max())
    }
    
    with open(output_dir / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Dataset preparation complete!")
    print(f"Statistics saved to {output_dir / 'stats.json'}")

if __name__ == "__main__":
    prepare_moody_lyrics()

