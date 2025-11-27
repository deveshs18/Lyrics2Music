#!/usr/bin/env python3
"""Prepare EMOPIA dataset for VA-to-controls mapper training."""

import pandas as pd
import json
import os
from pathlib import Path
import numpy as np
import music21
from collections import Counter

def get_key_mode(midi_file):
    """Extract key and mode from MIDI file."""
    try:
        score = music21.converter.parse(midi_file)
        key = score.analyze('key')
        return f"{key.tonic.name}_{key.mode}"
    except:
        return "C_MAJOR"  # Default

def get_tempo(midi_file):
    """Extract tempo from MIDI file."""
    try:
        score = music21.converter.parse(midi_file)
        tempo_marks = score.flat.getElementsByClass(music21.tempo.TempoIndication)
        if tempo_marks:
            return float(tempo_marks[0].number)
        else:
            # Estimate tempo from note durations
            notes = score.flat.notes
            if notes:
                durations = [note.duration.quarterLength for note in notes if hasattr(note, 'duration')]
                if durations:
                    avg_duration = np.mean(durations)
                    # Rough tempo estimation
                    return max(60, min(200, 120 / avg_duration))
        return 120.0  # Default
    except:
        return 120.0  # Default

def get_note_density(midi_file):
    """Calculate note density (notes per second)."""
    try:
        score = music21.converter.parse(midi_file)
        notes = score.flat.notes
        if not notes:
            return 0.0
        
        # Get total duration
        total_duration = float(score.duration.quarterLength)
        if total_duration == 0:
            return 0.0
        
        # Count notes
        note_count = len(notes)
        
        # Convert to seconds (assuming 120 BPM as reference)
        duration_seconds = total_duration * 0.5  # 120 BPM = 0.5 seconds per quarter note
        
        return note_count / duration_seconds if duration_seconds > 0 else 0.0
    except:
        return 0.0

def get_velocity_stats(midi_file):
    """Calculate velocity statistics."""
    try:
        score = music21.converter.parse(midi_file)
        notes = score.flat.notes
        if not notes:
            return 60.0  # Default velocity
        
        velocities = []
        for note in notes:
            if hasattr(note, 'volume') and hasattr(note.volume, 'velocity'):
                velocities.append(note.volume.velocity)
        
        if velocities:
            return np.mean(velocities)
        else:
            return 60.0  # Default
    except:
        return 60.0  # Default

def map_to_bins(value, bins):
    """Map a value to the appropriate bin."""
    for i, (min_val, max_val) in enumerate(bins):
        if min_val <= value < max_val:
            return i
    return len(bins) - 1  # Last bin

def prepare_emopia_mapper():
    """Prepare EMOPIA dataset for mapper training."""
    print("Preparing EMOPIA dataset for mapper training...")
    
    # Paths
    emopia_dir = Path("EMOPIA_1.0/EMOPIA_1.0")
    label_file = emopia_dir / "label.csv"
    midi_dir = emopia_dir / "midis"
    output_dir = Path("runs/mapper")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load labels
    print(f"Loading labels from {label_file}...")
    try:
        labels_df = pd.read_csv(label_file)
        print(f"Loaded {len(labels_df)} labels")
        print(f"Columns: {list(labels_df.columns)}")
        print(f"Quadrant distribution:")
        print(labels_df['4Q'].value_counts())
    except Exception as e:
        print(f"Error loading labels: {e}")
        return
    
    # Map quadrants to valence and arousal
    def quadrant_to_va(quadrant):
        # Q1: High Valence, High Arousal (Happy)
        # Q2: Low Valence, High Arousal (Angry)  
        # Q3: Low Valence, Low Arousal (Sad)
        # Q4: High Valence, Low Arousal (Relaxed)
        
        if quadrant == 1:
            return 0.8, 0.8
        elif quadrant == 2:
            return -0.8, 0.8
        elif quadrant == 3:
            return -0.8, -0.8
        elif quadrant == 4:
            return 0.8, -0.8
        else:
            return 0.0, 0.0
    
    print("Converting quadrants to valence and arousal...")
    va_values = labels_df['4Q'].apply(quadrant_to_va)
    labels_df['valence'] = [va[0] for va in va_values]
    labels_df['arousal'] = [va[1] for va in va_values]
    
    # Process MIDI files
    print("Processing MIDI files...")
    data = []
    
    # Define bins
    tempo_bins = [(0, 60), (60, 80), (80, 100), (100, 120), (120, 140), (140, 160), (160, 180), (180, 200), (200, 300)]
    density_bins = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    velocity_bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 127)]
    
    # Key modes (simplified)
    key_modes = [
        'C_MAJOR', 'C_MINOR', 'C#_MAJOR', 'C#_MINOR', 'D_MAJOR', 'D_MINOR',
        'D#_MAJOR', 'D#_MINOR', 'E_MAJOR', 'E_MINOR', 'F_MAJOR', 'F_MINOR',
        'F#_MAJOR', 'F#_MINOR', 'G_MAJOR', 'G_MINOR', 'G#_MAJOR', 'G#_MINOR',
        'A_MAJOR', 'A_MINOR', 'A#_MAJOR', 'A#_MINOR', 'B_MAJOR', 'B_MINOR'
    ]
    
    processed = 0
    failed = 0
    
    for idx, row in labels_df.iterrows():
        if processed % 100 == 0:
            print(f"Processed {processed}/{len(labels_df)} files...")
        
        midi_file = midi_dir / f"{row['ID']}.mid"
        
        if not midi_file.exists():
            failed += 1
            continue
        
        try:
            # Extract musical features
            key_mode = get_key_mode(midi_file)
            tempo = get_tempo(midi_file)
            density = get_note_density(midi_file)
            velocity = get_velocity_stats(midi_file)
            
            # Map to bins
            tempo_bin = map_to_bins(tempo, tempo_bins)
            density_bin = map_to_bins(density, density_bins)
            velocity_bin = map_to_bins(velocity, velocity_bins)
            
            # Find key mode index
            try:
                key_mode_idx = key_modes.index(key_mode)
            except ValueError:
                key_mode_idx = 0  # Default to C_MAJOR
            
            data.append({
                'id': row['ID'],
                'valence': float(row['valence']),
                'arousal': float(row['arousal']),
                'quadrant': int(row['4Q']),
                'tempo': float(tempo),
                'tempo_bin': int(tempo_bin),
                'key_mode': key_mode,
                'key_mode_idx': int(key_mode_idx),
                'density': float(density),
                'density_bin': int(density_bin),
                'velocity': float(velocity),
                'velocity_bin': int(velocity_bin)
            })
            
            processed += 1
            
        except Exception as e:
            print(f"Error processing {midi_file}: {e}")
            failed += 1
            continue
    
    print(f"Successfully processed {processed} files, failed {failed}")
    
    if not data:
        print("No data processed successfully!")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Save data
    output_file = output_dir / "mapper_train.parquet"
    df.to_parquet(output_file, index=False)
    print(f"Saved {len(df)} samples to {output_file}")
    
    # Save statistics
    stats = {
        'total_samples': len(df),
        'tempo_range': [float(df['tempo'].min()), float(df['tempo'].max())],
        'density_range': [float(df['density'].min()), float(df['density'].max())],
        'velocity_range': [float(df['velocity'].min()), float(df['velocity'].max())],
        'valence_range': [float(df['valence'].min()), float(df['valence'].max())],
        'arousal_range': [float(df['arousal'].min()), float(df['arousal'].max())],
        'quadrant_distribution': df['quadrant'].value_counts().to_dict(),
        'key_mode_distribution': df['key_mode'].value_counts().to_dict(),
        'tempo_bin_distribution': df['tempo_bin'].value_counts().to_dict(),
        'density_bin_distribution': df['density_bin'].value_counts().to_dict(),
        'velocity_bin_distribution': df['velocity_bin'].value_counts().to_dict()
    }
    
    with open(output_dir / "mapper_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Statistics saved to {output_dir / 'mapper_stats.json'}")
    print("EMOPIA mapper preparation complete!")

if __name__ == "__main__":
    prepare_emopia_mapper()










