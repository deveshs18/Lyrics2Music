#!/usr/bin/env python3
"""
Script to prepare MIDI data for training.
"""

import argparse
import json
import pretty_midi
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from src.tokenization.remi import REMITokenizer


def process_midi_file(midi_path: str, tokenizer: REMITokenizer) -> Dict[str, Any]:
    """
    Process a single MIDI file.
    
    Args:
        midi_path: Path to MIDI file
        tokenizer: REMI tokenizer
        
    Returns:
        Dictionary with processed data
    """
    try:
        # Load MIDI file
        midi = pretty_midi.PrettyMIDI(midi_path)
        
        # Extract basic information
        tempo = int(midi.estimate_tempo())
        duration = midi.get_end_time()
        
        # Encode to tokens
        tokens = tokenizer.encode_midi(midi, tempo)
        
        # Extract basic controls (simplified)
        controls = {
            'key_mode': 'C_MAJOR',  # Would need key detection
            'tempo': tempo,
            'energy_level': 3,  # Would need energy analysis
            'note_density': 3,  # Would need density analysis
            'instrument_palette': 'PIANO'  # Would need instrument analysis
        }
        
        return {
            'tokens': tokens,
            'controls': controls,
            'tempo': tempo,
            'duration': duration,
            'num_notes': sum(len(instrument.notes) for instrument in midi.instruments)
        }
    
    except Exception as e:
        print(f"Error processing {midi_path}: {e}")
        return None


def process_midi_directory(
    midi_dir: str, 
    output_path: str,
    max_files: int = None
) -> None:
    """
    Process all MIDI files in a directory.
    
    Args:
        midi_dir: Directory containing MIDI files
        output_path: Path to save processed data
        max_files: Maximum number of files to process
    """
    midi_dir = Path(midi_dir)
    tokenizer = REMITokenizer()
    
    processed_data = []
    processed_count = 0
    error_count = 0
    
    # Find all MIDI files
    midi_files = list(midi_dir.glob('*.mid')) + list(midi_dir.glob('*.midi'))
    
    if max_files:
        midi_files = midi_files[:max_files]
    
    print(f"Processing {len(midi_files)} MIDI files...")
    
    for midi_file in midi_files:
        print(f"Processing {midi_file.name}...")
        
        data = process_midi_file(str(midi_file), tokenizer)
        if data:
            processed_data.append(data)
            processed_count += 1
        else:
            error_count += 1
    
    # Save processed data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(processed_data, f, indent=2)
    
    print(f"Processed {processed_count} files successfully")
    print(f"Errors: {error_count}")
    print(f"Data saved to {output_path}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Prepare MIDI data for training')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input MIDI directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Output data file path')
    parser.add_argument('--max_files', type=int, default=None,
                       help='Maximum number of files to process')
    
    args = parser.parse_args()
    
    # Process MIDI files
    process_midi_directory(
        midi_dir=args.input_dir,
        output_path=args.output,
        max_files=args.max_files
    )


if __name__ == '__main__':
    main()

