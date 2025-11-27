#!/usr/bin/env python3
"""
Prepare Pop-K dataset for training.
Pop-K contains 305,815 modern pop music files (8-bar segments).
"""

import json
import sys
from pathlib import Path
from tqdm import tqdm
import pretty_midi
import numpy as np

sys.path.append('src')
from tokenization.structured_remi import StructuredREMITokenizer


def validate_popk_midi(midi_path):
    """Validate Pop-K MIDI file quality."""
    try:
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        
        # Pop-K files are 8-bar segments, so they're shorter
        duration = midi.get_end_time()
        if duration < 5 or duration > 120:  # 5s to 2min
            return False, "duration_out_of_range"
        
        # Check notes
        total_notes = sum(len(inst.notes) for inst in midi.instruments)
        if total_notes < 20:  # Lower threshold for 8-bar segments
            return False, "too_few_notes"
        
        return True, "valid"
    except Exception as e:
        return False, f"error_{type(e).__name__}"


def prepare_popk_dataset(
    popk_dir: Path,
    output_dir: Path,
    tokenizer: StructuredREMITokenizer,
    max_length: int = 2048,
    max_files: int = None  # Limit for testing
):
    """
    Prepare Pop-K dataset for training.
    
    Args:
        popk_dir: Path to Pop-K dataset
        output_dir: Output directory for processed data
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
        max_files: Maximum number of files to process (None = all)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all MIDI files
    midi_files = list(popk_dir.rglob("*.mid")) + list(popk_dir.rglob("*.midi"))
    
    if max_files:
        midi_files = midi_files[:max_files]
        print(f"Processing first {max_files} files for testing...")
    
    print(f"Found {len(midi_files)} MIDI files in Pop-K")
    
    processed_data = []
    stats = {
        'total': 0,
        'valid': 0,
        'invalid': 0,
        'reasons': {}
    }
    
    for midi_path in tqdm(midi_files, desc="Processing Pop-K"):
        stats['total'] += 1
        
        # Validate
        is_valid, reason = validate_popk_midi(midi_path)
        if not is_valid:
            stats['invalid'] += 1
            stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
            continue
        
        try:
            # Load and tokenize
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            tokens = tokenizer.encode_midi_structured(midi)
            
            if len(tokens) < 32:  # Lower threshold for 8-bar segments
                stats['invalid'] += 1
                stats['reasons']['too_short_tokens'] = stats['reasons'].get('too_short_tokens', 0) + 1
                continue
            
            # Truncate to max_length
            if len(tokens) > max_length:
                tokens = tokens[:max_length]
            
            # Extract controls (Pop-K is modern pop)
            controls = {
                'key_mode': 0,
                'tempo_bin': 4,      # Default ~140 BPM (upbeat pop)
                'note_density': 3,   # Higher density for pop
                'energy_level': 3,   # Higher energy for pop
                'instrument_palette': 0
            }
            
            # Extract key and tempo from tokens
            for token_id in tokens[:100]:
                token_str = tokenizer.idx_to_token.get(token_id, '<UNK>')
                if token_str.startswith('<KEY_'):
                    key_name = token_str.replace('<KEY_', '').replace('>', '')
                    controls['key_mode'] = hash(key_name) % 24
                elif token_str.startswith('<TEMPO_'):
                    tempo_str = token_str.replace('<TEMPO_', '').replace('>', '')
                    try:
                        tempo = int(tempo_str)
                        controls['tempo_bin'] = min(7, max(0, (tempo - 60) // 20))
                    except:
                        pass
            
            processed_data.append({
                'tokens': tokens,
                'controls': controls,
                'file_path': str(midi_path),
                'source': 'Pop-K',
                'genre': 'pop'
            })
            
            stats['valid'] += 1
            
        except Exception as e:
            stats['invalid'] += 1
            stats['reasons'][f'error_{type(e).__name__}'] = stats['reasons'].get(f'error_{type(e).__name__}', 0) + 1
            continue
    
    print(f"\nProcessing complete:")
    print(f"  Total: {stats['total']}")
    print(f"  Valid: {stats['valid']}")
    print(f"  Invalid: {stats['invalid']}")
    print(f"  Reasons: {stats['reasons']}")
    
    # Split into train/val/test (80/10/10)
    np.random.seed(42)
    indices = np.random.permutation(len(processed_data))
    
    train_size = int(len(processed_data) * 0.8)
    val_size = int(len(processed_data) * 0.1)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_data = [processed_data[i] for i in train_indices]
    val_data = [processed_data[i] for i in val_indices]
    test_data = [processed_data[i] for i in test_indices]
    
    # Save
    print(f"\nSaving to {output_dir}...")
    with open(output_dir / "train_data.json", 'w') as f:
        json.dump(train_data, f)
    
    with open(output_dir / "val_data.json", 'w') as f:
        json.dump(val_data, f)
    
    with open(output_dir / "test_data.json", 'w') as f:
        json.dump(test_data, f)
    
    with open(output_dir / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nSaved splits:")
    print(f"  Train: {len(train_data)}")
    print(f"  Val: {len(val_data)}")
    print(f"  Test: {len(test_data)}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--popk_dir", type=str, default="Pop-K", help="Pop-K dataset directory")
    parser.add_argument("--output_dir", type=str, default="runs/popk", help="Output directory")
    parser.add_argument("--vocab_size", type=int, default=600, help="Vocabulary size")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--max_files", type=int, default=None, help="Max files to process (for testing)")
    
    args = parser.parse_args()
    
    tokenizer = StructuredREMITokenizer(vocab_size=args.vocab_size)
    
    prepare_popk_dataset(
        Path(args.popk_dir),
        Path(args.output_dir),
        tokenizer,
        max_length=args.max_length,
        max_files=args.max_files
    )
