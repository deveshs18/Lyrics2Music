#!/usr/bin/env python3
"""
Prepare POP909 dataset for training.
Converts POP909 MIDI files to tokenized format compatible with the music generator.
"""

import json
import sys
from pathlib import Path
from tqdm import tqdm
import pretty_midi
import numpy as np

sys.path.append('src')
from tokenization.structured_remi import StructuredREMITokenizer


def validate_pop909_midi(midi_path):
    """Validate POP909 MIDI file quality."""
    try:
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        
        # Check duration
        duration = midi.get_end_time()
        if duration < 10 or duration > 600:  # 10s to 10min
            return False, "duration_out_of_range"
        
        # Check notes
        total_notes = sum(len(inst.notes) for inst in midi.instruments)
        if total_notes < 50:
            return False, "too_few_notes"
        
        return True, "valid"
    except Exception as e:
        return False, f"error_{type(e).__name__}"


def prepare_pop909_dataset(
    pop909_dir: Path,
    output_dir: Path,
    tokenizer: StructuredREMITokenizer,
    max_length: int = 2048
):
    """
    Prepare POP909 dataset for training.
    
    Args:
        pop909_dir: Path to POP909 dataset
        output_dir: Output directory for processed data
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all MIDI files
    midi_files = list(pop909_dir.rglob("*.mid"))
    print(f"Found {len(midi_files)} MIDI files in POP909")
    
    processed_data = []
    stats = {
        'total': 0,
        'valid': 0,
        'invalid': 0,
        'reasons': {}
    }
    
    for midi_path in tqdm(midi_files, desc="Processing POP909"):
        stats['total'] += 1
        
        # Validate
        is_valid, reason = validate_pop909_midi(midi_path)
        if not is_valid:
            stats['invalid'] += 1
            stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
            continue
        
        try:
            # Load and tokenize
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            tokens = tokenizer.encode_midi_structured(midi)
            
            if len(tokens) < 64:
                stats['invalid'] += 1
                stats['reasons']['too_short_tokens'] = stats['reasons'].get('too_short_tokens', 0) + 1
                continue
            
            # Truncate to max_length
            if len(tokens) > max_length:
                tokens = tokens[:max_length]
            
            # Extract controls (POP909 is modern pop, so adjust defaults)
            controls = {
                'key_mode': 0,      # Will be extracted from tokens
                'tempo_bin': 3,     # Default ~120 BPM (pop tempo)
                'note_density': 3,  # Higher density for pop
                'energy_level': 3,  # Higher energy for pop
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
                'source': 'POP909',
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
    parser.add_argument("--pop909_dir", type=str, default="POP909", help="POP909 dataset directory")
    parser.add_argument("--output_dir", type=str, default="runs/pop909", help="Output directory")
    parser.add_argument("--vocab_size", type=int, default=600, help="Vocabulary size")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length")
    
    args = parser.parse_args()
    
    tokenizer = StructuredREMITokenizer(vocab_size=args.vocab_size)
    
    prepare_pop909_dataset(
        Path(args.pop909_dir),
        Path(args.output_dir),
        tokenizer,
        max_length=args.max_length
    )
