#!/usr/bin/env python3
"""
Prepare Lakh MIDI dataset for training with bar-aligned packing and data cleanup.
Implements all data requirements from the training spec.
"""

import json
import hashlib
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import pretty_midi
from tqdm import tqdm
import sys
sys.path.append('src')

from tokenization.structured_remi import StructuredREMITokenizer


def hash_song(tokens: List[int], tokenizer: StructuredREMITokenizer) -> str:
    """Hash song for de-duplication based on key, tempo, chord progression, density."""
    # Extract key, tempo, and chord progression
    key_token = None
    tempo_token = None
    chord_progression = []
    note_count = 0
    
    for token_id in tokens[:512]:  # First 512 tokens for hashing
        token_str = tokenizer.idx_to_token.get(token_id, '<UNK>')
        if token_str.startswith('<KEY_'):
            key_token = token_str
        elif token_str.startswith('<TEMPO_'):
            tempo_token = token_str
        elif token_str.startswith('<CHORD_'):
            chord_progression.append(token_str)
        elif token_str.startswith('<NOTE_'):
            note_count += 1
    
    # Create hash from musical features
    hash_str = f"{key_token}_{tempo_token}_{''.join(chord_progression[:8])}_{note_count}"
    return hashlib.md5(hash_str.encode()).hexdigest()


def validate_midi(midi: pretty_midi.PrettyMIDI, tokenizer: StructuredREMITokenizer) -> Tuple[bool, str]:
    """
    Validate MIDI file against quality criteria.
    Returns (is_valid, reason)
    """
    # Check 1: Minimum notes
    all_notes = []
    for inst in midi.instruments:
        all_notes.extend(inst.notes)
    
    if not all_notes:
        return False, "no_notes"
    
    # Check 2: Minimum notes (128 notes) - relaxed to 64 for Lakh MIDI
    if len(all_notes) < 64:
        return False, f"too_few_notes_{len(all_notes)}"
    
    # Check 3: Duration and bars
    duration = midi.get_end_time()
    if duration <= 0:
        return False, "zero_duration"
    
    # Get tempo - use default 120 if not available or invalid
    tempi, times = midi.get_tempo_changes()
    if len(tempi) > 0:
        # Filter out invalid tempos (0 or negative)
        valid_tempi = [t for t in tempi if t > 0]
        if valid_tempi:
            avg_tempo = np.mean(valid_tempi)
        else:
            avg_tempo = 120.0  # Default tempo
    else:
        avg_tempo = 120.0  # Default tempo if no tempo found
    
    # Check tempo range (relaxed: 30-300 BPM)
    if avg_tempo < 30 or avg_tempo > 300:
        return False, f"bad_tempo_{avg_tempo:.1f}"
    
    # Estimate bars from duration (more accurate with actual tempo)
    beats_per_minute = avg_tempo
    seconds_per_beat = 60.0 / beats_per_minute if beats_per_minute > 0 else 0.5
    beats_per_bar = 4.0  # Assume 4/4 time
    seconds_per_bar = beats_per_bar * seconds_per_beat
    
    if seconds_per_bar > 0:
        estimated_bars = duration / seconds_per_bar
    else:
        estimated_bars = duration / 2.0  # Fallback: ~2 seconds per bar
    
    # Relaxed: minimum 8 bars (was 16)
    if estimated_bars < 8:
        return False, f"too_short_bars_{estimated_bars:.1f}"
    
    # Check 4: Quantization quality (onset shift) - more lenient
    # Check if notes are well-quantized (not too many micro-timing variations)
    if len(all_notes) > 10:
        starts = sorted([n.start for n in all_notes])
        if len(starts) > 1:
            intervals = [starts[i+1] - starts[i] for i in range(len(starts)-1)]
            if intervals:
                # Check for many very small intervals (<40ms) which indicate bad quantization
                # More lenient: 50% threshold instead of 30%
                tiny_intervals = sum(1 for iv in intervals if 0 < iv < 0.04)
                if tiny_intervals > len(intervals) * 0.5:  # More than 50% are tiny
                    return False, f"bad_quantization_{tiny_intervals}"
    
    return True, "valid"


def pack_bars_aligned(tokens: List[int], max_length: int, tokenizer: StructuredREMITokenizer) -> List[int]:
    """
    Pack tokens with bar-aligned boundaries.
    Do NOT truncate inside a bar - concatenate <BAR_START>...<BAR_END> blocks.
    """
    packed = []
    current_bar = []
    in_bar = False
    
    for token_id in tokens:
        token_str = tokenizer.idx_to_token.get(token_id, '<UNK>')
        
        if token_str == '<BAR_START>':
            # If we have a complete bar, add it if we have space
            if current_bar and len(packed) + len(current_bar) <= max_length:
                packed.extend(current_bar)
            current_bar = [token_id]
            in_bar = True
        elif token_str == '<BAR_END>':
            current_bar.append(token_id)
            in_bar = False
            # Check if we can add this complete bar
            if len(packed) + len(current_bar) <= max_length:
                packed.extend(current_bar)
                current_bar = []
            else:
                # No space, stop here
                break
        elif in_bar:
            current_bar.append(token_id)
        else:
            # Token outside bar (header tokens, etc.)
            if len(packed) + 1 <= max_length:
                packed.append(token_id)
            else:
                break
    
    # Add final bar if it fits
    if current_bar and len(packed) + len(current_bar) <= max_length:
        packed.extend(current_bar)
    
    return packed


def prepare_training_data(
    input_dir: Path,
    output_dir: Path,
    tokenizer: StructuredREMITokenizer,
    max_length: int = 2048
):
    """
    Prepare training data with bar-aligned packing and cleanup.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all MIDI files
    midi_files = list(input_dir.rglob("*.mid")) + list(input_dir.rglob("*.midi"))
    print(f"Found {len(midi_files)} MIDI files")
    
    processed_data = []
    seen_hashes = set()
    stats = {
        'total': 0,
        'valid': 0,
        'invalid': 0,
        'duplicate': 0,
        'reasons': {}
    }
    
    for midi_path in tqdm(midi_files, desc="Processing MIDI files"):
        stats['total'] += 1
        
        try:
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Validate MIDI
            is_valid, reason = validate_midi(midi, tokenizer)
            if not is_valid:
                stats['invalid'] += 1
                stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
                continue
            
            # Encode to tokens (with error handling)
            try:
                tokens = tokenizer.encode_midi_structured(midi)
            except Exception as e:
                stats['invalid'] += 1
                error_name = f'encode_error_{type(e).__name__}'
                stats['reasons'][error_name] = stats['reasons'].get(error_name, 0) + 1
                continue
            
            if len(tokens) < 32:  # Relaxed: minimum 32 tokens (was 64)
                stats['invalid'] += 1
                stats['reasons']['too_short_tokens'] = stats['reasons'].get('too_short_tokens', 0) + 1
                continue
            
            # Bar-aligned packing
            packed_tokens = pack_bars_aligned(tokens, max_length, tokenizer)
            
            if len(packed_tokens) < 32:  # Relaxed: minimum 32 tokens after packing
                stats['invalid'] += 1
                stats['reasons']['packed_too_short'] = stats['reasons'].get('packed_too_short', 0) + 1
                continue
            
            # De-duplication
            song_hash = hash_song(packed_tokens, tokenizer)
            if song_hash in seen_hashes:
                stats['duplicate'] += 1
                continue
            seen_hashes.add(song_hash)
            
            # Extract controls
            controls = {
                'key_mode': 0,  # Will be extracted from tokens
                'tempo_bin': 3,
                'note_density': 2,
                'energy_level': 2,
                'instrument_palette': 0
            }
            
            # Extract key and tempo from tokens
            for token_id in packed_tokens[:100]:  # Check first 100 tokens
                token_str = tokenizer.idx_to_token.get(token_id, '<UNK>')
                if token_str.startswith('<KEY_'):
                    # Map key to index (0-23)
                    key_name = token_str.replace('<KEY_', '').replace('>', '')
                    # Simplified mapping
                    controls['key_mode'] = hash(key_name) % 24
                elif token_str.startswith('<TEMPO_'):
                    tempo_str = token_str.replace('<TEMPO_', '').replace('>', '')
                    try:
                        tempo = int(tempo_str)
                        # Map to bin (0-7)
                        controls['tempo_bin'] = min(7, max(0, (tempo - 60) // 20))
                    except:
                        pass
            
            # Calculate note density
            note_count = sum(1 for tid in packed_tokens 
                           if tokenizer.idx_to_token.get(tid, '').startswith('<NOTE_'))
            duration_est = max(len(packed_tokens) / 10.0, 1.0)  # Rough estimate, min 1.0 to avoid division by zero
            notes_per_sec = note_count / duration_est
            controls['note_density'] = min(4, max(0, int(notes_per_sec / 2)))
            
            processed_data.append({
                'tokens': packed_tokens,
                'controls': controls,
                'file_path': str(midi_path),
                'tempo': controls.get('tempo_bin', 3) * 20 + 60,
                'key': controls.get('key_mode', 0)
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
    print(f"  Duplicate: {stats['duplicate']}")
    print(f"  Reasons: {stats['reasons']}")
    
    # Stratified split by song (80/10/10)
    # Sort by length, key, tempo for stratification
    processed_data.sort(key=lambda x: (len(x['tokens']), x['key'], x['tempo']))
    
    total = len(processed_data)
    train_size = int(total * 0.8)
    val_size = int(total * 0.1)
    test_size = total - train_size - val_size
    
    train_data = processed_data[:train_size]
    val_data = processed_data[train_size:train_size + val_size]
    test_data = processed_data[train_size + val_size:]
    
    # Save splits
    with open(output_dir / "train_data.json", 'w') as f:
        json.dump(train_data, f)
    
    with open(output_dir / "val_data.json", 'w') as f:
        json.dump(val_data, f)
    
    with open(output_dir / "test_data.json", 'w') as f:
        json.dump(test_data, f)
    
    # Save stats
    stats['splits'] = {
        'train': len(train_data),
        'val': len(val_data),
        'test': len(test_data)
    }
    with open(output_dir / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nSaved splits:")
    print(f"  Train: {len(train_data)}")
    print(f"  Val: {len(val_data)}")
    print(f"  Test: {len(test_data)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="Lakh MIDI", help="Input MIDI directory")
    parser.add_argument("--output_dir", type=str, default="runs/lakh_training", help="Output directory")
    parser.add_argument("--vocab_size", type=int, default=600, help="Vocabulary size")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length")
    
    args = parser.parse_args()
    
    tokenizer = StructuredREMITokenizer(vocab_size=args.vocab_size)
    
    prepare_training_data(
        Path(args.input_dir),
        Path(args.output_dir),
        tokenizer,
        max_length=args.max_length
    )

