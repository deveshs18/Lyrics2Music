"""
REMI (REpresentation of MIDI) tokenization system for music generation.
"""

import re
import json
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np

# Handle FluidSynth import issues on Windows
try:
    import pretty_midi
    from music21 import stream, note, chord, meter, key, tempo, duration
    from music21.pitch import Pitch
    MIDI_AVAILABLE = True
except (ImportError, FileNotFoundError, OSError) as e:
    print(f"Warning: MIDI libraries not available: {e}")
    MIDI_AVAILABLE = False
    # Create dummy classes for testing
    class DummyPrettyMIDI:
        def __init__(self, *args, **kwargs):
            pass
        def write(self, *args, **kwargs):
            pass
        @property
        def tempo(self):
            return 120
        @tempo.setter
        def tempo(self, value):
            pass
        @property
        def instruments(self):
            return []
        def estimate_tempo(self):
            return 120
        def get_end_time(self):
            return 10.0
    
    class DummyInstrument:
        def __init__(self, *args, **kwargs):
            self.notes = []
            self.is_drum = False
            self.program = 0
    
    class DummyNote:
        def __init__(self, *args, **kwargs):
            pass
    
    pretty_midi = type('pretty_midi', (), {
        'PrettyMIDI': DummyPrettyMIDI,
        'Instrument': DummyInstrument,
        'Note': DummyNote
    })()


class REMITokenizer:
    """
    REMI tokenizer for converting MIDI to tokens and vice versa.
    """
    
    def __init__(self, vocab_size: int = 500):
        """
        Initialize REMI tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size
        """
        self.vocab_size = vocab_size
        self.vocab = {}
        self.idx_to_token = {}
        self._build_vocabulary()
    
    def _build_vocabulary(self) -> None:
        """Build the REMI vocabulary."""
        # Control tokens
        control_tokens = [
            '<PAD>', '<EOS>', '<SOS>', '<MASK>',
            '<BAR_START>', '<BAR_END>', '<TRACK_START>', '<TRACK_END>'
        ]
        
        # Track tokens
        track_tokens = [
            '<MELODY>', '<CHORDS>', '<BASS>', '<DRUMS>'
        ]
        
        # Note tokens (pitch + velocity combinations)
        note_tokens = []
        for pitch in range(21, 109):  # MIDI pitch range
            for velocity in [25, 50, 75, 100, 127]:  # Common velocity levels
                note_tokens.append(f'<NOTE_{pitch}_{velocity}>')
        
        # Rest tokens
        rest_tokens = [
            '<REST_1>', '<REST_2>', '<REST_4>', '<REST_8>', '<REST_16>'
        ]
        
        # Duration tokens
        duration_tokens = [
            '<DUR_1>', '<DUR_2>', '<DUR_4>', '<DUR_8>', '<DUR_16>', '<DUR_32>'
        ]
        
        # Chord tokens (common chord types)
        chord_tokens = [
            '<CHORD_MAJ>', '<CHORD_MIN>', '<CHORD_DIM>', '<CHORD_AUG>',
            '<CHORD_MAJ7>', '<CHORD_MIN7>', '<CHORD_DOM7>', '<CHORD_MIN7b5>'
        ]
        
        # Tempo tokens
        tempo_tokens = [
            '<TEMPO_60>', '<TEMPO_80>', '<TEMPO_100>', '<TEMPO_120>',
            '<TEMPO_140>', '<TEMPO_160>', '<TEMPO_180>', '<TEMPO_200>'
        ]
        
        # Key tokens
        key_tokens = []
        for key_name in ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']:
            key_tokens.extend([f'<KEY_{key_name}_MAJ>', f'<KEY_{key_name}_MIN>'])
        
        # Time signature tokens
        time_sig_tokens = [
            '<TIME_4_4>', '<TIME_3_4>', '<TIME_2_4>', '<TIME_6_8>'
        ]
        
        # Combine all tokens
        all_tokens = (
            control_tokens + track_tokens + note_tokens + rest_tokens + 
            duration_tokens + chord_tokens + tempo_tokens + key_tokens + time_sig_tokens
        )
        
        # Limit vocabulary size
        if len(all_tokens) > self.vocab_size:
            all_tokens = all_tokens[:self.vocab_size]
        
        # Create mappings
        self.vocab = {token: idx for idx, token in enumerate(all_tokens)}
        self.idx_to_token = {idx: token for idx, token in enumerate(all_tokens)}
    
    def encode_midi(self, midi_data: pretty_midi.PrettyMIDI, tempo: int = 120) -> List[int]:
        """
        Encode MIDI data to REMI tokens.
        
        Args:
            midi_data: PrettyMIDI object
            tempo: Tempo in BPM
            
        Returns:
            List of token indices
        """
        tokens = []
        
        # Add tempo token
        tempo_token = self._get_tempo_token(tempo)
        if tempo_token:
            tokens.append(self.vocab[tempo_token])
        
        # Add time signature token
        time_sig_token = '<TIME_4_4>'  # Default to 4/4
        tokens.append(self.vocab[time_sig_token])
        
        # Process each track
        for track_idx, instrument in enumerate(midi_data.instruments):
            if instrument.is_drum:
                track_token = '<DRUMS>'
            elif track_idx == 0:
                track_token = '<MELODY>'
            elif track_idx == 1:
                track_token = '<CHORDS>'
            elif track_idx == 2:
                track_token = '<BASS>'
            else:
                track_token = '<MELODY>'
            
            tokens.append(self.vocab['<TRACK_START>'])
            tokens.append(self.vocab[track_token])
            
            # Process notes
            for note in instrument.notes:
                # Add bar start if needed
                bar_start_time = int(note.start * 4) * 0.25  # Quantize to quarter notes
                if bar_start_time != int(note.start * 4) * 0.25:
                    tokens.append(self.vocab['<BAR_START>'])
                
                # Add note token
                note_token = f'<NOTE_{note.pitch}_{note.velocity}>'
                if note_token in self.vocab:
                    tokens.append(self.vocab[note_token])
                
                # Add duration token
                duration_token = self._get_duration_token(note.end - note.start)
                if duration_token:
                    tokens.append(self.vocab[duration_token])
            
            tokens.append(self.vocab['<TRACK_END>'])
        
        # Add EOS token
        tokens.append(self.vocab['<EOS>'])
        
        return tokens
    
    def decode_tokens_to_midi(self, tokens: List[int], tempo: int = 120) -> pretty_midi.PrettyMIDI:
        """
        Decode REMI tokens to MIDI data.
        
        Args:
            tokens: List of token indices
            tempo: Tempo in BPM
            
        Returns:
            PrettyMIDI object
        """
        midi = pretty_midi.PrettyMIDI()
        midi.tempo = tempo
        
        # Create instruments
        melody_instrument = pretty_midi.Instrument(program=0, is_drum=False)
        chord_instrument = pretty_midi.Instrument(program=0, is_drum=False)
        bass_instrument = pretty_midi.Instrument(program=32, is_drum=False)
        drum_instrument = pretty_midi.Instrument(program=0, is_drum=True)
        
        current_time = 0.0
        current_track = None
        current_notes = {}
        
        i = 0
        while i < len(tokens):
            token = self.idx_to_token.get(tokens[i], '<UNK>')
            
            if token == '<TRACK_START>':
                i += 1
                if i < len(tokens):
                    track_token = self.idx_to_token.get(tokens[i], '<MELODY>')
                    if track_token == '<MELODY>':
                        current_track = melody_instrument
                    elif track_token == '<CHORDS>':
                        current_track = chord_instrument
                    elif track_token == '<BASS>':
                        current_track = bass_instrument
                    elif track_token == '<DRUMS>':
                        current_track = drum_instrument
                    else:
                        current_track = melody_instrument
            
            elif token == '<TRACK_END>':
                current_track = None
            
            elif token == '<BAR_START>':
                current_time = int(current_time * 4) * 0.25  # Quantize to quarter notes
            
            elif token.startswith('<NOTE_'):
                # Parse note token
                parts = token.split('_')
                if len(parts) >= 3:
                    pitch = int(parts[1])
                    velocity = int(parts[2])
                    
                    # Look for duration token
                    duration = 0.5  # Default duration
                    if i + 1 < len(tokens):
                        next_token = self.idx_to_token.get(tokens[i + 1], '')
                        if next_token.startswith('<DUR_'):
                            duration = self._parse_duration_token(next_token)
                            i += 1
                    
                    # Add note to current track
                    if current_track is not None:
                        note = pretty_midi.Note(
                            velocity=velocity,
                            pitch=pitch,
                            start=current_time,
                            end=current_time + duration
                        )
                        current_track.notes.append(note)
                        current_time += duration
            
            elif token.startswith('<REST_'):
                # Parse rest token
                duration = self._parse_rest_token(token)
                current_time += duration
            
            i += 1
        
        # Add instruments to MIDI
        if melody_instrument.notes:
            midi.instruments.append(melody_instrument)
        if chord_instrument.notes:
            midi.instruments.append(chord_instrument)
        if bass_instrument.notes:
            midi.instruments.append(bass_instrument)
        if drum_instrument.notes:
            midi.instruments.append(drum_instrument)
        
        return midi
    
    def _get_tempo_token(self, tempo: int) -> Optional[str]:
        """Get tempo token for given tempo."""
        tempo_ranges = [
            (60, 70, '<TEMPO_60>'),
            (70, 90, '<TEMPO_80>'),
            (90, 110, '<TEMPO_100>'),
            (110, 130, '<TEMPO_120>'),
            (130, 150, '<TEMPO_140>'),
            (150, 170, '<TEMPO_160>'),
            (170, 190, '<TEMPO_180>'),
            (190, 210, '<TEMPO_200>')
        ]
        
        for min_tempo, max_tempo, token in tempo_ranges:
            if min_tempo <= tempo < max_tempo:
                return token
        return '<TEMPO_120>'  # Default
    
    def _get_duration_token(self, duration: float) -> Optional[str]:
        """Get duration token for given duration in beats."""
        duration_map = {
            0.25: '<DUR_16>',
            0.5: '<DUR_8>',
            1.0: '<DUR_4>',
            2.0: '<DUR_2>',
            4.0: '<DUR_1>'
        }
        
        # Find closest duration
        closest_duration = min(duration_map.keys(), key=lambda x: abs(x - duration))
        return duration_map[closest_duration]
    
    def _parse_duration_token(self, token: str) -> float:
        """Parse duration token to duration in beats."""
        duration_map = {
            '<DUR_16>': 0.25,
            '<DUR_8>': 0.5,
            '<DUR_4>': 1.0,
            '<DUR_2>': 2.0,
            '<DUR_1>': 4.0
        }
        return duration_map.get(token, 1.0)
    
    def _parse_rest_token(self, token: str) -> float:
        """Parse rest token to duration in beats."""
        rest_map = {
            '<REST_1>': 4.0,
            '<REST_2>': 2.0,
            '<REST_4>': 1.0,
            '<REST_8>': 0.5,
            '<REST_16>': 0.25
        }
        return rest_map.get(token, 1.0)
    
    def encode_controls(self, controls: Dict[str, Any]) -> List[int]:
        """
        Encode control parameters to tokens.
        
        Args:
            controls: Dictionary of control parameters
            
        Returns:
            List of control token indices
        """
        control_tokens = []
        
        # Key mode
        if 'key_mode' in controls:
            key = controls['key_mode']
            key_token = f'<KEY_{key}>'
            if key_token in self.vocab:
                control_tokens.append(self.vocab[key_token])
        
        # Tempo
        if 'tempo' in controls:
            tempo = controls['tempo']
            tempo_token = self._get_tempo_token(tempo)
            if tempo_token and tempo_token in self.vocab:
                control_tokens.append(self.vocab[tempo_token])
        
        # Energy level
        if 'energy_level' in controls:
            energy = controls['energy_level']
            energy_token = f'<ENERGY_{energy}>'
            if energy_token in self.vocab:
                control_tokens.append(self.vocab[energy_token])
        
        return control_tokens
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab)
    
    def get_pad_token_id(self) -> int:
        """Get padding token ID."""
        return self.vocab.get('<PAD>', 0)
    
    def get_eos_token_id(self) -> int:
        """Get end-of-sequence token ID."""
        return self.vocab.get('<EOS>', 1)
    
    def get_sos_token_id(self) -> int:
        """Get start-of-sequence token ID."""
        return self.vocab.get('<SOS>', 2)
    
    def save_vocab(self, filepath: str) -> None:
        """Save vocabulary to file."""
        vocab_data = {
            'vocab': self.vocab,
            'idx_to_token': self.idx_to_token,
            'vocab_size': self.vocab_size
        }
        with open(filepath, 'w') as f:
            json.dump(vocab_data, f, indent=2)
    
    def load_vocab(self, filepath: str) -> None:
        """Load vocabulary from file."""
        with open(filepath, 'r') as f:
            vocab_data = json.load(f)
        self.vocab = vocab_data['vocab']
        self.idx_to_token = vocab_data['idx_to_token']
        self.vocab_size = vocab_data['vocab_size']


def encode_midi(notes: List[Dict[str, Any]], tempo: int = 100, key: str = "MAJ") -> List[int]:
    """
    Encode MIDI notes to REMI tokens.
    
    Args:
        notes: List of note dictionaries with 'start', 'end', 'pitch', 'velocity', 'track'
        tempo: Tempo in BPM
        key: Musical key (MAJ/MIN)
        
    Returns:
        List of token indices
    """
    tokenizer = REMITokenizer()
    
    # Create PrettyMIDI object
    midi = pretty_midi.PrettyMIDI()
    midi.tempo = tempo
    
    # Group notes by track
    tracks = {}
    for note in notes:
        track_name = note.get('track', 'MELODY')
        if track_name not in tracks:
            tracks[track_name] = []
        tracks[track_name].append(note)
    
    # Create instruments for each track
    for track_name, track_notes in tracks.items():
        if track_name == 'DRUMS':
            instrument = pretty_midi.Instrument(program=0, is_drum=True)
        else:
            instrument = pretty_midi.Instrument(program=0, is_drum=False)
        
        for note in track_notes:
            midi_note = pretty_midi.Note(
                velocity=note['velocity'],
                pitch=note['pitch'],
                start=note['start'],
                end=note['end']
            )
            instrument.notes.append(midi_note)
        
        midi.instruments.append(instrument)
    
    return tokenizer.encode_midi(midi, tempo)


def decode_tokens_to_midi(tokens: List[int]) -> pretty_midi.PrettyMIDI:
    """
    Decode REMI tokens to MIDI.
    
    Args:
        tokens: List of token indices
        
    Returns:
        PrettyMIDI object
    """
    tokenizer = REMITokenizer()
    return tokenizer.decode_tokens_to_midi(tokens)
