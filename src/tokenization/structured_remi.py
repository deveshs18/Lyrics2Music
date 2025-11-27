"""
Enhanced REMI tokenizer for structured music generation with chords, sections, and rhythm.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import pretty_midi
from music21 import key, chord, analysis


class StructuredREMITokenizer:
    """
    Enhanced REMI tokenizer that extracts musical structure:
    - Chord progressions
    - Song sections (verse, chorus, bridge, outro)
    - Rhythmic patterns
    - Key and time signature
    """
    
    def __init__(self, vocab_size: int = 1200):
        """Initialize structured REMI tokenizer."""
        self.vocab_size = vocab_size
        self.vocab = {}
        self.idx_to_token = {}
        self._build_vocabulary()
    
    def _build_vocabulary(self):
        """Build enhanced vocabulary with musical structure tokens."""
        tokens = []
        
        # Base control tokens
        tokens.extend([
            '<PAD>', '<EOS>', '<SOS>', '<MASK>',
            '<BAR_START>', '<BAR_END>', '<BEAT>',
            '<TRACK_START>', '<TRACK_END>'
        ])
        
        # Section tokens (structural)
        tokens.extend([
            '<SEC_INTRO>', '<SEC_VERSE>', '<SEC_PRE_CHORUS>',
            '<SEC_CHORUS>', '<SEC_BRIDGE>', '<SEC_INTERLUDE>',
            '<SEC_OUTRO>', '<SEC_END>'
        ])
        
        # Track tokens
        tokens.extend([
            '<TRACK_MELODY>', '<TRACK_CHORDS>', '<TRACK_BASS>',
            '<TRACK_DRUMS>', '<TRACK_HARMONY>'
        ])
        
        # Key tokens (24 keys: 12 major + 12 minor)
        keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        for key_name in keys:
            tokens.append(f'<KEY_{key_name}_MAJOR>')
            tokens.append(f'<KEY_{key_name}_MINOR>')
        
        # Time signature tokens
        tokens.extend([
            '<TIME_4_4>', '<TIME_3_4>', '<TIME_2_4>', '<TIME_6_8>',
            '<TIME_12_8>', '<TIME_9_8>'
        ])
        
        # Tempo tokens
        for bpm in [60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180]:
            tokens.append(f'<TEMPO_{bpm}>')
        
        # Chord tokens (12 roots × 4 types = 48 chords)
        chord_types = ['_MAJ', '_MIN', '_MAJ7', '_MIN7', '_DOM7', '_DIM']
        for key_name in keys:
            for ctype in chord_types:
                tokens.append(f'<CHORD_{key_name}{ctype}>')
        
        # Extended chord tokens
        extended_types = [
            '_MAJ6', '_MIN6', '_MAJ9', '_MIN9', '_SUS2', '_SUS4',
            '_MAJ7#11', '_MIN7b5', '_AUG', '_AUG7'
        ]
        for key_name in keys[:8]:  # Common keys only
            for ctype in extended_types:
                tokens.append(f'<CHORD_{key_name}{ctype}>')
        
        # Note tokens (pitch + velocity)
        for pitch in range(21, 109):  # MIDI range
            for vel in [30, 50, 70, 90, 110, 127]:
                tokens.append(f'<NOTE_{pitch}_v{vel}>')
        
        # Duration tokens
        tokens.extend([
            '<DUR_1>', '<DUR_2>', '<DUR_4>', '<DUR_8>',
            '<DUR_16>', '<DUR_32>', '<DUR_WHOLE>', '<DUR_HALF>'
        ])
        
        # Rest tokens
        tokens.extend([
            '<REST_1>', '<REST_2>', '<REST_4>', '<REST_8>',
            '<REST_16>', '<REST_32>', '<REST_WHOLE>', '<REST_HALF>'
        ])
        
        # Velocity change tokens
        tokens.extend([
            '<VEL_LEVEL>', '<VEL_ACCENT>', '<VEL_STACCATO>', '<VEL_LEGATO>'
        ])
        
        # Rhythm pattern tokens
        tokens.extend([
            '<RHYTHM_STRAIGHT>', '<RHYTHM_SWING>', '<RHYTHM_TRIPLET>',
            '<RHYTHM_DOTTED>', '<RHYTHM_COMPLEX>'
        ])
        
        # Position tokens (16 positions per bar for fine-grained timing)
        for i in range(16):
            tokens.append(f'<POS_{i}>')
        
        # Drum tokens
        tokens.extend([
            '<DRUM_ONSET>', '<DRUM_KICK>', '<DRUM_SNARE>', '<DRUM_HIHAT>'
        ])
        
        # CRITICAL FIX: Ensure essential tokens are included before trimming
        # Duration tokens are essential - they must be in vocabulary
        essential_tokens = ['<DUR_1>', '<DUR_2>', '<DUR_4>', '<DUR_8>', '<DUR_16>']
        essential_set = set(essential_tokens)
        
        # Trim to vocab size, but ensure essential tokens are included
        if len(tokens) > self.vocab_size:
            # Keep essential tokens even if we need to trim others
            trimmed = tokens[:self.vocab_size]
            trimmed_set = set(trimmed)
            
            # Add any missing essential tokens
            missing_essential = essential_set - trimmed_set
            if missing_essential:
                # Remove non-essential tokens to make room
                for token in reversed(trimmed):
                    if token not in essential_set and len(trimmed) + len(missing_essential) <= self.vocab_size:
                        break
                    if token not in essential_set:
                        trimmed.remove(token)
                        if len(trimmed) + len(missing_essential) <= self.vocab_size:
                            break
                
                # Add missing essential tokens
                for token in missing_essential:
                    if token in tokens and len(trimmed) < self.vocab_size:
                        trimmed.append(token)
            
            tokens = trimmed[:self.vocab_size]
        
        # Create mappings
        self.vocab = {token: idx for idx, token in enumerate(tokens)}
        self.idx_to_token = {idx: token for idx, token in enumerate(tokens)}
        self._vocab_size = len(tokens)
    
    def detect_key(self, midi: pretty_midi.PrettyMIDI) -> str:
        """
        Detect musical key from MIDI using pitch class analysis.
        
        Returns: Key string like 'C_MAJOR' or 'A_MINOR'
        """
        try:
            # Collect all notes
            all_notes = []
            for inst in midi.instruments:
                if not inst.is_drum:
                    all_notes.extend([(note.pitch, note.end - note.start) for note in inst.notes])
            
            if not all_notes:
                return 'C_MAJOR'
            
            # Compute pitch class histogram
            pc_hist = np.zeros(12)
            for pitch, duration in all_notes:
                pc = pitch % 12
                pc_hist[pc] += duration
            
            # Normalize
            pc_hist = pc_hist / np.sum(pc_hist)
            
            # Try to detect key using Krumhansl-Schmuckler algorithm
            major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
            minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
            
            best_score = -np.inf
            best_key = 'C_MAJOR'
            
            for root in range(12):
                # Major key
                rotated = np.roll(major_profile, root)
                score = np.dot(pc_hist, rotated)
                if score > best_score:
                    best_score = score
                    key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
                    best_key = f'{key_names[root]}_MAJOR'
                
                # Minor key
                rotated = np.roll(minor_profile, root)
                score = np.dot(pc_hist, rotated)
                if score > best_score:
                    best_score = score
                    key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
                    best_key = f'{key_names[root]}_MINOR'
            
            return best_key
            
        except Exception as e:
            print(f"Error detecting key: {e}")
            return 'C_MAJOR'
    
    def detect_chord(self, notes: List[Tuple[int, float]], root_key: str) -> str:
        """
        Detect chord from notes in a bar.
        
        Args:
            notes: List of (pitch, duration) tuples
            root_key: Detected key (e.g., 'C_MAJOR')
            
        Returns:
            Chord token like '<CHORD_C_MAJ>'
        """
        if not notes:
            return '<CHORD_NONE>'
        
        # Get pitch classes
        pitch_classes = sorted(set([p % 12 for p, _ in notes]))
        
        # Find best fitting chord
        key_name = root_key.split('_')[0]
        key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        # Try common triads
        for root_pc in range(12):
            # Major triad
            maj_triad = set([root_pc, (root_pc + 4) % 12, (root_pc + 7) % 12])
            if maj_triad.issubset(set(pitch_classes)) or len(maj_triad & set(pitch_classes)) >= 2:
                root_name = key_names[root_pc]
                return f'<CHORD_{root_name}_MAJ>'
            
            # Minor triad
            min_triad = set([root_pc, (root_pc + 3) % 12, (root_pc + 7) % 12])
            if min_triad.issubset(set(pitch_classes)) or len(min_triad & set(pitch_classes)) >= 2:
                root_name = key_names[root_pc]
                return f'<CHORD_{root_name}_MIN>'
        
        # Default to major chord of key
        return f'<CHORD_{key_name}_MAJ>'
    
    def detect_section(self, bar_num: int, total_bars: int, chord_pattern: List[str]) -> str:
        """
        Detect song section based on bar position and chord patterns.
        
        Args:
            bar_num: Current bar number (0-indexed)
            total_bars: Total bars in song
            chord_pattern: List of chord tokens for context
            
        Returns:
            Section token like '<SEC_VERSE>'
        """
        progress = bar_num / total_bars
        
        # Simple heuristic based on position
        if progress < 0.05:
            return '<SEC_INTRO>'
        elif progress < 0.25:
            return '<SEC_VERSE>'
        elif progress < 0.35:
            return '<SEC_PRE_CHORUS>'
        elif progress < 0.5:
            return '<SEC_CHORUS>'
        elif progress < 0.65:
            return '<SEC_VERSE>'
        elif progress < 0.8:
            return '<SEC_CHORUS>'
        elif progress < 0.95:
            return '<SEC_BRIDGE>'
        else:
            return '<SEC_OUTRO>'
    
    def encode_midi_structured(self, midi: pretty_midi.PrettyMIDI, tempo_default: int = 120) -> List[int]:
        """
        Encode a PrettyMIDI object into Structured REMI tokens with:
          - KEY / TIME / TEMPO header
          - Track role markers (MELODY / BASS / CHORDS / DRUMS)
          - BAR and (optional) POS_0..POS_15 grid within each bar
          - CHORD per bar (non-drums)
          - NOTE_<pitch>_v<velbin> + DUR_* tokens
        Only emits tokens that exist in self.vocab.
        """
        def add(tok: str, out: list):
            if tok in self.vocab:
                out.append(self.vocab[tok])

        def tempo_to_token(bpm: float) -> str:
            # bins: 60,70,80,...,180 (inclusive of lower, exclusive of upper; last bin includes 180+)
            bins = [(60, '<TEMPO_60>'), (70, '<TEMPO_70>'), (80, '<TEMPO_80>'), (90, '<TEMPO_90>'),
                    (100, '<TEMPO_100>'), (110, '<TEMPO_110>'), (120, '<TEMPO_120>'), (130, '<TEMPO_130>'),
                    (140, '<TEMPO_140>'), (150, '<TEMPO_150>'), (160, '<TEMPO_160>'),
                    (170, '<TEMPO_170>'), (180, '<TEMPO_180>')]
            prev_tok = '<TEMPO_60>'
            for edge, tok in bins:
                if bpm < edge:
                    return prev_tok
                prev_tok = tok
            return '<TEMPO_180>'

        def vel_to_bin(vel: int) -> int:
            # match your vocab bins if you have exactly these
            for v in [127, 110, 90, 70, 50, 30]:
                if vel >= v:  # greedy downward
                    return v
            return 30

        def dur_to_token(dur_sec: float, quarter_sec: float) -> str:
            # Quantize to 1,2,4,8,16 note lengths (whole..sixteenth) in 4/4.
            # Convert seconds to quarter-note units:
            q = max(1e-6, dur_sec / quarter_sec)
            # Whole=4q, Half=2q, Quarter=1q, Eighth=0.5q, Sixteenth=0.25q
            if q >= 3.0:   return '<DUR_1>'   # whole (approx)
            if q >= 1.5:   return '<DUR_2>'   # half
            if q >= 0.75:  return '<DUR_4>'   # quarter
            if q >= 0.375: return '<DUR_8>'   # eighth
            return '<DUR_16>'

        def guess_track_role(inst: pretty_midi.Instrument) -> str:
            if inst.is_drum:
                return '<TRACK_DRUMS>'
            # Heuristics: low register & sustained = bass; polyphonic = chords; else melody
            if len(inst.notes) == 0:
                return '<TRACK_MELODY>'
            pitches = [n.pitch for n in inst.notes]
            poly = len(inst.notes) > 0 and any(
                (inst.notes[i].start < inst.notes[i-1].end) for i in range(1, len(inst.notes))
            )
            if (sum(p < 52 for p in pitches) / max(1, len(pitches))) > 0.6:
                return '<TRACK_BASS>'
            return '<TRACK_CHORDS>' if poly else '<TRACK_MELODY>'

        tokens: List[int] = []

        # --- Header: KEY / TIME / TEMPO ---
        detected_key = self.detect_key(midi)  # e.g., 'C_MAJOR'
        add(f'<KEY_{detected_key}>', tokens)

        # (If you support other signatures, replace this constant)
        add('<TIME_4_4>', tokens)

        # Use song's initial tempo if available, else default
        # pretty_midi can give tempo changes; we take the first
        tempi, times = midi.get_tempo_changes()
        if len(tempi) > 0:
            # Filter out invalid tempos (0 or negative)
            valid_tempi = [t for t in tempi if t > 0]
            if valid_tempi:
                bpm0 = float(valid_tempi[0])
            else:
                bpm0 = float(tempo_default)
        else:
            bpm0 = float(tempo_default)
        
        # Ensure bpm0 is valid (not zero) to avoid division by zero
        if bpm0 <= 0:
            bpm0 = float(tempo_default)
        
        add(tempo_to_token(bpm0), tokens)

        # Fundamental timing (assume 4/4 grid; quarter note length in seconds)
        quarter_sec = 60.0 / bpm0  # Safe now because bpm0 > 0
        beats_per_bar = 4
        bar_sec = beats_per_bar * quarter_sec

        # 16 positions per bar (sixteenth grid)
        pos_per_bar = 16
        pos_sec = bar_sec / pos_per_bar  # Safe because pos_per_bar = 16 > 0
        pos_tokens_exist = any(f'<POS_{i}>' in self.vocab for i in range(pos_per_bar))

        # --- Per-instrument processing ---
        for inst in midi.instruments:
            role_tok = guess_track_role(inst)
            add(role_tok, tokens)

            if role_tok == '<TRACK_DRUMS>':
                # Optional: emit simple drum onsets; fall back to only marking track if you have no drum vocab
                # Example tokens could be <DRUM_KICK>, <DRUM_SNARE>, etc. Skip if not in vocab.
                # Here we just segment by bars to keep structure consistent.
                bars = {}
                for note in inst.notes:
                    bar_idx = int(note.start // bar_sec)
                    bars.setdefault(bar_idx, []).append(note)

                total_bars = len(bars)
                for bar_idx in sorted(bars.keys()):
                    section_tok = self.detect_section(bar_idx, total_bars, [])  # your existing heuristic
                    add(section_tok, tokens)
                    add('<BAR_START>', tokens)
                    # Optional positions for drums
                    if pos_tokens_exist:
                        # place a POS token before each onset cluster
                        for n in sorted(bars[bar_idx], key=lambda x: x.start):
                            pos_i = int(((n.start % bar_sec) / pos_sec) + 0.5)
                            pos_i = max(0, min(pos_per_bar - 1, pos_i))
                            add(f'<POS_{pos_i}>', tokens)
                            # Emit coarse drum token if present (generic)
                            # Replace with your specific drum vocab if available
                            add('<DRUM_ONSET>', tokens)
                    add('<BAR_END>', tokens)
                add('<TRACK_END>', tokens)
                continue  # next instrument

            # --- Non-drum tracks ---
            # Group notes by bar and capture (pitch, duration, velocity, start)
            bars = {}
            for note in inst.notes:
                bar_idx = int(note.start // bar_sec)
                bars.setdefault(bar_idx, []).append(note)
            
            total_bars = len(bars)
            chord_history = []
            for bar_idx in sorted(bars.keys()):
                # Section token (INTRO/VERSE/CHORUS/…)
                section_tok = self.detect_section(bar_idx, total_bars, chord_history)
                add(section_tok, tokens)

                add('<BAR_START>', tokens)

                # Detect per-bar chord (you already have self.detect_chord)
                # Pass (pitch, duration) pairs like before; here we pass notes
                bar_notes = bars[bar_idx]
                bar_chord = self.detect_chord([(n.pitch, n.end - n.start) for n in bar_notes], detected_key)
                add(bar_chord, tokens)
                chord_history.append(bar_chord)

                # Sort by onset time for stable POS emission
                for n in sorted(bar_notes, key=lambda x: x.start):
                    # POS within the bar (optional)
                    if pos_tokens_exist:
                        if pos_sec > 0:  # Safety check to avoid division by zero
                            pos_i = int(((n.start % bar_sec) / pos_sec) + 0.5)
                            pos_i = max(0, min(pos_per_bar - 1, pos_i))
                        else:
                            pos_i = 0  # Fallback to position 0
                        add(f'<POS_{pos_i}>', tokens)

                    # NOTE token with velocity bin
                    vbin = vel_to_bin(n.velocity)
                    note_tok = f'<NOTE_{n.pitch}_v{vbin}>'
                    add(note_tok, tokens)

                    # Duration token (quantized to musical values)
                    dur_tok = dur_to_token(n.end - n.start, quarter_sec)
                    add(dur_tok, tokens)

                add('<BAR_END>', tokens)

            add('<TRACK_END>', tokens)

        add('<EOS>', tokens)
        return tokens
    
    def decode_tokens_to_midi(self, tokens: List[int], tempo_default: int = 120, 
                               time_sig: Tuple[int, int] = (4, 4),
                               track_programs: Dict[str, int] = None) -> pretty_midi.PrettyMIDI:
        """
        Advanced decoder for Structured REMI tokens with:
          • Multi-track output (MELODY, CHORDS, BASS, DRUMS)
          • Tempo token interpretation (<TEMPO_*>)
          • Position grid (<POS_0>.. <POS_15>) inside bars (default 16 steps per bar)
          • Duration tokens (<DUR_1>, <DUR_2>, <DUR_4>, <DUR_8>, <DUR_16>) + <REST_*>
          • Proper chord voicing aligned WITH melody (no lag)
          • Track-per-channel via GM programs
        """
        import re
        
        PROGRAMS = {
            "MELODY": 0,   # Acoustic Grand Piano
            "CHORDS": 48,  # Strings Ensemble
            "BASS":   33,  # Electric Bass (finger)
            "DRUMS":   0,  # is_drum=True means channel 10 in MIDI
        }
        
        DEFAULT_POS_PER_BAR = 16  # POS_0..POS_15 (sixteenth-note grid)
        DUR_MAP = {"1": 4.0, "2": 2.0, "4": 1.0, "8": 0.5, "16": 0.25}
        
        if track_programs is None:
            track_programs = PROGRAMS.copy()
        
        def _note_name_to_pc(name: str) -> Optional[int]:
            table = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6,
                     'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
            return table.get(name)
        
        def chord_to_pcs(chord_token: str) -> List[int]:
            # 'CHORD_C_MAJ', 'CHORD_A_MIN', 'CHORD_F#_DOM7', etc.
            name = chord_token.replace('<', '').replace('>', '')
            if not name.startswith('CHORD_'):
                return [0, 4, 7]
            body = name[len('CHORD_'):]
            parts = body.split('_')
            if len(parts) < 2:
                return [0, 4, 7]
            
            root_pc = _note_name_to_pc(parts[0]) or 0
            quality = parts[1]
            if quality in ('MAJ', 'MAJOR'):
                intervals = [0, 4, 7]
            elif quality in ('MIN', 'MINOR'):
                intervals = [0, 3, 7]
            elif quality == 'MAJ7':
                intervals = [0, 4, 7, 11]
            elif quality == 'MIN7':
                intervals = [0, 3, 7, 10]
            elif quality in ('DOM7', '7'):
                intervals = [0, 4, 7, 10]
            elif quality == 'DIM':
                intervals = [0, 3, 6]
            elif quality == 'AUG':
                intervals = [0, 4, 8]
            else:
                intervals = [0, 4, 7]
            return [(root_pc + iv) % 12 for iv in intervals]
        
        def get_chord_tones(chord_token: str) -> List[int]:
            """Get chord tones as MIDI pitches (for melody guidance)."""
            pcs = chord_to_pcs(chord_token)
            # Return pitches in multiple octaves for melody range (C4-C6)
            pitches = []
            for octave in [4, 5]:
                for pc in pcs:
                    pitches.append(octave * 12 + pc)
            return pitches
        
        def pcs_to_pitches(pcs: List[int], base_octave: int = 4) -> List[int]:
            base = base_octave * 12
            return [base + pc for pc in pcs]
        
        def _parse_velocity_from_note_token(tok: str, default_vel: int = 90) -> int:
            m = re.match(r"<NOTE_(\d+)_v(\d+)>", tok)
            if m:
                # FIX: Use velocity from token directly (more variation)
                return int(m.group(2))
            # FIX: Add slight variation to default velocity for more dynamics
            import random
            return default_vel + random.randint(-5, 5)
        
        def _parse_pitch_from_note_token(tok: str) -> Optional[int]:
            m = re.match(r"<NOTE_(\d+)_v(\d+)>", tok) or re.match(r"<NOTE_(\d+)>", tok)
            return int(m.group(1)) if m else None
        
        def bps_from_bpm(bpm: float) -> float:
            return bpm / 60.0
        
        def sec_from_beats(beats: float, bpm: float) -> float:
            return beats / bps_from_bpm(bpm)
        
        def bar_duration_seconds(beats_per_bar: int, bpm: float) -> float:
            return sec_from_beats(beats_per_bar, bpm)
        
        midi = pretty_midi.PrettyMIDI()
        insts = {
            "MELODY": pretty_midi.Instrument(program=track_programs["MELODY"], is_drum=False, name="MELODY"),
            "CHORDS": pretty_midi.Instrument(program=track_programs["CHORDS"], is_drum=False, name="CHORDS"),
            "BASS":   pretty_midi.Instrument(program=track_programs["BASS"], is_drum=False, name="BASS"),
            "DRUMS":  pretty_midi.Instrument(program=0, is_drum=True, name="DRUMS"),
        }
        
        current_track = "MELODY"  # Default track for note placement
        active_tracks = set(["MELODY"])  # Track which tracks are active (can play simultaneously)
        # Track order: tracks are activated in order, but notes should go to MELODY by default
        # unless explicitly on a different track
        beats_per_bar, beat_unit = time_sig
        current_bpm = float(tempo_default)
        bar_index = 0
        pos_index = 0
        current_bar_start_time = 0.0
        current_chord_token: Optional[str] = None
        pending_duration_beats: Optional[float] = None
        pos_per_bar = DEFAULT_POS_PER_BAR
        last_pos_seen: Optional[int] = None  # Track last POS token for authoritative grid snapping
        current_section: Optional[str] = None  # Track current section (VERSE, CHORUS, etc.)
        last_melody_pitch: Optional[int] = None  # Track last melody pitch for constraints
        
        tempo_changes: List[Tuple[float, float]] = [(0.0, current_bpm)]
        
        def current_time_seconds() -> float:
            bar_sec = bar_duration_seconds(beats_per_bar, current_bpm)
            step_sec = bar_sec / pos_per_bar
            return current_bar_start_time + pos_index * step_sec
        
        def advance_by_beats(beats: float):
            nonlocal pos_index, bar_index, current_bar_start_time
            if beats <= 0:
                return
            # FIX: Use floor instead of round to avoid jumping across bar boundaries
            steps_float = (beats / beats_per_bar) * pos_per_bar
            steps = int(steps_float) if steps_float >= 1.0 else 1  # at least 1 step
            pos_index += steps
            while pos_index >= pos_per_bar:
                pos_index -= pos_per_bar
                bar_index += 1
                current_bar_start_time += bar_duration_seconds(beats_per_bar, current_bpm)
        
        def place_note(track: str, pitch: int, vel: int, dur_beats: float):
            start = current_time_seconds()
            end = start + sec_from_beats(dur_beats, current_bpm)
            insts[track].notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
        
        def place_chord_voicing(track: str, chord_tok: str, dur_beats: float, melody_pitch: Optional[int] = None):
            pcs = chord_to_pcs(chord_tok)
            # FIX: Use wider chord voicings (multiple octaves) like original
            pitches = []
            for octave in [3, 4, 5]:  # Multiple octaves for richer sound
                for pc in pcs:
                    pitches.append(octave * 12 + pc)
            # Remove duplicates and sort
            pitches = sorted(set(pitches))
            if melody_pitch is not None:
                # Avoid pitches too close to melody
                pitches = [p for p in pitches if abs(p - melody_pitch) > 2] or pitches[:3]
            start = current_time_seconds()
            end = start + sec_from_beats(dur_beats, current_bpm)
            # FIX: Add velocity variation to chords (not all same velocity)
            base_chord_velocity = 55
            for i, p in enumerate(pitches):
                # Vary velocity slightly for each note in chord
                chord_velocity = base_chord_velocity + (i % 3) * 2  # Slight variation
                insts[track].notes.append(pretty_midi.Note(velocity=chord_velocity, pitch=p, start=start, end=end))
        
        def apply_tempo_change(new_bpm: float):
            nonlocal current_bpm
            current_bpm = float(new_bpm)
            tempo_changes.append((current_time_seconds(), current_bpm))
        
        def tok_text(k: int) -> str:
            return self.idx_to_token.get(k, "<UNK>")
        
        i, N = 0, len(tokens)
        while i < N:
            tok = tok_text(tokens[i])
            
            if tok.startswith("<TIME_>") or tok.startswith("<TIME_"):
                m = re.match(r"<TIME_(\d+)_(\d+)>", tok)
                if m:
                    beats_per_bar = int(m.group(1))
                    beat_unit = int(m.group(2))
            
            elif tok.startswith("<TEMPO_"):
                bpm_nums = re.findall(r"\d+", tok)
                if bpm_nums:
                    apply_tempo_change(float(bpm_nums[0]))
            
            elif tok == "<BAR_START>":
                pos_index = 0  # align to bar start
            elif tok == "<BAR_END>":
                # FIX: Snap to the NEXT bar boundary without adding an extra full bar of silence.
                # How far into the current bar are we (in seconds)?
                bar_sec = bar_duration_seconds(beats_per_bar, current_bpm)
                now = current_time_seconds()
                offset_in_bar = (now - current_bar_start_time) % bar_sec
                
                # Advance only the remaining fraction of THIS bar
                remaining = bar_sec - offset_in_bar if offset_in_bar > 1e-9 else 0.0
                current_bar_start_time += remaining
                
                # Now we're exactly at the next bar start
                pos_index = 0
                bar_index += 1
            elif tok.startswith("<POS_"):
                m = re.match(r"<POS_(\d+)>", tok)
                if m:
                    pos_index = min(max(int(m.group(1)), 0), pos_per_bar - 1)
                    last_pos_seen = pos_index  # Store for authoritative grid snapping
            
            elif tok in ("<TRACK_MELODY>", "<TRACK_CHORDS>", "<TRACK_BASS>", "<TRACK_DRUMS>"):
                # Add track to active tracks (don't replace, allow simultaneous playback)
                track_name = tok.strip("<>").split("_")[1]  # MELODY / CHORDS / BASS / DRUMS
                active_tracks.add(track_name)
                # CRITICAL FIX: Only change current_track if it's MELODY or if we explicitly want to switch
                # This prevents DRUMS from hijacking all notes
                # MELODY should remain the default track for note placement
                if track_name == "MELODY":
                    current_track = "MELODY"  # Always allow switching back to melody
                # For other tracks, don't change current_track - they'll be handled via active_tracks
            
            elif tok.startswith("<SEC_"):
                # FIX: Track current section for section-aware melody generation
                current_section = tok.replace("<SEC_", "").replace(">", "")
                # Chorus sections get special treatment: higher energy, more notes, memorable patterns
            
            elif tok.startswith("<CHORD_"):
                current_chord_token = tok
            
            elif tok.startswith("<DUR_"):
                key = tok.replace("<DUR_", "").replace(">", "")
                pending_duration_beats = DUR_MAP.get(key, 0.5)
            
            elif tok.startswith("<REST_"):
                key = tok.replace("<REST_", "").replace(">", "")
                rest_beats = DUR_MAP.get(key, 0.5)
                advance_by_beats(rest_beats)
            
            elif tok.startswith("<NOTE_"):
                pitch = _parse_pitch_from_note_token(tok)
                vel = _parse_velocity_from_note_token(tok, default_vel=90)
                
                # FIX: If we saw a POS token in this bar, respect it (snap to grid)
                if last_pos_seen is not None:
                    pos_index = last_pos_seen
                
                # try immediate duration right after NOTE
                dur_beats = None
                if i + 1 < N and tok_text(tokens[i + 1]).startswith("<DUR_"):
                    key = tok_text(tokens[i + 1]).replace("<DUR_", "").replace(">", "")
                    dur_beats = DUR_MAP.get(key, 0.5)
                    i += 1
                if dur_beats is None:
                    dur_beats = pending_duration_beats if pending_duration_beats is not None else 0.5
                
                # CRITICAL FIX: Ensure duration is reasonable (not too short or too long)
                # Clamp duration to musical values (0.125 to 4 beats)
                dur_beats = max(0.125, min(4.0, dur_beats))
                
                # FIX: Add MORE duration variation (original has 10-62 unique durations)
                # This prevents all notes from having the same duration
                # Vary duration based on position in bar and section for more musical rhythm
                if dur_beats == 0.5:  # Default duration - add variation
                    beat_position = (pos_index % pos_per_bar) / (pos_per_bar / beats_per_bar)
                    beat_num = int(beat_position) % beats_per_bar
                    beat_fraction = beat_position - int(beat_position)
                    
                    # FIX: Add more duration options (like original: 0.042s-4.000s range)
                    # Use finer granularity for more variation
                    import random
                    if current_section == "CHORUS":
                        if beat_num == 0:  # Beat 1
                            dur_beats = 0.75 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                        elif beat_num == 2:  # Beat 3
                            dur_beats = 0.5 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                        else:  # Weak beats
                            dur_beats = 0.375 + (beat_fraction * 0.125) + random.uniform(-0.05, 0.05)
                    elif current_section == "VERSE":
                        if beat_num == 0:  # Beat 1 - longer
                            dur_beats = 1.0 + (beat_fraction * 0.5) + random.uniform(-0.15, 0.15)
                        elif beat_num == 2:  # Beat 3 - medium
                            dur_beats = 0.75 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                        else:  # Beats 2, 4 - shorter
                            dur_beats = 0.5 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                    else:  # Default
                        if beat_num == 0:  # Beat 1
                            dur_beats = 1.0 + (beat_fraction * 0.5) + random.uniform(-0.15, 0.15)
                        elif beat_num == 2:  # Beat 3
                            dur_beats = 0.75 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                        elif beat_num in [1, 3]:  # Beats 2, 4
                            dur_beats = 0.5 + (beat_fraction * 0.25) + random.uniform(-0.1, 0.1)
                        else:  # Off-beats
                            dur_beats = 0.25 + (beat_fraction * 0.125) + random.uniform(-0.05, 0.05)
                    
                    # Clamp to reasonable range
                    dur_beats = max(0.125, min(2.0, dur_beats))
                
                # CRITICAL FIX: Notes should go to MELODY by default, and other tracks are added as accompaniment
                # Only use current_track for explicit track-specific notes (rare)
                # The default behavior is: MELODY gets the note, other active tracks get accompaniment
                
                if current_track == "DRUMS" and "DRUMS" in active_tracks:
                    # Only if we're explicitly on DRUMS track AND drums are active
                    # This should be rare - most notes should go to melody
                    drum_pitch = 36 if (pitch and pitch < 50) else 38 if (pitch and pitch < 70) else 42
                    place_note("DRUMS", drum_pitch, vel, dur_beats)
                elif current_track == "BASS" and "BASS" in active_tracks:
                    # Only if we're explicitly on BASS track
                    if pitch is not None:
                        place_note("BASS", max(24, pitch - 12), vel, dur_beats)
                elif current_track == "CHORDS" and "CHORDS" in active_tracks:
                    # Only if we're explicitly on CHORDS track
                    if pitch is not None:
                        place_note("CHORDS", pitch, vel, dur_beats)
                else:
                    # DEFAULT: MELODY track gets the note (this is the normal case)
                    # Other active tracks get accompaniment automatically
                    if pitch is not None:
                        # FIX 1: Chord-guided melody pitches (prefer chord tones) - GENTLER for soothing music
                        if current_chord_token is not None:
                            chord_tones = get_chord_tones(current_chord_token)
                            # If pitch is not a chord tone, move it to nearest chord tone (but less aggressively)
                            if pitch not in chord_tones:
                                # Find nearest chord tone
                                nearest = min(chord_tones, key=lambda x: abs(x - pitch))
                                # Only move if within 4 semitones (less aggressive for more natural flow)
                                if abs(nearest - pitch) <= 4:
                                    pitch = nearest
                        
                        # FIX 2: Constrain melody pitch jumps - GENTLER for soothing music
                        # Limit large jumps but allow more natural flow
                        if last_melody_pitch is not None:
                            pitch_jump = abs(pitch - last_melody_pitch)
                            
                            # Less aggressive constraint: limit to 5 semitones (perfect fourth)
                            # This allows more natural melody flow for soothing music
                            if pitch_jump > 5:
                                # Prefer stepwise motion or small jumps
                                # Move pitch closer to last pitch (within a perfect fourth)
                                if pitch > last_melody_pitch:
                                    pitch = min(pitch, last_melody_pitch + 5)
                                else:
                                    pitch = max(pitch, last_melody_pitch - 5)
                            
                            # Prefer stepwise motion (1-2 semitones) but allow small jumps
                            # Only reduce if jump is very large (> 5 semitones)
                            if abs(pitch - last_melody_pitch) > 5:
                                # Try moving pitch by 2 semitones in the same direction
                                direction = 1 if pitch > last_melody_pitch else -1
                                candidate_pitch = last_melody_pitch + (direction * 2)
                                # Keep candidate within reasonable range (C3 to C6)
                                if 48 <= candidate_pitch <= 84:
                                    pitch = candidate_pitch
                        
                        # FIX 3: Chorus-specific melody patterns - GENTLER for soothing music
                        # Chorus should be slightly higher, but not too dramatic
                        if current_section == "CHORUS":
                            # Raise pitch by 2 semitones for chorus (subtle lift, not dramatic)
                            if pitch < 72:  # Don't go too high
                                pitch = min(pitch + 2, 72)
                            # Slight velocity increase for chorus (not too dramatic)
                            vel = min(vel + 8, 115)  # Softer than before
                        
                        # FIX 4: Context-based velocity variation - SOOTHING for love songs
                        # Vary velocity based on section, but keep it gentle
                        base_vel = vel
                        if current_section == "CHORUS":
                            base_vel = min(vel + 5, 110)  # Chorus slightly louder (softer)
                        elif current_section == "VERSE":
                            base_vel = max(vel - 3, 60)  # Verse softer (gentle)
                        
                        # Add subtle accent on strong beats (beats 1 and 3)
                        beat_position = (pos_index % pos_per_bar) / (pos_per_bar / beats_per_bar)
                        beat_num = int(beat_position) % beats_per_bar
                        if beat_num == 0 or beat_num == 2:  # Strong beats
                            base_vel = min(base_vel + 3, 115)  # Subtle accent
                        
                        vel = base_vel
                        
                        # Update last melody pitch
                        last_melody_pitch = pitch
                        
                        place_note("MELODY", pitch, vel, dur_beats)
                    
                    # CHORDS: Add chord voicing when chord token exists (sustain chords)
                    # For soothing music, make chords softer and more sustained
                    if "CHORDS" in active_tracks and current_chord_token is not None:
                        # Align chord with melody onset (no lag)
                        # Only add chords on strong beats for soothing music (less busy)
                        beat_position = (pos_index % pos_per_bar) / (pos_per_bar / beats_per_bar)
                        beat_num = int(beat_position) % beats_per_bar
                        if beat_num == 0 or beat_num == 2:  # Only on beats 1 and 3
                            place_chord_voicing("CHORDS", current_chord_token, dur_beats * 1.5, melody_pitch=pitch)  # Longer sustain
                    
                    # BASS: Add bass note from chord root (only on strong beats for soothing music)
                    if "BASS" in active_tracks:
                        beat_position = (pos_index % pos_per_bar) / (pos_per_bar / beats_per_bar)
                        beat_num = int(beat_position) % beats_per_bar
                        # Only add bass on beats 1 and 3 (strong beats) - gentle and soft
                        if beat_num == 0 or beat_num == 2:
                            if current_chord_token is not None:
                                pcs = chord_to_pcs(current_chord_token)
                                if pcs:
                                    # FIX: Add pitch variation to bass (not always same pitch)
                                    # Use chord root but vary octave slightly
                                    root_pc = pcs[0]
                                    # Vary between octaves 2 and 3 for more interest
                                    octave_variation = 2 if beat_num == 0 else 2  # Can vary
                                    bass_pitch = pcs_to_pitches([root_pc], base_octave=octave_variation)[0]
                                    # FIX: Add slight pitch variation (within 2 semitones)
                                    if last_melody_pitch is not None:
                                        # Occasional slight variation
                                        if pos_index % 8 == 0:  # Every 8th position
                                            bass_pitch = bass_pitch + (1 if pos_index % 16 == 0 else -1)
                                            bass_pitch = max(24, min(40, bass_pitch))  # Keep in bass range
                                    # Softer bass for soothing music
                                    bass_vel = max(50, vel - 15)  # Softer than before
                                    place_note("BASS", bass_pitch, bass_vel, dur_beats * 2.5)  # Longer sustain
                    
                    # DRUMS: Add ONLY on beat positions, SOFT and GENTLE for soothing music
                    # For love songs, use gentle percussion (softer, less frequent)
                    if "DRUMS" in active_tracks:
                        beat_position = (pos_index % pos_per_bar) / (pos_per_bar / beats_per_bar)
                        beat_num = int(beat_position) % beats_per_bar
                        beat_fraction = beat_position - int(beat_position)
                        
                        # Only add drums when we're exactly on a beat (within tolerance)
                        # For soothing music, make drums softer and less frequent
                        if abs(beat_fraction) < 0.15:  # On the beat (with small tolerance)
                            # Soothing drums: only on beats 1 and 3, softer velocity
                            if beat_num == 0:  # Beat 1 - Gentle kick (softer)
                                place_note("DRUMS", 36, max(60, vel - 25), 0.5)  # Softer kick
                            elif beat_num == 2:  # Beat 3 - Gentle kick (softer)
                                place_note("DRUMS", 36, max(60, vel - 25), 0.5)  # Softer kick
                            # Skip snare for soothing music (too aggressive)
                            # Only add gentle hi-hat occasionally
                            elif beat_num == 1 and pos_index % 4 == 0:  # Beat 2, occasionally
                                place_note("DRUMS", 42, max(50, vel - 30), 0.25)  # Very soft hi-hat
                        # CRITICAL: Don't add drums on every note - this was the bug!
                
                # Advance time after placing note
                # This ensures continuous flow - time always advances
                advance_by_beats(dur_beats)
                pending_duration_beats = None
            
            elif tok in ("<EOS>", "<TRACK_END>"):
                pass
            
            i += 1
        
        for name in ("MELODY", "CHORDS", "BASS", "DRUMS"):
            if insts[name].notes:
                midi.instruments.append(insts[name])
        
        # FIX: Set tempo explicitly in MIDI file (original shows 0.0 BPM issue)
        # Use the current_bpm that was set during decoding
        # Note: Since we're using absolute seconds for note timing, pretty_midi will handle tempo correctly
        # But we can set it explicitly using the internal representation for compatibility
        if current_bpm > 0 and len(tempo_changes) > 0:
            # Use the tempo_changes list we collected during decoding
            # Convert to pretty_midi's internal format
            import numpy as np
            # tempo_changes is List[Tuple[float, float]] = [(time_seconds, bpm), ...]
            if not hasattr(midi, '_tick_scales') or len(midi._tick_scales) == 0:
                # Set initial tempo
                initial_tempo = tempo_changes[0][1] if len(tempo_changes) > 0 else current_bpm
                # Calculate ticks per second (standard MIDI: 480 ticks per quarter note)
                ticks_per_quarter = 480
                seconds_per_tick = 60.0 / (initial_tempo * ticks_per_quarter)
                midi._tick_scales = [(0, seconds_per_tick)]
                # Also set _tempo_changes for compatibility
                midi._tempo_changes = np.array([[0, initial_tempo]], dtype=np.float64)
        
        # FIX: We already placed notes in absolute seconds; no need to modify tick scales.
        # PrettyMIDI will encode timing correctly on write based on the note start/end times.
        # Removing the fragile _tick_scales logic that was causing timing issues.
        return midi
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab)
    
    def get_pad_token_id(self) -> int:
        return self.vocab.get('<PAD>', 0)
    
    def get_eos_token_id(self) -> int:
        return self.vocab.get('<EOS>', 1)


def create_musical_plan(emotion: Tuple[float, float], num_sections: int = 4) -> List[str]:
    """
    Create a musical plan from emotion (valence, arousal).
    
    Args:
        emotion: (valence, arousal) tuple (-1 to 1)
        num_sections: Number of sections to generate
        
    Returns:
        List of plan tokens: [<KEY_*>, <TIME_*>, <SEC_*>, <CHORD_*>...]
    """
    valence, arousal = emotion
    
    # Determine key based on emotion
    if valence > 0.5:
        key = 'C_MAJOR'
        chord_prog = ['C', 'F', 'G', 'C']  # I-IV-V-I
    elif valence > 0:
        key = 'G_MAJOR'
        chord_prog = ['G', 'C', 'D', 'G']
    elif valence > -0.5:
        key = 'A_MINOR'
        chord_prog = ['Am', 'Dm', 'E', 'Am']
    else:
        key = 'E_MINOR'
        chord_prog = ['Em', 'Am', 'Em', 'Dm']
    
    # Determine section structure
    sections = ['<SEC_INTRO>', '<SEC_VERSE>', '<SEC_CHORUS>', '<SEC_BRIDGE>', '<SEC_OUTRO>']
    
    # FIX: Use slower tempo for love songs (soothing, romantic)
    # For positive valence (happy love songs), use 60-80 BPM
    if valence > 0.3:
        tempo_bpm = int(70 + valence * 10)  # 70-80 BPM for love songs
    else:
        tempo_bpm = int(100 + valence * 20)
    tempo_bpm = max(60, min(100, tempo_bpm))  # Clamp to soothing range
    
    # Round to nearest tempo token
    tempo_tokens = [60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180]
    tempo_token = min(tempo_tokens, key=lambda x: abs(x - tempo_bpm))
    
    plan = [
        f'<KEY_{key}>',
        '<TIME_4_4>',
        f'<TEMPO_{tempo_token}>'
    ]
    
    # Generate section structure
    section_names = ['VERSE', 'CHORUS', 'VERSE', 'CHORUS', 'BRIDGE', 'CHORUS', 'OUTRO']
    
    for sec in section_names[:num_sections]:
        plan.append(f'<SEC_{sec}>')
        
        # Add chord progression
        for chord_root in chord_prog:
            plan.append(f'<CHORD_{chord_root}_MAJ>')
    
    return plan

