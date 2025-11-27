#!/usr/bin/env python3
"""
Generate structured music from lyrics using enhanced transformer with:
- Chord progressions
- Song sections (verse, chorus, bridge)
- Rhythmic patterns
- Musical flow
"""

import sys
from pathlib import Path
import torch
import numpy as np
import random

sys.path.append('src')

from common.seed import set_global_seed
from gen.structured_model import StructuredMusicTransformer, load_structured_model
from tokenization.structured_remi import StructuredREMITokenizer, create_musical_plan
from nlp.train_bert_va import BertVAModel
from mapper.mapper_model import VAControlMapper


# ============================================================================
# GENRE PRESETS - Instrument combinations for different emotional styles
# ============================================================================
# Each genre now has POOLS of instruments with WEIGHTS (probability)
# UPDATED: Removed solo instruments (Violin, Flute) that sound bad with chords
# Replaced with ENSEMBLES (Strings, Pads) that handle polyphony well
GENRE_PRESETS = {
    "romantic": {
        "name": "Romantic Ballad",
        "description": "Soft, intimate, warm",
        "instrument_pools": {
            "MELODY": [
                (0, 0.7),   # Acoustic Grand Piano (70% - Safe & Beautiful)
                (24, 0.2),  # Nylon Guitar (20% - Warm)
                (4, 0.1),   # Electric Piano (10% - Soft)
            ],
            "CHORDS": [
                (24, 0.6),  # Nylon Guitar (60% - Intimate)
                (48, 0.3),  # String Ensemble (30% - Lush background)
                (49, 0.1),  # Slow Strings (10%)
            ],
            "BASS": [
                (33, 0.8),  # Acoustic Bass (80% - Standard)
                (32, 0.2),  # Acoustic Bass (20%)
            ],
            "DRUMS": [
                (127, 1.0), # None (100% - Intimate)
            ]
        },
        "tempo_range": (60, 75),
        "velocity_range": (35, 65)
    },
    "heartbreak": {
        "name": "Heartbreak/Sad Ballad",
        "description": "Emotional, crying, melancholic",
        "instrument_pools": {
            "MELODY": [
                (48, 0.6),  # String Ensemble 1 (60% - Lush, handles chords well)
                (49, 0.3),  # String Ensemble 2 (30% - Slower attack)
                (0, 0.1),   # Piano (10% - Melancholic)
            ],
            "CHORDS": [
                (0, 0.7),   # Piano (70% - Main accompaniment)
                (48, 0.3),  # String Ensemble (30% - Background)
            ],
            "BASS": [
                (43, 0.6),  # Contrabass (60% - Deep)
                (42, 0.4),  # Cello (40% - Warm)
            ],
            "DRUMS": [
                (127, 1.0), # None (100% - Emotional)
            ]
        },
        "tempo_range": (62, 72),
        "velocity_range": (40, 70)
    },
    "upbeat": {
        "name": "Upbeat Pop",
        "description": "Bright, energetic, happy",
        "instrument_pools": {
            "MELODY": [
                (0, 0.6),   # Piano (60% - Clear melody)
                (25, 0.3),  # Steel Guitar (30% - Bright)
                (5, 0.1),   # Electric Piano 2 (10% - Pop sound)
            ],
            "CHORDS": [
                (25, 0.5),  # Steel Guitar (50% - Strumming)
                (0, 0.3),   # Piano (30% - Chords)
                (4, 0.2),   # Electric Piano (20%)
            ],
            "BASS": [
                (34, 0.7),  # Electric Bass (70% - Punchy)
                (33, 0.3),  # Acoustic Bass (30%)
            ],
            "DRUMS": [
                (0, 1.0),   # Full kit (100%)
            ]
        },
        "tempo_range": (115, 140),
        "velocity_range": (75, 110)
    },
    "intense": {
        "name": "Intense/Angry",
        "description": "Aggressive, powerful, rock",
        "instrument_pools": {
            "MELODY": [
                (29, 0.6),  # Overdrive Guitar (60% - Rock)
                (30, 0.4),  # Distorted Guitar (40% - Heavy)
            ],
            "CHORDS": [
                (30, 0.7),  # Distorted Guitar (70% - Power chords)
                (29, 0.3),  # Overdrive Guitar (30%)
            ],
            "BASS": [
                (34, 0.8),  # Electric Bass (80% - Picked)
                (36, 0.2),  # Slap Bass (20%)
            ],
            "DRUMS": [
                (0, 1.0),   # Heavy drums (100%)
            ]
        },
        "tempo_range": (125, 150),
        "velocity_range": (85, 120)
    },
    "chill": {
        "name": "Chill/Ambient",
        "description": "Relaxed, atmospheric, peaceful",
        "instrument_pools": {
            "MELODY": [
                (4, 0.5),   # Electric Piano (50% - Rhodes style)
                (11, 0.3),  # Vibraphone (30% - Dreamy)
                (88, 0.2),  # New Age Pad (20% - Soft)
            ],
            "CHORDS": [
                (89, 0.6),  # Warm Pad (60% - Background)
                (48, 0.4),  # Strings (40% - Soft)
            ],
            "BASS": [
                (33, 0.8),  # Acoustic Bass (80%)
                (35, 0.2),  # Fretless Bass (20% - Smooth)
            ],
            "DRUMS": [
                (127, 1.0), # None (100%)
            ]
        },
        "tempo_range": (70, 90),
        "velocity_range": (30, 55)
    },
    "epic": {
        "name": "Epic/Cinematic",
        "description": "Grand, powerful, orchestral",
        "instrument_pools": {
            "MELODY": [
                (48, 0.5),  # String Ensemble 1 (50%)
                (49, 0.3),  # String Ensemble 2 (30%)
                (52, 0.2),  # Choir Aahs (20%)
            ],
            "CHORDS": [
                (49, 0.6),  # String Ensemble 2 (60%)
                (48, 0.4),  # String Ensemble 1 (40%)
            ],
            "BASS": [
                (43, 0.7),  # Contrabass (70%)
                (42, 0.3),  # Cello (30%)
            ],
            "DRUMS": [
                (47, 0.8),  # Timpani (80%)
                (0, 0.2),   # Standard Kit (20%)
            ]
        },
        "tempo_range": (80, 110),
        "velocity_range": (70, 110)
    },
    "balanced": {
        "name": "Balanced/Default",
        "description": "Standard pop mix",
        "instrument_pools": {
            "MELODY": [
                (0, 0.7),   # Piano (70%)
                (25, 0.3),  # Steel Guitar (30%)
            ],
            "CHORDS": [
                (24, 0.6),  # Nylon Guitar (60%)
                (0, 0.4),   # Piano (40%)
            ],
            "BASS": [
                (33, 0.7),  # Acoustic Bass (70%)
                (34, 0.3),  # Electric Bass (30%)
            ],
            "DRUMS": [
                (0, 1.0),   # Standard drums (100%)
            ]
        },
        "tempo_range": (85, 110),
        "velocity_range": (55, 85)
    }
}


def select_instrument_from_pool(pool):
    """
    Select an instrument from a weighted pool.
    
    Args:
        pool: List of (instrument_id, weight) tuples
    
    Returns:
        Selected instrument ID
    """
    instruments, weights = zip(*pool)
    return random.choices(instruments, weights=weights, k=1)[0]



def get_genre_from_emotion(valence: float, arousal: float) -> str:
    """
    Determine genre/style based on emotion quadrants.
    
    Args:
        valence: Happiness (-1 to 1, negative=sad, positive=happy)
        arousal: Energy (-1 to 1, low=calm, high=energetic)
    
    Returns:
        Genre key from GENRE_PRESETS
    """
    # Very specific emotion-to-genre mapping
    if valence > 0.4 and arousal < 0.4:
        return "romantic"  # Happy + Calm = Romantic
    elif valence < 0.1 and arousal < 0.5:
        return "heartbreak"  # Sad + Calm = Heartbreak
    elif valence > 0.5 and arousal > 0.6:
        return "upbeat"  # Happy + Energetic = Upbeat
    elif valence < 0.1 and arousal > 0.5:
        return "intense"  # Sad + Energetic = Intense/Angry
    elif abs(valence) < 0.3 and arousal < 0.3:
        return "chill"  # Neutral + Very Calm = Chill
    elif abs(valence) > 0.6 and abs(arousal) > 0.6:
        return "epic"  # Extreme emotions = Epic
    else:
        return "balanced"  # Default


def load_models(device):
    """Load all models for structured generation."""
    models = {}
    
    print("Loading models...")
    
    # Load BERT VA model (for emotion detection)
    try:
        from transformers import AutoTokenizer
        bert_model = BertVAModel(
            model_name="distilbert-base-uncased",
            num_labels=2,
            dropout=0.1
        )
        checkpoint = torch.load("outputs/bert_va/best_model.pt", map_location=device)
        bert_model.load_state_dict(checkpoint['model_state_dict'])
        bert_model.to(device)
        bert_model.eval()
        bert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        models['bert_va'] = bert_model
        models['bert_tokenizer'] = bert_tokenizer
        print("  [OK] BERT VA model loaded")
    except Exception as e:
        print(f"  [WARNING] BERT VA model: {e}")
        models['bert_va'] = None
        models['bert_tokenizer'] = None
    
    # Load Mapper
    try:
        mapper_model = VAControlMapper(
            input_dim=2,
            hidden_dims=[128, 128],
            output_dims={
                'key_mode': 24,
                'tempo_bin': 8,
                'note_density': 5,
                'energy_level': 4,
                'instrument_palette': 6
            }
        )
        checkpoint = torch.load("outputs/mapper/best_model.pt", map_location=device)
        mapper_model.load_state_dict(checkpoint['model_state_dict'])
        mapper_model.to(device)
        mapper_model.eval()
        models['mapper'] = mapper_model
        print("  [OK] Mapper loaded")
    except Exception as e:
        print(f"  [WARNING] Mapper: {e}")
        models['mapper'] = None
    
    # Load Structured Transformer (use the FULLY TRAINED model from Lakh MIDI training)
    # Try final_model.pt first (best overall), then best_model_phase3.pt (best Phase 3)
    checkpoint_paths = [
        "outputs/structured_decoder/final_model.pt",  # Final trained model (best)
        "outputs/structured_decoder/best_model_phase3.pt",  # Best Phase 3 checkpoint
        "outputs/structured_gen/best_model.pt"  # Fallback to old model if exists
    ]
    
    models['generator'] = None
    for checkpoint_path in checkpoint_paths:
        try:
            if Path(checkpoint_path).exists():
                models['generator'] = load_structured_model(checkpoint_path, device)
                print(f"  [OK] Structured Transformer loaded from {checkpoint_path}")
                break
        except Exception as e:
            print(f"  [WARNING] Failed to load {checkpoint_path}: {e}")
            continue
    
    if models['generator'] is None:
        print("  [ERROR] Could not load any trained model!")
        print("  Training is required. Run: python train_structured_decoder.py")
    
    # Load tokenizer (use vocab size that matches trained model: 600)
    models['tokenizer'] = StructuredREMITokenizer(vocab_size=600)
    print("  [OK] Structured tokenizer loaded (vocab_size=600)")
    
    return models


def detect_emotion_from_lyrics(lyrics: str, bert_model=None, tokenizer=None, device=None) -> tuple:
    """Detect emotion from lyrics using BERT model if available, else fallback to word matching."""
    # Try to use BERT model if available
    if bert_model is not None and tokenizer is not None:
        try:
            from transformers import AutoTokenizer
            bert_model.eval()
            with torch.no_grad():
                # Tokenize lyrics
                inputs = tokenizer(
                    lyrics,
                    max_length=512,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                ).to(device)
                
                # Get predictions
                outputs = bert_model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']
                )
                
                # Extract VA values (logits are already in [-1, 1] range if trained properly)
                va_values = outputs['logits'][0].cpu().numpy()
                valence = float(np.clip(va_values[0], -1.0, 1.0))
                arousal = float(np.clip(va_values[1], -1.0, 1.0))
                
                print(f"  [BERT] Detected emotion: valence={valence:.2f}, arousal={arousal:.2f}")
                return valence, arousal
        except Exception as e:
            print(f"  [WARNING] BERT emotion detection failed: {e}")
            print(f"  [FALLBACK] Using word matching instead")
    
    # Fallback to simple word matching
    text = lyrics.lower()
    
    # Positive/negative words
    positive = ['love', 'beautiful', 'wonderful', 'perfect', 'dancing', 
                'happy', 'joy', 'darling', 'angel', 'wonderful', 'sweet']
    negative = ['sad', 'angry', 'hate', 'crying', 'lonely', 'pain', 'hurt']
    high_energy = ['dancing', 'excited', 'energetic', 'running', 'party']
    low_energy = ['calm', 'peaceful', 'quiet', 'gentle', 'slow', 'relaxed']
    
    valence = sum(0.1 if w in text else 0 for w in positive) - \
              sum(0.1 if w in text else 0 for w in negative)
    arousal = sum(0.1 if w in text else 0 for w in high_energy) - \
              sum(0.1 if w in text else 0 for w in low_energy)
    
    # Normalize to [-1, 1] range
    valence = max(-1.0, min(1.0, valence))
    arousal = max(-1.0, min(1.0, arousal))
    
    print(f"  [WORD MATCHING] Detected emotion: valence={valence:.2f}, arousal={arousal:.2f}")
    return valence, arousal


def create_control_vector(valence: float, arousal: float, mapper_model, tokenizer) -> torch.Tensor:
    """Create control vector from emotion."""
    device = next(mapper_model.parameters()).device
    
    # Generate controls from mapper
    va_tensor = torch.tensor([[valence, arousal]], dtype=torch.float32, device=device)
    
    if mapper_model:
        with torch.no_grad():
            controls = mapper_model.predict_controls(va_tensor)
        
        # Encode controls into 50-dim vector
        control_vec = torch.zeros(1, 50, dtype=torch.float32, device=device)
        
        # Map key_mode
        if 'key_mode' in controls:
            try:
                key_val = controls['key_mode']
                if isinstance(key_val, torch.Tensor):
                    key_bin = int(key_val.item())
                elif isinstance(key_val, list):
                    key_bin = int(key_val[0])
                else:
                    key_bin = 0
                
                if 0 <= key_bin < 24:
                    control_vec[0, key_bin % 24] = 1.0
            except:
                pass
        
        # Map tempo
        if 'tempo_bin' in controls:
            try:
                tempo_val = controls['tempo_bin']
                if isinstance(tempo_val, torch.Tensor):
                    tempo_bin = int(tempo_val.item())
                elif isinstance(tempo_val, list):
                    tempo_bin = int(tempo_val[0])
                else:
                    tempo_bin = 3
                
                if 0 <= tempo_bin < 8:
                    control_vec[0, 24 + tempo_bin] = 1.0
            except:
                control_vec[0, 27] = 1.0
        
        # Energy level
        if 'energy_level' in controls:
            try:
                energy = controls['energy_level']
                if isinstance(energy, torch.Tensor):
                    energy = int(energy.item())
                elif isinstance(energy, list):
                    energy = int(energy[0])
                else:
                    energy = 2
                
                control_vec[0, 32 + energy] = 1.0
            except:
                control_vec[0, 34] = 1.0
        
        return control_vec
    else:
        # Fallback
        return torch.zeros(1, 50, dtype=torch.float32, device=device)


def generate_structured_music(lyrics: str) -> str:
    """Generate structured music from lyrics."""
    print("\n" + "=" * 60)
    print("STRUCTURED MUSIC GENERATION")
    print("=" * 60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Use time-based seed for UNIQUE generation each time
    import time
    random_seed = int(time.time() * 1000) % 100000  # Time-based seed
    set_global_seed(random_seed)
    print(f"Random seed: {random_seed} (unique each time)")
    
    # Load models
    models = load_models(device)
    tokenizer = models['tokenizer']
    
    # Detect emotion (use BERT if available)
    valence, arousal = detect_emotion_from_lyrics(
        lyrics,
        bert_model=models.get('bert_va'),
        tokenizer=models.get('bert_tokenizer'),
        device=device
    )
    print(f"\nEmotion: valence={valence:.2f}, arousal={arousal:.2f}")
    
    # Create musical plan with RANDOM variation
    # Add randomness to number of sections (4-8 instead of fixed 6)
    num_sections = random.randint(4, 8)
    plan_tokens = create_musical_plan((valence, arousal), num_sections=num_sections)
    print(f"\nMusical Plan:")
    print(f"  Sections: {len([t for t in plan_tokens if 'SEC_' in t])}")
    print(f"  Chords: {len([t for t in plan_tokens if 'CHORD_' in t])}")

    
    # Convert plan to token IDs
    plan_ids = []
    for token_str in plan_tokens:
        if token_str in tokenizer.vocab:
            plan_ids.append(tokenizer.vocab[token_str])
    
    plan_tensor = torch.tensor([plan_ids], dtype=torch.long, device=device).transpose(0, 1)
    print(f"  Plan length: {len(plan_ids)} tokens")
    
    # Create control vector
    control_vec = create_control_vector(valence, arousal, models['mapper'], tokenizer)
    print(f"  Control vector: {control_vec.shape}")
    
    # Generate music with transformer
    if models['generator']:
        print("\nGenerating music tokens...")
        # IMPROVED GENERATION PARAMETERS for denser note sequences
        # - Higher max_length: Generate more tokens (more notes)
        # - Lower temperature: More focused, less random (favors common patterns)
        # - Higher top_p: Wider token selection (more note tokens considered)
        # - Higher top_k: More tokens in consideration (includes more note tokens)
        with torch.no_grad():
            # Track current section for section-aware generation
            current_section = None
            # FIX: Calculate appropriate max_length based on desired song duration
            # Original song is ~138s (2.3 min), we want similar length
            # At 70 BPM, ~2.3 min = ~138 seconds
            # With note density ~3 notes/sec, we need ~414 notes
            # With token density ~30% notes, we need ~1380 tokens total
            # But we already have plan tokens (~33), so generate ~500-600 more tokens
            desired_duration_seconds = 138  # Match original song length
            estimated_tokens_per_second = 4  # More conservative estimate
            # IMPROVED: Longer songs with better parameters
            max_length = 800  # Fixed length for consistent full songs
            print(f"  Generation max_length: {max_length} tokens (target: full song)")
            
            # Add random variation to temperature for unique generations
            # REDUCED: Lower temperature (0.85) for more stable/consonant music
            temperature = 0.85 + random.uniform(-0.03, 0.03)  # 0.82-0.88 range
            print(f"  Temperature: {temperature:.2f} (stable/consonant)")
            
            generated_seq = models['generator'].generate(
                input_ids=plan_tensor,
                controls=control_vec,
                max_length=max_length,  # FIXED: Longer generation for full songs
                temperature=temperature,  # RANDOM: Varies each time for uniqueness
                top_p=0.95,       # Wide token selection
                top_k=200,        # INCREASED: More token options for diversity
                do_sample=True,
                note_token_bias=3.5,  # INCREASED: Strongly favor note tokens over rests
                tokenizer=tokenizer  # Pass tokenizer for note token biasing
            )
        
        token_ids = generated_seq[0].cpu().tolist()
        print(f"Generated {len(token_ids)} tokens")
        
        # ============================================================================
        # CRITICAL FIX: Remove REST tokens to eliminate pauses
        # ============================================================================
        print("\n[FIX] Removing REST tokens to eliminate pauses...")
        token_ids_cleaned = []
        rest_removed = 0
        unk_removed = 0
        
        for tid in token_ids:
            token_str = tokenizer.idx_to_token.get(tid, '<UNK>')
            
            # Skip REST tokens (these cause pauses in music)
            if token_str.startswith('<REST_'):
                rest_removed += 1
                continue
            
            # Skip unknown tokens
            if token_str == '<UNK>':
                unk_removed += 1
                continue
            
            token_ids_cleaned.append(tid)
        
        print(f"  Removed {rest_removed} REST tokens (pauses)")
        if unk_removed > 0:
            print(f"  Removed {unk_removed} unknown tokens")
        print(f"  Kept {len(token_ids_cleaned)}/{len(token_ids)} tokens ({len(token_ids_cleaned)/len(token_ids)*100:.1f}%)")
        
        # Replace with cleaned tokens
        token_ids = token_ids_cleaned
        # ============================================================================
        
        # DIAGNOSTIC: Analyze generated tokens
        note_count = sum(1 for tid in token_ids if tokenizer.idx_to_token.get(tid, '').startswith('<NOTE_'))
        bar_count = sum(1 for tid in token_ids if tokenizer.idx_to_token.get(tid, '') in ['<BAR_START>', '<BAR_END>'])
        chord_count = sum(1 for tid in token_ids if tokenizer.idx_to_token.get(tid, '').startswith('<CHORD_'))
        rest_count = sum(1 for tid in token_ids if tokenizer.idx_to_token.get(tid, '').startswith('<REST_'))
        
        print(f"  Token analysis:")
        print(f"    Notes: {note_count} ({note_count/len(token_ids)*100:.1f}%)")
        print(f"    Bars: {bar_count}")
        print(f"    Chords: {chord_count}")
        print(f"    Rests: {rest_count}")
        
        # WARNING if note density is too low
        note_density = note_count / len(token_ids) if len(token_ids) > 0 else 0
        if note_density < 0.2:
            print(f"  ⚠️ WARNING: Low note density ({note_density:.1%}). Music may be sparse.")
            print(f"  💡 Attempting to improve note density...")
            
            # Try to improve note density by post-processing
            try:
                from fix_sparse_generation import improve_note_density
                original_count = note_count
                token_ids = improve_note_density(token_ids, tokenizer, target_density=0.25)
                note_count = sum(1 for tid in token_ids if tokenizer.idx_to_token.get(tid, '').startswith('<NOTE_'))
                new_density = note_count / len(token_ids) if len(token_ids) > 0 else 0
                print(f"  ✅ Improved: {original_count} → {note_count} notes ({new_density:.1%} density)")
            except Exception as e:
                print(f"  ⚠️ Could not improve density: {e}")
        
        if note_count < 50:
            print(f"  ⚠️ WARNING: Very few notes ({note_count}). Music will be very short.")
        
        # Inject track markers if missing to ensure multi-track output
        # Check if we have any track tokens
        has_track_tokens = any(
            tokenizer.idx_to_token.get(tid, '').startswith('<TRACK_') 
            for tid in token_ids
        )
        
        if not has_track_tokens:
            # Better strategy: Add track markers at the START and let them persist
            # This allows multiple tracks to play simultaneously
            enhanced_tokens = []
            
            # Find the first musical token (after KEY/TIME/TEMPO)
            first_musical_idx = 0
            for i, tid in enumerate(token_ids):
                token_str = tokenizer.idx_to_token.get(tid, '<UNK>')
                # Skip header tokens
                if token_str.startswith('<KEY_') or token_str.startswith('<TIME_') or token_str.startswith('<TEMPO_'):
                    continue
                # Found first musical content
                if token_str.startswith('<SEC_') or token_str.startswith('<BAR_') or token_str.startswith('<NOTE_'):
                    first_musical_idx = i
                    break
            
            # Insert all track markers at the start of musical content
            # This allows all tracks to be active from the beginning
            for i, tid in enumerate(token_ids):
                if i == first_musical_idx:
                    # Add all track markers at the start (they'll play simultaneously)
                    if '<TRACK_MELODY>' in tokenizer.vocab:
                        enhanced_tokens.append(tokenizer.vocab['<TRACK_MELODY>'])
                    if '<TRACK_CHORDS>' in tokenizer.vocab:
                        enhanced_tokens.append(tokenizer.vocab['<TRACK_CHORDS>'])
                    if '<TRACK_BASS>' in tokenizer.vocab:
                        enhanced_tokens.append(tokenizer.vocab['<TRACK_BASS>'])
                    if '<TRACK_DRUMS>' in tokenizer.vocab:
                        enhanced_tokens.append(tokenizer.vocab['<TRACK_DRUMS>'])
                
                enhanced_tokens.append(tid)
            
            token_ids = enhanced_tokens
            print(f"  Injected track markers at start: {len(enhanced_tokens) - len(generated_seq[0].cpu().tolist())} tokens")
        
        # Enhanced MIDI generation with multi-track support
        try:
            import pretty_midi
            
            # ============================================================================
            # GENRE-BASED MUSIC GENERATION (Using Presets)
            # ============================================================================
            print(f"\n[EMOTION-ADAPTIVE] Adjusting music based on emotion...")
            print(f"  Valence: {valence:.2f} (negative=sad, positive=happy)")
            print(f"  Arousal: {arousal:.2f} (low=calm, high=energetic)")
            
            # Get genre from emotion
            genre = get_genre_from_emotion(valence, arousal)
            preset = GENRE_PRESETS[genre]
            
            print(f"  Detected Genre: {preset['name']}")
            print(f"  Description: {preset['description']}")
            
            # Get tempo from preset range
            tempo_min, tempo_max = preset['tempo_range']
            # Use valence to adjust within range (higher valence = higher tempo)
            tempo = int(tempo_min + ((valence + 1) / 2) * (tempo_max - tempo_min))
            tempo = max(tempo_min, min(tempo_max, tempo))
            print(f"  Tempo: {tempo} BPM (range: {tempo_min}-{tempo_max})")
            
            # Get velocity from preset range
            velocity_min, velocity_max = preset['velocity_range']
            print(f"  Velocity: {velocity_min}-{velocity_max}")
            
            # DYNAMIC INSTRUMENT SELECTION from weighted pools
            # Each track randomly selects from its pool based on weights
            instruments = {}
            instrument_pools = preset['instrument_pools']
            
            print(f"  Instruments (dynamically selected):")
            for track, pool in instrument_pools.items():
                selected_id = select_instrument_from_pool(pool)
                instruments[track] = selected_id
                
                # Get instrument name for display
                instrument_names = {
                    0: "Piano", 4: "Electric Piano", 11: "Vibraphone",
                    24: "Nylon Guitar", 25: "Steel Guitar",
                    29: "Electric Guitar", 30: "Distorted Guitar", 31: "Guitar Harmonics",
                    33: "Acoustic Bass", 34: "Electric Bass", 36: "Slap Bass",
                    40: "Violin", 42: "Cello", 43: "Contrabass",
                    47: "Timpani", 48: "String Ensemble", 49: "String Ensemble 2",
                    52: "Choir", 56: "Trumpet", 60: "French Horn",
                    68: "Oboe", 73: "Flute",
                    88: "Pad", 89: "Warm Pad",
                    127: "None"
                }
                inst_name = instrument_names.get(selected_id, f"Program {selected_id}")
                
                # Show probability
                selected_weight = next(w for i, w in pool if i == selected_id)
                print(f"    {track}: {inst_name} ({selected_weight*100:.0f}% chance)")
            
            # Decode tokens to MIDI with dynamically selected instruments
            midi = tokenizer.decode_tokens_to_midi(
                tokens=token_ids,
                tempo_default=tempo,
                time_sig=(4, 4),
                track_programs=instruments
            )
            
            # Save
            output_dir = Path("demo_output")
            output_dir.mkdir(exist_ok=True)
            
            # ============================================================================
            # APPLY EMOTION-ADAPTIVE VELOCITY (Dynamics)
            # ============================================================================
            print(f"\n[EMOTION-ADAPTIVE] Applying velocity adjustments...")
            for instrument in midi.instruments:
                original_notes = len(instrument.notes)
                adjusted_notes = 0
                
                for note in instrument.notes:
                    # Map original velocity (0-127) to emotion-adaptive range
                    # Original velocity represents relative dynamics within the piece
                    normalized = note.velocity / 127.0  # 0.0 to 1.0
                    
                    # Apply emotion-adaptive range
                    new_velocity = int(velocity_min + (normalized * (velocity_max - velocity_min)))
                    new_velocity = max(1, min(127, new_velocity))  # Clamp to MIDI range
                    
                    note.velocity = new_velocity
                    adjusted_notes += 1
                
                print(f"  {instrument.name}: Adjusted {adjusted_notes}/{original_notes} notes to {velocity_min}-{velocity_max}")
            
            # ============================================================================
            # RHYTHM SMOOTHING & LEGATO (Fix for "Chaotic" Rhythm)
            # ============================================================================
            print(f"\n[RHYTHM SMOOTHING] Quantizing and smoothing notes...")
            
            # 1. QUANTIZE (Snap to grid)
            # Snap all notes to nearest 1/16th note (0.125s at 120 BPM, varies by tempo)
            # This fixes "random beats" and makes rhythm regular
            seconds_per_beat = 60.0 / tempo
            sixteenth_note = seconds_per_beat / 4.0
            
            for instrument in midi.instruments:
                # Skip drums for quantization (they need human feel)
                if instrument.is_drum:
                    continue
                    
                for note in instrument.notes:
                    # Quantize start time
                    quantized_start = round(note.start / sixteenth_note) * sixteenth_note
                    note.start = quantized_start
                    
                    # Quantize duration (minimum 1/8th note for smoothness)
                    duration = note.end - note.start
                    quantized_duration = max(sixteenth_note * 2, round(duration / sixteenth_note) * sixteenth_note)
                    note.end = note.start + quantized_duration

            # 2. FORCE LEGATO (Connect notes)
            # Extend notes to touch the next note (no gaps = smooth)
            for instrument in midi.instruments:
                if instrument.is_drum:
                    continue
                
                # Sort notes by start time
                instrument.notes.sort(key=lambda x: x.start)
                
                for i in range(len(instrument.notes) - 1):
                    current_note = instrument.notes[i]
                    next_note = instrument.notes[i+1]
                    
                    # If gap is small (< 1 beat), extend to close it
                    gap = next_note.start - current_note.end
                    if 0 < gap < seconds_per_beat:
                        current_note.end = next_note.start  # Connect perfectly
            
            # 3. REMOVE SHORT GLITCHES
            # Remove any notes shorter than 1/32 note (likely mistakes)
            min_duration = sixteenth_note / 2
            for instrument in midi.instruments:
                original_count = len(instrument.notes)
                instrument.notes = [n for n in instrument.notes if (n.end - n.start) >= min_duration]
                removed = original_count - len(instrument.notes)
                if removed > 0:
                    print(f"  {instrument.name}: Removed {removed} glitch notes")

            # ============================================================================
            # APPLY SUSTAIN FOR ROMANTIC SONGS (Enhanced)
            # ============================================================================
            if valence > 0.3 and arousal < 0.4:  # Romantic ballad
                print(f"\n[ROMANTIC ENHANCEMENT] Adding extra sustain for lush sound...")
                for instrument in midi.instruments:
                    if not instrument.is_drum:
                        for note in instrument.notes:
                            # Extend note duration by 20% for lush feel
                            original_duration = note.end - note.start
                            note.end = note.start + (original_duration * 1.20)

            
            safe_name = ''.join(c if c.isalnum() else '_' for c in lyrics[:30])
            output_path = output_dir / f"{safe_name}_structured.mid"
            
            midi.write(str(output_path))
            
            # Count tracks
            track_count = len(midi.instruments)
            track_names = [inst.name for inst in midi.instruments]
            
            print(f"\n[SUCCESS] Enhanced structured music saved to: {output_path}")
            print(f"  Total tokens: {len(token_ids)}")
            print(f"  Tracks: {track_count} ({', '.join(track_names)})")
            print(f"  Features: multi-track, chords, tempo, sections")
            
            return str(output_path)
            
        except Exception as e:
            print(f"Error in MIDI generation: {e}")
            import traceback
            traceback.print_exc()
            return None
    else:
        print("[ERROR] Generator not available")
        return None


def create_enhanced_midi_from_tokens(token_ids, tokenizer, valence, arousal):
    """Create MIDI with variation in chords, tempo, and dynamics."""
    import pretty_midi
    import numpy as np
    
    midi = pretty_midi.PrettyMIDI()
    
    # Create multiple tracks for variety
    melody_track = pretty_midi.Instrument(program=0, is_drum=False)  # Piano
    harmony_track = pretty_midi.Instrument(program=1, is_drum=False)  # Acoustic piano
    
    current_time = 0.0
    current_chord = None
    current_section = 'VERSE'
    current_tempo = 120  # Default tempo
    bar_count = 0
    tempo_changes = []  # Track tempo changes
    
    # Parse tokens and create more interesting music
    i = 0
    while i < len(token_ids):
        token = tokenizer.idx_to_token.get(token_ids[i], '<UNK>')
        
        # Handle TEMPO tokens
        if token.startswith('<TEMPO_'):
            # Extract tempo value
            tempo_str = token.replace('<TEMPO_', '').replace('>', '')
            try:
                current_tempo = int(tempo_str)
                tempo_changes.append((current_time, current_tempo))
            except:
                pass
        
        # Handle KEY tokens (store for reference)
        elif token.startswith('<KEY_'):
            pass  # Store key if needed
        
        # Handle different token types
        elif token.startswith('<SEC_'):
            section_name = token.replace('<SEC_', '').replace('>', '')
            current_section = section_name
            # Section changes affect dynamics
            bar_count = 0
            
        elif token.startswith('<CHORD_'):
            chord_name = token.replace('<', '').replace('>', '')
            current_chord = chord_name
            
        elif token.startswith('<BAR_START>'):
            bar_count += 1
            
        elif token.startswith('<NOTE_'):
            # Extract pitch
            parts = token.split('_')
            if len(parts) >= 2:
                try:
                    pitch = int(parts[1].split('_')[0])
                    
                    # Calculate velocity based on section and dynamics
                    if current_section == 'CHORUS':
                        base_velocity = 95
                    elif current_section == 'VERSE':
                        base_velocity = 75
                    else:
                        base_velocity = 70
                    
                    velocity = int(base_velocity + arousal * 20 + random.uniform(-5, 5))
                    velocity = max(30, min(127, velocity))
                    
                    # Duration varies based on position in bar
                    duration = 0.5
                    if bar_count % 4 == 0:
                        duration = 1.0  # Strong beats
                    elif bar_count % 4 == 2:
                        duration = 0.75
                    
                    # Add melody note
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=pitch,
                        start=current_time,
                        end=current_time + duration
                    )
                    melody_track.notes.append(note)
                    
                    # Add chord harmony (but vary it based on section)
                    if current_chord:
                        chord_pitches = chord_to_notes_enhanced(current_chord)
                        
                        # Vary chord voicing
                        if bar_count % 2 == 0:
                            # Use full chord every other bar
                            for cp in chord_pitches:
                                if cp != pitch:  # Avoid duplicate
                                    harmony_note = pretty_midi.Note(
                                        velocity=velocity - 20,  # Softer harmony
                                        pitch=cp,
                                        start=current_time,
                                        end=current_time + duration
                                    )
                                    harmony_track.notes.append(harmony_note)
                        else:
                            # Just bass note
                            if chord_pitches:
                                bass_note = pretty_midi.Note(
                                    velocity=velocity - 10,
                                    pitch=chord_pitches[0] - 12,  # Octave lower
                                    start=current_time,
                                    end=current_time + duration
                                )
                                harmony_track.notes.append(bass_note)
                    
                    current_time += duration
                    
                except (ValueError, IndexError):
                    pass
        i += 1
    
    # Add tracks
    if melody_track.notes:
        midi.instruments.append(melody_track)
    if harmony_track.notes:
        midi.instruments.append(harmony_track)
    
    # Apply tempo changes if any were found
    if tempo_changes:
        # Sort by time
        tempo_changes = sorted(tempo_changes, key=lambda x: x[0])
        # Set tempo changes in MIDI
        for time, tempo in tempo_changes:
            # Use midi's built-in method if available
            pass
        
        # Manually set tempo using tick scales
        if not hasattr(midi, '_tick_scales') or len(midi._tick_scales) == 0:
            # Set initial tempo
            initial_tempo = tempo_changes[0][1]
            midi._tick_scales = [(0, 60.0 / initial_tempo)]
            midi._tempo_changes = np.array([[0, initial_tempo]])
            
            # Add additional tempo changes
            if len(tempo_changes) > 1:
                for i, (time, tempo) in enumerate(tempo_changes[1:], 1):
                    tick_scale = 60.0 / tempo
                    midi._tick_scales.append((int(time * 1000), tick_scale))  # Convert time to ticks
                    midi._tempo_changes = np.vstack([midi._tempo_changes, [int(time * 1000), tempo]])
    else:
        # No tempo tokens found, set default based on emotion
        base_tempo = int(100 + valence * 30 + arousal * 20)
        if not hasattr(midi, '_tick_scales') or len(midi._tick_scales) == 0:
            midi._tick_scales = [(0, 60.0 / base_tempo)]
            midi._tempo_changes = np.array([[0, base_tempo]])
    
    return midi


def chord_to_notes_enhanced(chord_name):
    """Convert chord name to MIDI pitches with variations."""
    # Parse chord
    parts = chord_name.replace('CHORD_', '').split('_')
    if len(parts) < 2:
        return [60, 64, 67]  # Default: C major
    
    root_name = parts[0]
    chord_type = parts[1] if len(parts) > 1 else 'MAJ'
    
    # Map note names
    note_map = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
                'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}
    
    root_pc = note_map.get(root_name, 0)
    
    # Generate chord intervals
    if 'MAJ' in chord_type:
        intervals = [0, 4, 7]
    elif 'MIN' in chord_type:
        intervals = [0, 3, 7]
    elif '7' in chord_type:
        intervals = [0, 4, 7, 10]
    else:
        intervals = [0, 4, 7]
    
    # Convert to MIDI pitches (in middle octave)
    base_octave = 4
    pitches = [(root_pc + iv) % 12 + 12 * base_octave for iv in intervals]
    
    return pitches


def add_tempo_variation(midi, valence, arousal):
    """Add tempo variation throughout the song."""
    base_tempo = 100 + int(valence * 30 + arousal * 20)
    
    # Clear existing tempo changes
    midi._tick_scales = []
    midi._tempo_changes = []
    
    # Set base tempo
    midi.get_tempo_changes()
    
    # Add tempo changes for variation
    duration = midi.get_end_time()
    if duration > 20:
        # Add multiple tempo changes
        times, tempos = [], []
        times.append(0.0)
        tempos.append(base_tempo)
        
        if duration > 10:
            times.append(duration / 3)
            tempos.append(base_tempo + 8)  # Slightly faster
            
            times.append(duration * 2 / 3)
            tempos.append(base_tempo - 5)  # Slightly slower


def main():
    """Main function."""
    # Read lyrics
    lyrics_file = Path("lyrics_input.txt")
    if not lyrics_file.exists():
        print("ERROR: lyrics_input.txt not found!")
        return
    
    with open(lyrics_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
        lyrics = '\n'.join(lines)
    
    if not lyrics:
        print("ERROR: No lyrics found!")
        return
    
    print(f"Lyrics: {lyrics[:100]}...")
    
    # Generate structured music
    output_path = generate_structured_music(lyrics)
    
    if output_path:
        print("\n" + "=" * 60)
        print("MUSIC GENERATED SUCCESSFULLY")
        print("=" * 60)
        print(f"Output: {output_path}")
        print("\nThis music now includes:")
        print("  - Chord progressions")
        print("  - Song sections (verse, chorus, bridge)")
        print("  - Musical flow and structure")
        print("  - Better harmonic coherence")
    else:
        print("\nFailed to generate music.")


if __name__ == "__main__":
    main()

