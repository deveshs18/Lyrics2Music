"""
Bar-aligned dataset for training with curriculum phases.
"""

import torch
from torch.utils.data import Dataset
import json
from pathlib import Path
from typing import Dict, List, Optional
import random
import sys
sys.path.append('src')

from tokenization.structured_remi import StructuredREMITokenizer


class CurriculumMusicDataset(Dataset):
    """
    Dataset with bar-aligned packing and curriculum phase support.
    """
    
    def __init__(
        self,
        data_file: Path,
        tokenizer: StructuredREMITokenizer,
        max_length: int = 512,
        phase_config: Optional[Dict] = None,
        label_smoothing: float = 0.0,
        token_dropout: float = 0.0
    ):
        """
        Initialize curriculum dataset.
        
        Args:
            data_file: Path to JSON data file
            tokenizer: Structured REMI tokenizer
            max_length: Maximum sequence length for this phase
            phase_config: Phase configuration (what features to enable)
            label_smoothing: Label smoothing factor (0.05 recommended)
            token_dropout: Token dropout rate for NOTE/DUR tokens (0.01-0.02)
        """
        with open(data_file, 'r') as f:
            self.raw_data = json.load(f)
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.phase_config = phase_config or {}
        self.label_smoothing = label_smoothing
        self.token_dropout = token_dropout
        
        # Filter data based on phase requirements
        self.data = self._filter_by_phase(self.raw_data)
        
        # Section mapping
        self.section_map = {
            '<SEC_INTRO>': 0, '<SEC_VERSE>': 1, '<SEC_CHORUS>': 2,
            '<SEC_BRIDGE>': 3, '<SEC_OUTRO>': 4, '<SEC_PRE_CHORUS>': 5,
            '<SEC_POST_CHORUS>': 6, '<SEC_INSTRUMENTAL>': 7
        }
        
        # Build chord mapping (48 chords: 12 roots × 4 types)
        # Map CHORD tokens to class indices (0-47)
        self.chord_map = {}
        chord_types = ['_MAJ', '_MIN', '_MAJ7', '_MIN7', '_DOM7', '_DIM']
        keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        chord_idx = 0
        for key_name in keys:
            for ctype in chord_types[:4]:  # Only first 4 types for 48 total (12×4)
                chord_token = f'<CHORD_{key_name}{ctype}>'
                self.chord_map[chord_token] = chord_idx
                chord_idx += 1
    
    def _filter_by_phase(self, data: List[Dict]) -> List[Dict]:
        """
        Filter data based on phase requirements.
        
        IMPORTANT: We don't filter out data with sections/drums in early phases.
        Instead, we allow all data but just don't use section/drum labels during training.
        This is more lenient and ensures we have enough training data.
        """
        # For now, don't filter - use all data in all phases
        # The phase config controls what features are used during training, not what data is allowed
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item['tokens']
        
        # Bar-aligned truncation (already done in data prep, but ensure)
        if len(tokens) > self.max_length:
            # Truncate at bar boundary
            tokens = self._truncate_at_bar(tokens, self.max_length)
        
        # Apply token dropout (NOTE/DUR only)
        if self.token_dropout > 0:
            tokens = self._apply_token_dropout(tokens)
        
        # Extract labels (only use them if phase config enables them)
        chord_labels = self._extract_chord_labels(tokens) if self.phase_config.get('enable_chords', True) else None
        section_labels = self._extract_section_labels(tokens) if self.phase_config.get('enable_sections', False) else None
        bar_labels = self._extract_bar_labels(tokens)  # Always extract, but not used in loss per spec
        
        # Pad if needed
        if len(tokens) < self.max_length:
            pad_len = self.max_length - len(tokens)
            pad_token_id = self.tokenizer.vocab.get('<PAD>', 0)
            tokens = tokens + [pad_token_id] * pad_len
            if chord_labels is not None:
                chord_labels = chord_labels + [-100] * pad_len
            if section_labels is not None:
                section_labels = section_labels + [-100] * pad_len
            if bar_labels is not None:
                bar_labels = bar_labels + [-100] * pad_len
        
        # Convert to tensors
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        chord_labels_tensor = torch.tensor(chord_labels[1:], dtype=torch.long) if chord_labels is not None else torch.zeros(len(tokens)-1, dtype=torch.long)
        section_labels_tensor = torch.tensor(section_labels[1:], dtype=torch.long) if section_labels is not None else torch.zeros(len(tokens)-1, dtype=torch.long)
        bar_labels_tensor = torch.tensor(bar_labels[1:], dtype=torch.long) if bar_labels is not None else torch.zeros(len(tokens)-1, dtype=torch.long)
        
        # Control vector
        controls = item.get('controls', {})
        control_vec = self._controls_to_vector(controls)
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'controls': control_vec,
            'chord_labels': chord_labels_tensor,
            'section_labels': section_labels_tensor,
            'bar_labels': bar_labels_tensor
        }
    
    def _truncate_at_bar(self, tokens: List[int], max_length: int) -> List[int]:
        """Truncate at bar boundary."""
        result = []
        in_bar = False
        current_bar = []
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            
            if token_str == '<BAR_START>':
                if current_bar and len(result) + len(current_bar) <= max_length:
                    result.extend(current_bar)
                current_bar = [token_id]
                in_bar = True
            elif token_str == '<BAR_END>':
                current_bar.append(token_id)
                in_bar = False
                if len(result) + len(current_bar) <= max_length:
                    result.extend(current_bar)
                    current_bar = []
                else:
                    break
            elif in_bar:
                current_bar.append(token_id)
            else:
                if len(result) + 1 <= max_length:
                    result.append(token_id)
                else:
                    break
        
        return result
    
    def _apply_token_dropout(self, tokens: List[int]) -> List[int]:
        """Apply token dropout to NOTE and DUR tokens only."""
        result = []
        mask_token_id = self.tokenizer.vocab.get('<MASK>', 1)
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            
            if (token_str.startswith('<NOTE_') or token_str.startswith('<DUR_')) and random.random() < self.token_dropout:
                result.append(mask_token_id)
            else:
                result.append(token_id)
        
        return result
    
    def _extract_chord_labels(self, tokens: List[int]) -> List[int]:
        """Extract chord labels (0-47 for 48 chord classes)."""
        labels = []
        current_chord = 0  # Default to class 0
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str.startswith('<CHORD_'):
                # Map chord token to class index (0-47)
                current_chord = self.chord_map.get(token_str, 0)
            labels.append(current_chord)
        
        return labels
    
    def _extract_section_labels(self, tokens: List[int]) -> List[int]:
        """Extract section labels."""
        labels = []
        current_section = 1  # Default VERSE
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str.startswith('<SEC_'):
                current_section = self.section_map.get(token_str, 1)
            labels.append(current_section)
        
        return labels
    
    def _extract_bar_labels(self, tokens: List[int]) -> List[int]:
        """Extract bar boundary labels."""
        labels = []
        in_bar = 0
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str == '<BAR_START>':
                in_bar = 1
            elif token_str == '<BAR_END>':
                in_bar = 0
            labels.append(in_bar)
        
        return labels
    
    def _controls_to_vector(self, controls: Dict) -> torch.Tensor:
        """Convert controls to 50-dim vector."""
        vec = torch.zeros(50, dtype=torch.float32)
        
        key_mode = controls.get('key_mode', 0)
        if 0 <= key_mode < 24:
            vec[key_mode] = 1.0
        
        tempo_bin = controls.get('tempo_bin', 3)
        if 0 <= tempo_bin < 8:
            vec[24 + tempo_bin] = 1.0
        
        energy_level = controls.get('energy_level', 2)
        if 0 <= energy_level < 4:
            vec[32 + energy_level] = 1.0
        
        note_density = controls.get('note_density', 2)
        if 0 <= note_density < 5:
            vec[36 + note_density] = 1.0
        
        return vec

