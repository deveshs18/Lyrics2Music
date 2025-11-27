#!/usr/bin/env python3
"""
Train structured music generation model with chord and section prediction.
Finetunes the pre-trained model with chord/section losses.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import wandb
import os
from datetime import datetime

# Add src to path
import sys
sys.path.append('src')

from common.seed import set_global_seed
from gen.structured_model import StructuredMusicTransformer
import yaml


def load_config():
    """Load config from YAML."""
    with open('configs/train_gen_stage1.yaml', 'r') as f:
        return yaml.safe_load(f)


class StructuredMusicDataset(Dataset):
    """Dataset for structured music generation with chords/sections."""
    
    def __init__(self, data_file: Path, max_length: int = 512):
        """Initialize dataset."""
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        self.max_length = max_length
        
        # Load tokenizer once (not per item) for label extraction
        from tokenization.structured_remi import StructuredREMITokenizer
        self.tokenizer = StructuredREMITokenizer(vocab_size=600)
        
        # Section mapping (constant)
        self.section_map = {
            '<SEC_INTRO>': 0, '<SEC_VERSE>': 1, '<SEC_CHORUS>': 2,
            '<SEC_BRIDGE>': 3, '<SEC_OUTRO>': 4, '<SEC_PRE_CHORUS>': 5,
            '<SEC_POST_CHORUS>': 6, '<SEC_INSTRUMENTAL>': 7
        }
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Get tokens and controls
        tokens = item['tokens'][:self.max_length]
        controls = item.get('controls', {
            'key_mode': 0,
            'tempo_bin': 3,
            'note_density': 2,
            'energy_level': 2,
            'instrument_palette': 0
        })
        
        # Extract chord and section labels for multitask loss
        # These will be used for weighted loss: melody + 0.3*chord + 0.2*section + 0.1*bar
        chord_labels = self._extract_chord_labels(tokens)
        section_labels = self._extract_section_labels(tokens)
        bar_labels = self._extract_bar_labels(tokens)
        
        # Pad if needed
        if len(tokens) < self.max_length:
            pad_len = self.max_length - len(tokens)
            tokens = tokens + [0] * pad_len
            chord_labels = chord_labels + [-100] * pad_len
            section_labels = section_labels + [-100] * pad_len
            bar_labels = bar_labels + [-100] * pad_len
        
        # Convert to tensors
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        chord_labels_tensor = torch.tensor(chord_labels[1:], dtype=torch.long)
        section_labels_tensor = torch.tensor(section_labels[1:], dtype=torch.long)
        bar_labels_tensor = torch.tensor(bar_labels[1:], dtype=torch.long)
        
        # Control vector (50-dim)
        control_vec = self._controls_to_vector(controls)
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'controls': control_vec,
            'chord_labels': chord_labels_tensor,
            'section_labels': section_labels_tensor,
            'bar_labels': bar_labels_tensor
        }
    
    def _extract_chord_labels(self, tokens):
        """Extract chord labels from token sequence."""
        chord_labels = []
        current_chord = 0  # Default chord class
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str.startswith('<CHORD_'):
                # Extract chord class (simplified: map to 0-47 for 48 chord classes)
                # In practice, you'd parse the chord name and map to proper class
                current_chord = (current_chord + 1) % 48
            chord_labels.append(current_chord)
        
        return chord_labels
    
    def _extract_section_labels(self, tokens):
        """Extract section labels from token sequence."""
        section_labels = []
        current_section = 0  # Default section (VERSE)
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str.startswith('<SEC_'):
                current_section = self.section_map.get(token_str, 1)  # Default to VERSE
            section_labels.append(current_section)
        
        return section_labels
    
    def _extract_bar_labels(self, tokens):
        """Extract bar boundary labels from token sequence."""
        bar_labels = []
        in_bar = 0  # 0 = not in bar, 1 = in bar
        
        for token_id in tokens:
            token_str = self.tokenizer.idx_to_token.get(token_id, '<UNK>')
            if token_str == '<BAR_START>':
                in_bar = 1
            elif token_str == '<BAR_END>':
                in_bar = 0
            bar_labels.append(in_bar)
        
        return bar_labels
    
    def _controls_to_vector(self, controls: dict) -> torch.Tensor:
        """Convert controls dict to 50-dim vector."""
        vec = torch.zeros(50, dtype=torch.float32)
        
        # Map key_mode (0-23)
        key_mode = controls.get('key_mode', 0)
        if 0 <= key_mode < 24:
            vec[key_mode] = 1.0
        
        # Map tempo_bin (0-7)
        tempo_bin = controls.get('tempo_bin', 3)
        if 0 <= tempo_bin < 8:
            vec[24 + tempo_bin] = 1.0
        
        # Map energy_level (0-3)
        energy_level = controls.get('energy_level', 2)
        if 0 <= energy_level < 4:
            vec[32 + energy_level] = 1.0
        
        # Map note_density (0-4)
        note_density = controls.get('note_density', 2)
        if 0 <= note_density < 5:
            vec[36 + note_density] = 1.0
        
        return vec


def load_model(checkpoint_path: Path, device: torch.device):
    """Load model from checkpoint."""
    model = StructuredMusicTransformer(
        vocab_size=600,
        d_model=512,
        n_heads=8,
        n_layers=8,
        d_ff=2048,
        control_dim=50
    )
    
    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        print("No checkpoint found, starting from scratch")
    
    model.to(device)
    return model


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch, config):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device).transpose(0, 1)  # (seq_len, batch)
        labels = batch['labels'].to(device).transpose(0, 1)
        controls = batch['controls'].to(device).unsqueeze(0)  # (1, batch, 50)
        
        # Extract auxiliary labels for multitask loss (if available)
        chord_labels = batch.get('chord_labels', None)
        section_labels = batch.get('section_labels', None)
        bar_labels = batch.get('bar_labels', None)
        
        if chord_labels is not None:
            chord_labels = chord_labels.to(device).transpose(0, 1)
        if section_labels is not None:
            section_labels = section_labels.to(device).transpose(0, 1)
        if bar_labels is not None:
            bar_labels = bar_labels.to(device).transpose(0, 1)
        
        # Forward pass with multitask labels
        outputs = model(
            input_ids=input_ids,
            labels=labels,
            controls=controls,
            chord_labels=chord_labels,
            section_labels=section_labels,
            bar_labels=bar_labels
        )
        
        loss = outputs['loss']
        
        # Log auxiliary losses if available
        if outputs.get('aux_loss') and config['logging'].get('wandb_project'):
            aux = outputs['aux_loss']
            if aux.get('chord_loss') is not None:
                wandb.log({'chord_loss': aux['chord_loss']}, commit=False)
            if aux.get('section_loss') is not None:
                wandb.log({'section_loss': aux['section_loss']}, commit=False)
            if aux.get('bar_loss') is not None:
                wandb.log({'bar_loss': aux['bar_loss']}, commit=False)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['training'].get('max_grad_norm', 1.0))
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        
        # Update progress
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Log to wandb
        if config['logging'].get('wandb_project'):
            wandb.log({
                'train_loss': loss.item(),
                'learning_rate': scheduler.get_last_lr()[0],
                'epoch': epoch,
                'step': epoch * len(dataloader) + batch_idx
            })
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def validate(model, dataloader, device, epoch):
    """Validate model."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Validation"):
            input_ids = batch['input_ids'].to(device).transpose(0, 1)
            labels = batch['labels'].to(device).transpose(0, 1)
            controls = batch['controls'].to(device).unsqueeze(0)
            
            outputs = model(
                input_ids=input_ids,
                labels=labels,
                controls=controls
            )
            
            total_loss += outputs['loss'].item()
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def main():
    """Main training function."""
    print("=" * 70)
    print("STRUCTURED MUSIC GENERATION TRAINING")
    print("=" * 70)
    
    # Load config
    config = load_config()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    set_global_seed(42)
    
    # Load datasets (COMBINED classical + pop dataset)
    # Try combined dataset first, fall back to structured_gen if not found
    if Path("runs/combined_classical_pop/train_data.json").exists():
        train_file = Path("runs/combined_classical_pop/train_data.json")
        val_file = Path("runs/combined_classical_pop/val_data.json")
        print(f"\nLoading COMBINED (Classical + Pop) dataset...")
    elif Path("runs/structured_gen/train_data.json").exists():
        train_file = Path("runs/structured_gen/train_data.json")
        val_file = Path("runs/structured_gen/val_data.json")
        print(f"\nLoading structured_gen dataset...")
    else:
        print("ERROR: No training data found!")
        print("Please run one of:")
        print("  1. python scripts/combine_classical_pop.py  (recommended)")
        print("  2. python scripts/prepare_lakh_training_data.py")
        return
    train_dataset = StructuredMusicDataset(train_file, max_length=512)
    val_dataset = StructuredMusicDataset(val_file, max_length=512)
    
    print(f"  Training examples: {len(train_dataset)}")
    print(f"  Validation examples: {len(val_dataset)}")
    print(f"  Total examples: {len(train_dataset) + len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0,
        persistent_workers=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Load model
    checkpoint_path = Path("outputs/gen_stage1/best_model.pt")
    model = load_model(checkpoint_path, device)
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        betas=config['optimizer']['betas'],
        eps=1e-8,
        weight_decay=config['training'].get('weight_decay', 0.01)
    )
    
    # Scheduler
    total_steps = config['training']['num_epochs'] * len(train_loader)
    warmup_steps = config['training'].get('warmup_steps', 1000)
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Initialize wandb
    if config['logging'].get('wandb_project'):
        wandb.init(
            project=config['logging']['wandb_project'],
            config=config,
            name=f"structured_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    
    # Training loop
    best_val_loss = float('inf')
    
    output_dir = Path("outputs/structured_gen")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStarting training...")
    print(f"  Epochs: {config['training']['num_epochs']}")
    print(f"  Batch size: {config['training']['batch_size']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Output: {output_dir}")
    
    for epoch in range(config['training']['num_epochs']):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch, config)
        
        # Validate
        val_loss = validate(model, val_loader, device, epoch)
        
        print(f"\nEpoch {epoch+1}/{config['training']['num_epochs']}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = output_dir / "best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'config': config
            }, checkpoint_path)
            print(f"  [SAVED] Best model: {checkpoint_path}")
        
        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': val_loss,
            'config': config
        }, output_dir / "latest_model.pt")
        
        if config['logging'].get('wandb_project'):
            wandb.log({
                'epoch': epoch,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss
            })
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()

