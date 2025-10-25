#!/usr/bin/env python3
"""Train VA-to-controls mapper on real EMOPIA data."""

import sys
import os
import yaml
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# Add src to path
sys.path.append('src')

from common.seed import set_global_seed
from mapper.mapper_model import VAControlMapper

class RealMapperDataset(Dataset):
    """Dataset for real VA-to-controls mapping."""
    
    def __init__(self, data_file):
        # Load parquet file
        self.df = pd.read_parquet(data_file)
        print(f"Loaded {len(self.df)} samples from {data_file}")
        
        # Print statistics
        print(f"Valence range: {self.df['valence'].min():.3f} to {self.df['valence'].max():.3f}")
        print(f"Arousal range: {self.df['arousal'].min():.3f} to {self.df['arousal'].max():.3f}")
        print(f"Quadrant distribution:")
        print(self.df['quadrant'].value_counts().sort_index())
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Input: valence and arousal
        va_input = torch.tensor([row['valence'], row['arousal']], dtype=torch.float32)
        
        # Targets: control bins
        targets = {
            'tempo_bin': torch.tensor(row['tempo_bin'], dtype=torch.long),
            'key_mode': torch.tensor(row['key_mode_idx'], dtype=torch.long),
            'density_bin': torch.tensor(row['density_bin'], dtype=torch.long),
            'velocity_bin': torch.tensor(row['velocity_bin'], dtype=torch.long)
        }
        
        return va_input, targets

def train_epoch(model, dataloader, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for va_input, targets in progress_bar:
        optimizer.zero_grad()
        
        va_input = va_input.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        
        # Forward pass
        outputs = model(va_input)
        
        # Calculate loss for each control
        loss = 0
        for control_name, output in outputs.items():
            target = targets[control_name]
            loss += nn.CrossEntropyLoss()(output, target)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    all_predictions = {}
    all_targets = {}
    
    # Initialize prediction and target lists
    for control_name in ['tempo_bin', 'key_mode', 'density_bin', 'velocity_bin']:
        all_predictions[control_name] = []
        all_targets[control_name] = []
    
    with torch.no_grad():
        for va_input, targets in tqdm(dataloader, desc="Evaluating"):
            va_input = va_input.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            
            # Forward pass
            outputs = model(va_input)
            
            # Calculate loss
            loss = 0
            for control_name, output in outputs.items():
                target = targets[control_name]
                loss += nn.CrossEntropyLoss()(output, target)
            total_loss += loss.item()
            
            # Store predictions and targets
            for control_name, output in outputs.items():
                predictions = torch.argmax(output, dim=1)
                all_predictions[control_name].extend(predictions.cpu().numpy())
                all_targets[control_name].extend(targets[control_name].cpu().numpy())
    
    # Calculate metrics
    metrics = {'loss': total_loss / len(dataloader)}
    
    for control_name in ['tempo_bin', 'key_mode', 'density_bin', 'velocity_bin']:
        pred = np.array(all_predictions[control_name])
        true = np.array(all_targets[control_name])
        accuracy = accuracy_score(true, pred)
        metrics[f'{control_name}_accuracy'] = accuracy
    
    return metrics

def main():
    """Main training function."""
    # Load config
    with open('cfg/train_mapper_real.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed
    set_global_seed(config['seed'])
    
    # Setup logging
    log_dir = Path(config['output']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, config['logging']['log_level']),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    # Load dataset
    dataset = RealMapperDataset(config['data']['train_file'])
    
    # Split dataset
    val_size = int(len(dataset) * config['data']['val_split'])
    test_size = int(len(dataset) * config['data']['test_split'])
    train_size = len(dataset) - val_size - test_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(config['seed'])
    )
    
    logging.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    model = VAControlMapper(
        input_dim=config['model']['input_dim'],
        hidden_dims=config['model']['hidden_dims'],
        output_dims=config['model']['output_dims'],
        dropout=config['model']['dropout']
    ).to(device)
    
    # Setup optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        betas=config['optimizer']['betas'],
        eps=config['optimizer']['eps']
    )
    
    # Setup scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['num_epochs'],
        eta_min=config['training']['learning_rate'] * 0.01
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    model_dir = Path(config['output']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(config['training']['num_epochs']):
        logging.info(f"Starting epoch {epoch + 1}/{config['training']['num_epochs']}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch + 1)
        logging.info(f"Train loss: {train_loss:.4f}")
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device)
        logging.info(f"Val metrics: {val_metrics}")
        
        # Check for improvement
        if val_metrics['loss'] < best_val_loss - config['validation']['early_stopping_threshold']:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            
            # Save best model
            if config['output']['save_best_model']:
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'val_metrics': val_metrics,
                    'config': config
                }, model_dir / 'best_model.pt')
                logging.info("Saved best model")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['validation']['early_stopping_patience']:
            logging.info(f"Early stopping at epoch {epoch + 1}")
            break
        
        # Save last model
        if config['output']['save_last_model']:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'val_metrics': val_metrics,
                'config': config
            }, model_dir / 'last_model.pt')
        
        # Update scheduler
        scheduler.step()
    
    # Final evaluation on test set
    logging.info("Evaluating on test set...")
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=0
    )
    test_metrics = evaluate(model, test_loader, device)
    logging.info(f"Test metrics: {test_metrics}")
    
    logging.info("Training completed!")
    logging.info(f"Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()

