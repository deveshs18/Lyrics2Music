"""
Training script for VA-to-controls mapper.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import yaml
import wandb
from tqdm import tqdm
import logging
from typing import Dict, Any, List, Tuple
import argparse
import json

from src.common.seed import set_global_seed
from src.common.utils import setup_logging, load_config, ensure_dir, save_json
from src.mapper.mapper_model import VAControlMapper, create_mock_va_data, compute_control_loss


class VAControlDataset(Dataset):
    """
    Dataset for VA-to-controls mapping.
    """
    
    def __init__(self, data: List[Tuple[float, float, Dict[str, Any]]]):
        """
        Initialize dataset.
        
        Args:
            data: List of (valence, arousal, controls) tuples
        """
        self.data = data
        
        # Create control mappings
        self.key_mode_map = {
            'C_MAJOR': 0, 'C#_MAJOR': 1, 'D_MAJOR': 2, 'D#_MAJOR': 3, 'E_MAJOR': 4, 'F_MAJOR': 5,
            'F#_MAJOR': 6, 'G_MAJOR': 7, 'G#_MAJOR': 8, 'A_MAJOR': 9, 'A#_MAJOR': 10, 'B_MAJOR': 11,
            'C_MINOR': 12, 'C#_MINOR': 13, 'D_MINOR': 14, 'D#_MINOR': 15, 'E_MINOR': 16, 'F_MINOR': 17,
            'F#_MINOR': 18, 'G_MINOR': 19, 'G#_MINOR': 20, 'A_MINOR': 21, 'A#_MINOR': 22, 'B_MINOR': 23
        }
        
        self.tempo_map = {60: 0, 80: 1, 100: 2, 120: 3, 140: 4, 160: 5, 180: 6, 200: 7}
        self.density_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        self.energy_map = {1: 0, 2: 1, 3: 2, 4: 3}
        self.instrument_map = {'PIANO': 0, 'STRINGS': 1, 'BRASS': 2, 'WOODWIND': 3, 'PERCUSSION': 4, 'SYNTH': 5}
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with input and target tensors
        """
        valence, arousal, controls = self.data[idx]
        
        # Input: VA values
        va_input = torch.tensor([valence, arousal], dtype=torch.float32)
        
        # Targets: control indices
        targets = {}
        targets['key_mode'] = torch.tensor(self.key_mode_map[controls['key_mode']], dtype=torch.long)
        targets['tempo_bin'] = torch.tensor(self.tempo_map[controls['tempo']], dtype=torch.long)
        targets['note_density'] = torch.tensor(self.density_map[controls['note_density']], dtype=torch.long)
        targets['energy_level'] = torch.tensor(self.energy_map[controls['energy_level']], dtype=torch.long)
        targets['instrument_palette'] = torch.tensor(self.instrument_map[controls['instrument_palette']], dtype=torch.long)
        
        return {
            'va_input': va_input,
            'targets': targets
        }


class VAControlTrainer:
    """
    Trainer for VA-to-controls mapper.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seed
        set_global_seed(42)
        
        # Setup logging
        self.logger = setup_logging(
            log_level=config.get('logging', {}).get('level', 'INFO')
        )
        
        # Initialize model
        self.model = VAControlMapper(
            input_dim=config['model']['input_dim'],
            hidden_dims=config['model']['hidden_dims'],
            output_dims=config['model']['output_dims'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation']
        ).to(self.device)
        
        # Load or create data
        self.data = self._load_data()
        
        # Split data
        self.train_data, self.val_data, self.test_data = self._split_data()
        
        # Create datasets
        self.train_dataset = VAControlDataset(self.train_data)
        self.val_dataset = VAControlDataset(self.val_data)
        self.test_dataset = VAControlDataset(self.test_data)
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Initialize optimizer
        learning_rate = float(config['training']['learning_rate'])
        weight_decay = float(config['training']['weight_decay'])
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['num_epochs']
        )
        
        # Initialize wandb (disabled for now)
        # if config.get('logging', {}).get('wandb_project'):
        #     wandb.init(
        #         project=config['logging']['wandb_project'],
        #         config=config,
        #         name=f"mapper_{config['training']['num_epochs']}epochs"
        #     )
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.epoch = 0
        
    def _load_data(self) -> List[Tuple[float, float, Dict[str, Any]]]:
        """
        Load training data.
        
        Returns:
            List of (valence, arousal, controls) tuples
        """
        data_path = Path(self.config['data']['dataset_path'])
        
        if data_path.exists():
            # Load existing data
            with open(data_path, 'r') as f:
                data = json.load(f)
            return [(item['valence'], item['arousal'], item['controls']) for item in data]
        else:
            # Create mock data
            self.logger.info("Creating mock data...")
            return create_mock_va_data(num_samples=1000)
    
    def _split_data(self) -> Tuple[List, List, List]:
        """
        Split data into train/val/test sets.
        
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        np.random.seed(42)
        indices = np.random.permutation(len(self.data))
        
        train_size = int(len(self.data) * self.config['data']['train_split'])
        val_size = int(len(self.data) * self.config['data']['val_split'])
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        train_data = [self.data[i] for i in train_indices]
        val_data = [self.data[i] for i in val_indices]
        test_data = [self.data[i] for i in test_indices]
        
        return train_data, val_data, test_data
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch in progress_bar:
            # Move batch to device
            va_input = batch['va_input'].to(self.device)
            targets = {k: v.to(self.device) for k, v in batch['targets'].items()}
            
            # Forward pass
            predictions = self.model(va_input)
            
            # Compute loss
            loss = compute_control_loss(predictions, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
            
            # Log training metrics
            if num_batches % self.config['logging']['log_interval'] == 0:
                self.logger.info(
                    f"Epoch {self.epoch}, Batch {num_batches}, Loss: {loss.item():.4f}"
                )
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate_epoch(self) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                va_input = batch['va_input'].to(self.device)
                targets = {k: v.to(self.device) for k, v in batch['targets'].items()}
                
                # Forward pass
                predictions = self.model(va_input)
                
                # Compute loss
                loss = compute_control_loss(predictions, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'val_loss': avg_loss}
    
    def train(self) -> None:
        """
        Train the model.
        """
        self.logger.info("Starting training...")
        
        for epoch in range(self.config['training']['num_epochs']):
            self.epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Validate epoch
            val_metrics = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step()
            
            # Combine metrics
            metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            self.logger.info(f"Epoch {epoch} - {metrics}")
            
            # Log to wandb
            if wandb.run:
                wandb.log(metrics, step=epoch)
            
            # Save best model
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                self.patience_counter = 0
                self.save_model('best_model.pt')
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config['early_stopping']['patience']:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info("Training completed!")
    
    def save_model(self, filename: str) -> None:
        """
        Save model checkpoint.
        
        Args:
            filename: Name of the checkpoint file
        """
        output_dir = Path(self.config['logging']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'epoch': self.epoch,
            'config': self.config
        }
        
        torch.save(checkpoint, output_dir / filename)
        self.logger.info(f"Model saved to {output_dir / filename}")
    
    def load_model(self, checkpoint_path: str) -> None:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.logger.info(f"Model loaded from {checkpoint_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train VA Control Mapper')
    parser.add_argument('--config', type=str, default='configs/train_mapper.yaml',
                       help='Path to config file')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output directory
    ensure_dir(config['logging']['output_dir'])
    
    # Initialize trainer
    trainer = VAControlTrainer(config)
    
    # Train model
    trainer.train()


if __name__ == '__main__':
    main()
