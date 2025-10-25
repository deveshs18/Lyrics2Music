"""
Training script for CNN emotion evaluator.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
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
from src.common.metrics import compute_va_rmse, compute_quadrant_f1
from src.eval.cnn_model import EmotionCNN, EmotionCNNTrainer
from src.eval.cnn_dataset import CNNAudioDataModule, create_mock_audio_data


class CNNEvalTrainer:
    """
    Trainer for CNN emotion evaluator.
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
        self.model = EmotionCNN(
            input_channels=config['model']['input_channels'],
            num_classes=config['model']['num_classes'],
            conv_layers=config['model']['conv_layers'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation']
        ).to(self.device)
        
        # Initialize data module
        self.data_module = CNNAudioDataModule(
            dataset_path=config['data']['dataset_path'],
            sample_rate=config['data']['sample_rate'],
            n_mels=config['data']['n_mels'],
            n_fft=config['data']['n_fft'],
            hop_length=config['data']['hop_length'],
            max_duration=config['data']['max_duration'],
            batch_size=config['training']['batch_size'],
            train_split=config['data']['train_split'],
            val_split=config['data']['val_split'],
            test_split=config['data']['test_split'],
            cache_dir=config['data']['cache_dir']
        )
        
        # Initialize trainer
        self.trainer = EmotionCNNTrainer(self.model, self.device)
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps']
        )
        
        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['num_epochs']
        )
        
        # Initialize loss function
        self.criterion = nn.MSELoss()
        
        # Initialize wandb
        if config.get('logging', {}).get('wandb_project'):
            wandb.init(
                project=config['logging']['wandb_project'],
                config=config,
                name=f"cnn_eval_{config['training']['num_epochs']}epochs"
            )
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.epoch = 0
        
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        train_loader = self.data_module.get_train_dataloader()
        
        train_metrics = self.trainer.train_epoch(
            train_loader, 
            self.optimizer, 
            self.criterion
        )
        
        return train_metrics
    
    def validate_epoch(self) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Returns:
            Dictionary of validation metrics
        """
        val_loader = self.data_module.get_val_dataloader()
        
        val_metrics = self.trainer.validate_epoch(val_loader, self.criterion)
        
        # Compute additional metrics
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Computing metrics"):
                spectrograms = batch['spectrogram'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(spectrograms)
                
                all_predictions.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Compute RMSE for valence and arousal
        valence_rmse, arousal_rmse = compute_va_rmse(
            [(p[0], p[1]) for p in all_predictions],
            [(l[0], l[1]) for l in all_labels]
        )
        
        # Compute quadrant F1 score
        quadrant_f1 = compute_quadrant_f1(
            [(p[0], p[1]) for p in all_predictions],
            [(l[0], l[1]) for l in all_labels]
        )
        
        val_metrics.update({
            'valence_rmse': valence_rmse,
            'arousal_rmse': arousal_rmse,
            'quadrant_f1': quadrant_f1
        })
        
        return val_metrics
    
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
    parser = argparse.ArgumentParser(description='Train CNN Emotion Evaluator')
    parser.add_argument('--config', type=str, default='configs/train_eval.yaml',
                       help='Path to config file')
    parser.add_argument('--create_mock_data', action='store_true',
                       help='Create mock data for testing')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create mock data if requested
    if args.create_mock_data:
        create_mock_audio_data(config['data']['dataset_path'], num_samples=1000)
        print("Mock data created!")
        return
    
    # Create output directory
    ensure_dir(config['logging']['output_dir'])
    
    # Initialize trainer
    trainer = CNNEvalTrainer(config)
    
    # Train model
    trainer.train()


if __name__ == '__main__':
    main()

