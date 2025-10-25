"""
Training script for music generation transformer.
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
from src.common.metrics import compute_control_adherence_loss
from src.gen.model import MusicTransformer
from src.gen.dataset import MusicGenerationDataModule, create_mock_music_data
from src.tokenization.remi import REMITokenizer


class MusicGenerationTrainer:
    """
    Trainer for music generation transformer.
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
        
        # Initialize tokenizer
        self.tokenizer = REMITokenizer(vocab_size=config['model']['vocab_size'])
        
        # Initialize model
        self.model = MusicTransformer(
            vocab_size=config['model']['vocab_size'],
            d_model=config['model']['d_model'],
            n_heads=config['model']['n_heads'],
            n_layers=config['model']['n_layers'],
            d_ff=config['model']['d_ff'],
            max_seq_len=config['model']['max_seq_len'],
            dropout=config['model']['dropout'],
            control_dim=config['model']['control_dim']
        ).to(self.device)
        
        # Initialize data module
        self.data_module = MusicGenerationDataModule(
            dataset_path=config['data']['dataset_path'],
            tokenizer=self.tokenizer,
            max_sequence_length=config['data']['max_sequence_length'],
            control_dim=config['model']['control_dim'],
            batch_size=config['training']['batch_size'],
            train_split=config['data']['train_split'],
            val_split=config['data']['val_split'],
            cache_dir=config['data']['cache_dir']
        )
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            betas=config['optimizer']['betas'],
            eps=config['optimizer']['eps']
        )
        
        # Initialize scheduler
        total_steps = len(self.data_module.get_train_dataloader()) * config['training']['num_epochs']
        warmup_steps = int(total_steps * config['scheduler']['warmup_ratio'])
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=config['training']['learning_rate'] * 0.1
        )
        
        # Initialize wandb
        if config.get('logging', {}).get('wandb_project'):
            wandb.init(
                project=config['logging']['wandb_project'],
                config=config,
                name=f"music_gen_{config['training']['num_epochs']}epochs"
            )
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.epoch = 0
        self.step = 0
        
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        total_lm_loss = 0.0
        total_control_loss = 0.0
        num_batches = 0
        
        train_loader = self.data_module.get_train_dataloader()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.epoch}")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            target_ids = batch['target_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            controls = batch['controls'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                controls=controls,
                labels=target_ids
            )
            
            # Get losses
            losses = outputs['losses']
            lm_loss = losses['lm_loss']
            total_loss_val = losses['total_loss']
            
            # Add control adherence loss if available
            control_loss = 0.0
            if 'control_loss' in losses:
                control_loss = losses['control_loss']
                total_loss_val += control_loss * self.config['data']['control_weight']
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss_val.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update metrics
            total_loss += total_loss_val.item()
            total_lm_loss += lm_loss.item()
            total_control_loss += control_loss
            num_batches += 1
            self.step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': total_loss_val.item(),
                'lm_loss': lm_loss.item(),
                'control_loss': control_loss
            })
            
            # Log training metrics
            if num_batches % self.config['logging']['log_interval'] == 0:
                self.logger.info(
                    f"Epoch {self.epoch}, Step {self.step}, "
                    f"Loss: {total_loss_val.item():.4f}, "
                    f"LM Loss: {lm_loss.item():.4f}, "
                    f"Control Loss: {control_loss:.4f}"
                )
        
        avg_loss = total_loss / num_batches
        avg_lm_loss = total_lm_loss / num_batches
        avg_control_loss = total_control_loss / num_batches
        
        return {
            'train_loss': avg_loss,
            'train_lm_loss': avg_lm_loss,
            'train_control_loss': avg_control_loss
        }
    
    def validate_epoch(self) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        total_lm_loss = 0.0
        total_control_loss = 0.0
        num_batches = 0
        
        val_loader = self.data_module.get_val_dataloader()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                target_ids = batch['target_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                controls = batch['controls'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    controls=controls,
                    labels=target_ids
                )
                
                # Get losses
                losses = outputs['losses']
                lm_loss = losses['lm_loss']
                total_loss_val = losses['total_loss']
                
                # Add control adherence loss if available
                control_loss = 0.0
                if 'control_loss' in losses:
                    control_loss = losses['control_loss']
                    total_loss_val += control_loss * self.config['data']['control_weight']
                
                # Update metrics
                total_loss += total_loss_val.item()
                total_lm_loss += lm_loss.item()
                total_control_loss += control_loss
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_lm_loss = total_lm_loss / num_batches
        avg_control_loss = total_control_loss / num_batches
        
        return {
            'val_loss': avg_loss,
            'val_lm_loss': avg_lm_loss,
            'val_control_loss': avg_control_loss
        }
    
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
            'step': self.step,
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
        self.step = checkpoint['step']
        self.logger.info(f"Model loaded from {checkpoint_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Music Generation Transformer')
    parser.add_argument('--config', type=str, default='configs/train_gen_stage1.yaml',
                       help='Path to config file')
    parser.add_argument('--create_mock_data', action='store_true',
                       help='Create mock data for testing')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create mock data if requested
    if args.create_mock_data:
        create_mock_music_data(config['data']['dataset_path'], num_samples=1000)
        print("Mock data created!")
        return
    
    # Create output directory
    ensure_dir(config['logging']['output_dir'])
    
    # Initialize trainer
    trainer = MusicGenerationTrainer(config)
    
    # Train model
    trainer.train()


if __name__ == '__main__':
    main()

