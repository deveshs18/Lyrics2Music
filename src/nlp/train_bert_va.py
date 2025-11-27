"""
Training script for BERT Valence-Arousal emotion detection.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    get_linear_schedule_with_warmup
)
from transformers import DistilBertForSequenceClassification
# AdamW is now in torch.optim, not transformers
from torch.optim import AdamW
import numpy as np
from pathlib import Path
import yaml
import wandb
from tqdm import tqdm
import logging
from typing import Dict, Any, List, Tuple
import argparse
import os


from src.common.seed import set_global_seed
from src.common.utils import setup_logging, load_config, ensure_dir, save_json
from src.nlp.bert_va_datamodule import BertVADataModule, create_mock_data



class BertVAModel(nn.Module):
    """
    BERT model for Valence-Arousal prediction.
    """
    
    def __init__(
        self, 
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1,
        hidden_size: int = 768
    ):
        """
        Initialize BERT VA model.
        
        Args:
            model_name: Name of BERT model
            num_labels: Number of output labels (2 for VA)
            dropout: Dropout rate
            hidden_size: Hidden size of BERT model
        """
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Target labels (optional)
            
        Returns:
            Model outputs
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use mean pooling for DistilBERT (no pooler_output)
        pooled_output = outputs.last_hidden_state.mean(dim=1)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.MSELoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': outputs.hidden_states
        }


class BertVATrainer:
    """
    Trainer for BERT VA model.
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
        self.model = BertVAModel(
            model_name=config['model']['name'],
            num_labels=config['model']['num_labels'],
            dropout=config['model']['dropout'],
            hidden_size=config['model']['hidden_size']
        ).to(self.device)
        
        # Initialize data module
        self.data_module = BertVADataModule(
            dataset_path=config['data']['dataset_path'],
            tokenizer_name=config['model']['name'],
            max_length=config['data']['max_length'],
            batch_size=config['training']['batch_size'],
            train_split=config['data']['train_split'],
            val_split=config['data']['val_split'],
            test_split=config['data']['test_split'],
            cache_dir=config['data']['cache_dir']
        )
        
        # Initialize optimizer
        learning_rate = float(config['training']['learning_rate'])
        weight_decay = float(config['training']['weight_decay'])
        eps = float(config['optimizer']['eps'])
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=config['optimizer']['betas'],
            eps=eps
        )
        
        # Initialize scheduler
        total_steps = len(self.data_module.get_train_dataloader()) * config['training']['num_epochs']
        warmup_ratio = float(config['scheduler']['warmup_ratio'])
        warmup_steps = int(total_steps * warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Initialize wandb (disabled for now)
        # if config.get('logging', {}).get('wandb_project'):
        #     wandb.init(
        #         project=config['logging']['wandb_project'],
        #         config=config,
        #         name=f"bert_va_{config['training']['num_epochs']}epochs"
        #     )
        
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
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        train_loader = self.data_module.get_train_dataloader()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.epoch}")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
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
        all_predictions = []
        all_labels = []
        
        val_loader = self.data_module.get_val_dataloader()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                total_loss += loss.item()
                
                # Store predictions and labels
                all_predictions.extend(logits.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        
        # Compute additional metrics
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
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
        
        return {
            'val_loss': avg_loss,
            'valence_rmse': valence_rmse,
            'arousal_rmse': arousal_rmse,
            'quadrant_f1': quadrant_f1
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
    parser = argparse.ArgumentParser(description='Train BERT VA model')
    parser.add_argument('--config', type=str, default='configs/train_lyrics.yaml',
                       help='Path to config file')
    parser.add_argument('--create_mock_data', action='store_true',
                       help='Create mock data for testing')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create mock data if requested
    if args.create_mock_data:
        create_mock_data(config['data']['dataset_path'], num_samples=1000)
        print("Mock data created!")
        return
    
    # Create output directory
    ensure_dir(config['logging']['output_dir'])
    
    # Initialize trainer
    trainer = BertVATrainer(config)
    
    # Train model
    trainer.train()


if __name__ == '__main__':
    main()
