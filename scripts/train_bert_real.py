#!/usr/bin/env python3
"""Train DistilBERT on real MoodyLyrics data."""

import sys
import os
import yaml
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel, 
    AdamW, get_linear_schedule_with_warmup
)
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# Add src to path
sys.path.append('src')

from common.seed import set_global_seed

class RealLyricsVADataset(Dataset):
    """Dataset for real lyrics VA regression."""
    
    def __init__(self, data_file, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        
        print(f"Loaded {len(self.data)} samples from {data_file}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize lyrics
        encoding = self.tokenizer(
            item['lyrics'],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor([item['valence'], item['arousal']], dtype=torch.float32)
        }

class RealBertVAModel(nn.Module):
    """DistilBERT model for VA regression."""
    
    def __init__(self, model_name, num_labels=2, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use mean pooling for DistilBERT
        pooled_output = outputs.last_hidden_state.mean(dim=1)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return {'logits': logits}

def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch in progress_bar:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs['logits']
        
        # MSE loss for regression
        loss = nn.MSELoss()(logits, labels)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            
            loss = nn.MSELoss()(logits, labels)
            total_loss += loss.item()
            
            all_predictions.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    # Concatenate all predictions and labels
    predictions = np.concatenate(all_predictions, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    # Calculate metrics
    mse = mean_squared_error(labels, predictions)
    r2 = r2_score(labels, predictions)
    
    # Per-dimension metrics
    valence_mse = mean_squared_error(labels[:, 0], predictions[:, 0])
    arousal_mse = mean_squared_error(labels[:, 1], predictions[:, 1])
    
    return {
        'loss': total_loss / len(dataloader),
        'mse': mse,
        'r2': r2,
        'valence_mse': valence_mse,
        'arousal_mse': arousal_mse,
        'valence_rmse': np.sqrt(valence_mse),
        'arousal_rmse': np.sqrt(arousal_mse)
    }

def main():
    """Main training function."""
    # Load config
    with open('cfg/train_lyrics_real.yaml', 'r') as f:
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
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['name'],
        cache_dir=config['data']['cache_dir']
    )
    
    # Load datasets
    train_dataset = RealLyricsVADataset(
        config['data']['train_file'],
        tokenizer,
        config['data_processing']['max_length']
    )
    
    val_dataset = RealLyricsVADataset(
        config['data']['val_file'],
        tokenizer,
        config['data_processing']['max_length']
    )
    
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
    model = RealBertVAModel(
        config['model']['name'],
        config['model']['num_labels'],
        config['model']['dropout']
    ).to(device)
    
    # Setup optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        betas=config['optimizer']['betas'],
        eps=config['optimizer']['eps']
    )
    
    # Setup scheduler
    total_steps = len(train_loader) * config['training']['num_epochs']
    warmup_steps = int(config['training']['warmup_steps'])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Setup mixed precision
    scaler = torch.cuda.amp.GradScaler() if config['training']['fp16'] else None
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    model_dir = Path(config['output']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(config['training']['num_epochs']):
        logging.info(f"Starting epoch {epoch + 1}/{config['training']['num_epochs']}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch + 1)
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
    
    logging.info("Training completed!")
    logging.info(f"Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()

