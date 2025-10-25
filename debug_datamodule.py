#!/usr/bin/env python3
"""Debug data module."""

import sys
sys.path.append('src')

from nlp.bert_va_datamodule import BertVADataModule

# Test data module
data_module = BertVADataModule(
    dataset_path="data/moody_lyrics",
    tokenizer_name="distilbert-base-uncased",
    max_length=512,
    batch_size=16,
    train_split=0.8,
    val_split=0.1,
    test_split=0.1,
    cache_dir="cache/bert_va"
)

print(f"Total data: {len(data_module.data)}")
print(f"Train data: {len(data_module.train_data)}")
print(f"Val data: {len(data_module.val_data)}")
print(f"Test data: {len(data_module.test_data)}")

# Test dataloader
try:
    train_loader = data_module.get_train_dataloader()
    print(f"Train loader length: {len(train_loader)}")
    print(f"Train loader dataset length: {len(train_loader.dataset)}")
except Exception as e:
    print(f"Error creating train loader: {e}")

