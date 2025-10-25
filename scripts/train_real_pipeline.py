#!/usr/bin/env python3
"""Train the complete Lyric2Music pipeline with real datasets."""

import subprocess
import sys
from pathlib import Path
import yaml
import logging

def setup_logging():
    """Setup logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('runs/training_pipeline.log'),
            logging.StreamHandler()
        ]
    )

def run_command(command, description):
    """Run a command and log the result."""
    logging.info(f"Starting: {description}")
    logging.info(f"Command: {command}")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        logging.info(f"SUCCESS: {description}")
        if result.stdout:
            logging.info(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logging.error(f"FAILED: {description}")
        logging.error(f"Error: {e.stderr}")
        return False

def check_prerequisites():
    """Check if all prerequisites are met."""
    logging.info("Checking prerequisites...")
    
    # Check if data preparation is complete
    required_files = [
        "runs/lyrics_va/train.jsonl",
        "runs/lyrics_va/val.jsonl", 
        "runs/lyrics_va/test.jsonl",
        "runs/mapper/mapper_train.parquet"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        logging.error(f"Missing required files: {missing_files}")
        logging.error("Please run data preparation scripts first:")
        logging.error("  python scripts/prep_moody_lyrics_fixed.py")
        logging.error("  python scripts/prep_emopia_mapper.py")
        return False
    
    logging.info("All prerequisites met!")
    return True

def train_lyrics_va():
    """Train DistilBERT on lyrics VA regression."""
    logging.info("=" * 60)
    logging.info("TRAINING LYRICS VA MODEL")
    logging.info("=" * 60)
    
    return run_command(
        "python scripts/train_bert_real.py",
        "Training DistilBERT on MoodyLyrics data"
    )

def train_mapper():
    """Train VA-to-controls mapper."""
    logging.info("=" * 60)
    logging.info("TRAINING VA-TO-CONTROLS MAPPER")
    logging.info("=" * 60)
    
    return run_command(
        "python scripts/train_mapper_real.py",
        "Training VA-to-controls mapper on EMOPIA data"
    )

def main():
    """Main training pipeline."""
    setup_logging()
    
    logging.info("Starting Lyric2Music Real Data Training Pipeline")
    logging.info("=" * 80)
    
    # Check prerequisites
    if not check_prerequisites():
        logging.error("Prerequisites not met. Exiting.")
        return False
    
    # Create output directories
    Path("runs/models").mkdir(parents=True, exist_ok=True)
    Path("runs/logs").mkdir(parents=True, exist_ok=True)
    
    success_count = 0
    total_steps = 2
    
    # Step 1: Train Lyrics VA Model
    if train_lyrics_va():
        success_count += 1
        logging.info("✓ Lyrics VA model training completed successfully")
    else:
        logging.error("✗ Lyrics VA model training failed")
        return False
    
    # Step 2: Train Mapper Model
    if train_mapper():
        success_count += 1
        logging.info("✓ Mapper model training completed successfully")
    else:
        logging.error("✗ Mapper model training failed")
        return False
    
    # Summary
    logging.info("=" * 80)
    logging.info(f"TRAINING PIPELINE COMPLETED: {success_count}/{total_steps} steps successful")
    
    if success_count == total_steps:
        logging.info("🎉 All models trained successfully!")
        logging.info("\nNext steps:")
        logging.info("1. Test the trained models with: python process_lyrics.py")
        logging.info("2. Train music generation transformer (coming next)")
        logging.info("3. Set up FluidSynth for audio rendering")
        return True
    else:
        logging.error("❌ Some training steps failed. Check logs for details.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

