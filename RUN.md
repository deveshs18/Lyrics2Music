# Lyric2Music - Run Guide

This guide provides step-by-step instructions for setting up and running the Lyric2Music emotion-driven music composition system.

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd lyric2music

# Install the package in development mode
pip install -e .

# Install additional dependencies for audio rendering
pip install pyfluidsynth soundfile

# For GPU support (recommended)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Create Mock Data (for testing)

```bash
# Create mock data for all components
python -m nlp.train_bert_va --create_mock_data
python -m mapper.train_mapper
python -m gen.train_gen --create_mock_data
python -m eval.train_eval_cnn --create_mock_data
```

### 3. Run Demo

```bash
# Basic demo
python -m demo.app --lyrics "I feel so happy today, dancing in the sunshine"

# With custom output directory
python -m demo.app --lyrics "Your lyrics here" --output_dir ./my_output

# With specific emotion
python -m demo.app --lyrics "Your lyrics here" --emotion "happy"
```

## 📊 Training Pipeline

### 1. Emotion Detection Training

```bash
# Train BERT for valence-arousal prediction
python -m nlp.train_bert_va --config configs/train_lyrics.yaml

# With custom data
python -m nlp.train_bert_va --config configs/train_lyrics.yaml --create_mock_data
```

### 2. Control Mapping Training

```bash
# Train VA-to-controls mapper
python -m mapper.train_mapper --config configs/train_mapper.yaml
```

### 3. Music Generation Training

```bash
# Stage 1: Basic generation
python -m gen.train_gen --config configs/train_gen_stage1.yaml

# Stage 2: Refinement
python -m gen.train_gen --config configs/train_gen_stage2.yaml
```

### 4. Emotion Evaluation Training

```bash
# Train CNN evaluator
python -m eval.train_eval_cnn --config configs/train_eval.yaml
```

## 🧪 Testing

```bash
# Run all tests
pytest -q

# Run specific test modules
pytest tests/test_tokenizer.py -v
pytest tests/test_mapper.py -v
pytest tests/test_gen_forward.py -v
pytest tests/test_render.py -v
pytest tests/test_eval_metrics.py -v

# Run with coverage
pytest --cov=src tests/
```

## 📁 Data Preparation

### 1. Lyrics Data

```bash
# Prepare lyrics data from CSV
python scripts/prep_lyrics.py --input data/raw_lyrics.csv --output data/processed_lyrics.json

# With custom field names
python scripts/prep_lyrics.py --input data/lyrics.csv --output data/processed.json --text_field "song_text" --emotion_field "mood"
```

### 2. MIDI Data

```bash
# Prepare MIDI data
python scripts/prep_midi.py --input_dir data/raw_midi/ --output data/processed_midi.json

# Limit number of files
python scripts/prep_midi.py --input_dir data/raw_midi/ --output data/processed_midi.json --max_files 1000
```

### 3. Audio Rendering

```bash
# Render MIDI files to audio
python scripts/render_midi.py --midi_files data/*.mid --output_dir data/audio/

# With custom settings
python scripts/render_midi.py --midi_files data/*.mid --output_dir data/audio/ --soundfont data/soundfonts/GeneralUser.sf2 --sample_rate 44100
```

## ⚙️ Configuration

### Model Configuration

Edit the YAML files in `configs/` to customize:

- **Model architecture**: layers, dimensions, attention heads
- **Training parameters**: learning rate, batch size, epochs
- **Data settings**: paths, splits, preprocessing
- **Hardware settings**: GPU usage, mixed precision

### Demo Configuration

Edit `configs/demo.yaml` to customize:

- **Model paths**: where to find trained models
- **Generation settings**: temperature, sampling parameters
- **Rendering settings**: sample rate, output format
- **Output settings**: what to save and where

## 🔧 Hardware Requirements

### Minimum Requirements

- **GPU**: RTX 3060 (8GB VRAM) or equivalent
- **RAM**: 16GB system RAM
- **Storage**: 10GB free space
- **Python**: 3.10+

### Recommended Requirements

- **GPU**: RTX 4060 (12GB VRAM) or better
- **RAM**: 32GB system RAM
- **Storage**: 50GB free space (for datasets)
- **Python**: 3.11+

### Memory Optimization Tips

For 8-12GB VRAM systems:

```bash
# Use smaller batch sizes
export BATCH_SIZE=4
export GRADIENT_ACCUMULATION_STEPS=8

# Enable gradient checkpointing
export GRADIENT_CHECKPOINTING=true

# Use mixed precision
export FP16=true

# Reduce model size
export D_MODEL=256
export N_LAYERS=4
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size
   export BATCH_SIZE=2
   
   # Enable gradient accumulation
   export GRADIENT_ACCUMULATION_STEPS=16
   ```

2. **Missing SoundFont**
   ```bash
   # Download a SoundFont
   wget https://musical-artifacts.com/artifacts/1341/GeneralUser.sf2
   mkdir -p data/soundfonts/
   mv GeneralUser.sf2 data/soundfonts/
   ```

3. **Import Errors**
   ```bash
   # Reinstall in development mode
   pip install -e . --force-reinstall
   
   # Install missing dependencies
   pip install -r requirements.txt
   ```

4. **Test Failures**
   ```bash
   # Run tests with verbose output
   pytest -v --tb=short
   
   # Run specific failing test
   pytest tests/test_specific.py::test_function -v
   ```

### Performance Issues

1. **Slow Training**
   - Enable mixed precision: `FP16=true`
   - Use gradient accumulation: `GRADIENT_ACCUMULATION_STEPS=4`
   - Reduce model size: `D_MODEL=256`

2. **Slow Inference**
   - Use smaller models for demo
   - Enable model quantization
   - Use CPU for simple tasks

## 📈 Monitoring

### Training Monitoring

```bash
# Use Weights & Biases
export WANDB_PROJECT="lyric2music"
export WANDB_API_KEY="your_key"

# Use TensorBoard
tensorboard --logdir outputs/
```

### Model Evaluation

```bash
# Evaluate specific model
python -m eval.train_eval_cnn --config configs/train_eval.yaml --eval_only

# Generate evaluation report
python scripts/evaluate_models.py --model_dir outputs/
```

## 🔄 Full Pipeline Example

```bash
# 1. Setup
pip install -e .
python -m nlp.train_bert_va --create_mock_data
python -m mapper.train_mapper
python -m gen.train_gen --create_mock_data
python -m eval.train_eval_cnn --create_mock_data

# 2. Run demo
python -m demo.app --lyrics "I feel so happy today, dancing in the sunshine"

# 3. Check results
ls demo_output/
# Should contain: generated_music.mid, generated_music.wav, metrics.json, va_timeline.png
```

## 📚 Additional Resources

- **Documentation**: See `README.md` for detailed API documentation
- **Examples**: Check `examples/` directory for usage examples
- **Issues**: Report bugs and feature requests on GitHub
- **Discussions**: Join community discussions for help and tips

## 🆘 Support

If you encounter issues:

1. Check this guide first
2. Search existing issues on GitHub
3. Create a new issue with:
   - Error message
   - System specifications
   - Steps to reproduce
   - Log files (if available)

---

**Happy composing! 🎵**

