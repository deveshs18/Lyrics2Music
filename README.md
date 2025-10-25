# Lyric2Music: Emotion-Driven Music Composition from Lyrics

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete AI pipeline that generates emotion-driven music from lyrics using state-of-the-art deep learning models. The system analyzes lyrics for emotional content, maps emotions to musical parameters, generates MIDI music, and evaluates emotion alignment.

## 🎯 Features

- **🎭 Emotion Detection**: Fine-tuned DistilBERT for Valence-Arousal prediction from lyrics
- **🎛️ Control Mapping**: MLP that maps emotions to musical parameters (key, tempo, density, energy)
- **🎵 Music Generation**: Transformer-based MIDI generation with control adherence
- **🔊 Audio Rendering**: FluidSynth-based MIDI to audio conversion
- **📊 Evaluation**: CNN-based emotion evaluation from generated audio
- **📈 Comprehensive Metrics**: VA-RMSE, Quadrant F1, Mode-Valence Match, and more

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.x (recommended for training)
- 8-12GB VRAM (RTX 4060 or equivalent)

### Installation

```bash
# Clone the repository
git clone https://github.com/deveshs18/Lyrics2Music.git
cd Lyrics2Music

# Install the package
pip install -e .

# Install additional dependencies for audio rendering
pip install pyfluidsynth soundfile mido
```

### Demo Mode (No Datasets Required)

The project includes mock data and can run immediately:

```bash
# Edit lyrics in lyrics_input.txt
echo "I feel so happy today, dancing in the sunshine" > lyrics_input.txt

# Generate music
python process_lyrics.py

# Or use the batch file (Windows)
generate_music.bat
```

Your generated MIDI will be saved in `demo_output/` folder!

## 📁 Project Structure

```
Lyrics2Music/
├── src/                    # Source code modules
│   ├── common/            # Utilities, metrics, seeding
│   ├── tokenization/     # REMI tokenization
│   ├── nlp/              # BERT emotion detection
│   ├── mapper/           # VA to controls mapping
│   ├── gen/              # Music generation
│   ├── render/           # Audio rendering
│   ├── eval/             # Emotion evaluation
│   └── demo/             # Demo application
├── configs/              # YAML configuration files
├── scripts/              # Data preparation and training scripts
├── tests/                # Test suite
├── data/                 # Processed datasets (mock data included)
├── demo_output/          # Generated music examples
└── runs/                 # Training outputs and logs
```

## 🗂️ Required Datasets (For Full Training)

This project requires three main datasets for complete model training:

### 1. MoodyLyrics Dataset
- **Purpose**: Lyrics emotion detection training
- **Size**: ~2,000 lyrics samples with VA labels
- **Download**: [MoodyLyrics Dataset](https://github.com/moody-lyrics/moody-lyrics)
- **Place in**: `MoodyLyrics/` directory

### 2. EMOPIA Dataset
- **Purpose**: VA-to-controls mapping training
- **Size**: 1,078 MIDI files with emotion labels
- **Download**: [EMOPIA GitHub](https://github.com/annahung31/EMOPIA)
- **Place in**: `EMOPIA_1.0/` directory

### 3. Lakh MIDI Dataset
- **Purpose**: Music generation training
- **Size**: 17,000+ MIDI files
- **Download**: [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/)
- **Place in**: `Lakh MIDI/` directory

### Dataset Setup

```bash
# After downloading datasets, place them in project root:
Lyrics2Music/
├── EMOPIA_1.0/
├── Lakh MIDI/
└── MoodyLyrics/
```

## 🧪 Training Pipeline

### 1. Data Preparation

```bash
# Prepare MoodyLyrics data
python scripts/prep_moody_lyrics_fixed.py

# Prepare EMOPIA data
python scripts/prep_emopia_mapper.py
```

### 2. Model Training

#### Option A: Train Individual Models
```bash
# Train Lyrics VA Model (DistilBERT)
python scripts/train_bert_real.py

# Train VA-to-Controls Mapper
python scripts/train_mapper_real.py
```

#### Option B: Train Complete Pipeline
```bash
# Train everything at once
python scripts/train_real_pipeline.py
```

### 3. Training Configuration

Edit YAML files in `configs/` to customize:
- Model architecture (layers, dimensions, attention heads)
- Training parameters (learning rate, batch size, epochs)
- Hardware settings (GPU usage, mixed precision)

## 🎵 Usage Examples

### Command Line Interface

```bash
# Basic usage
python -m demo.app --lyrics "I feel so happy today, dancing in the sunshine"

# With custom output directory
python -m demo.app --lyrics "Your lyrics here" --output_dir ./my_output

# With specific emotion
python -m demo.app --lyrics "Your lyrics here" --emotion "happy"
```

### Text File Interface

```bash
# Edit lyrics_input.txt with your lyrics
echo "I'm excited and energetic, ready to party!" > lyrics_input.txt

# Generate music
python process_lyrics.py

# Listen to generated MIDI files in demo_output/
```

### Programmatic Usage

```python
from src.demo.app import Lyric2MusicPipeline

# Initialize pipeline
pipeline = Lyric2MusicPipeline("configs/demo.yaml")

# Generate music from lyrics
results = pipeline.run_pipeline(
    lyrics="I feel so happy today, dancing in the sunshine",
    output_dir="my_output",
    bars=16
)

print(f"Generated MIDI: {results['midi_path']}")
print(f"Music emotion: {results['music_emotion']}")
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

## 📊 Performance Metrics

### Expected Performance Targets

#### Lyrics VA Model
- **Valence RMSE**: < 0.12
- **Arousal RMSE**: < 0.15
- **R² Score**: > 0.85

#### VA-to-Controls Mapper
- **Tempo Bin Accuracy**: ≥ 65%
- **Key Mode Accuracy**: ≥ 90%
- **Density Bin Accuracy**: ≥ 60%
- **Velocity Bin Accuracy**: ≥ 60%

### Hardware Requirements

#### Minimum Requirements
- **GPU**: RTX 3060 (8GB VRAM)
- **RAM**: 16GB system RAM
- **Storage**: 10GB free space
- **Python**: 3.10+

#### Recommended Requirements
- **GPU**: RTX 4060 (12GB VRAM) or better
- **RAM**: 32GB system RAM
- **Storage**: 50GB free space (for datasets)
- **Python**: 3.11+

## 🔧 Configuration

### Model Configuration

Edit YAML files in `configs/` to customize:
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

## 🎼 Generated Music Examples

Check out the `demo_output/` folder for example MIDI files generated from various emotional lyrics:

- **Happy & Energetic**: "I feel so happy today, dancing in the sunshine"
- **Sad & Low Energy**: "I'm so sad and lonely, crying in the rain"
- **Excited & High Energy**: "I'm excited and energetic, ready to party!"
- **Calm & Peaceful**: "I feel calm and peaceful, watching the sunset"
- **Angry & Frustrated**: "I'm angry and frustrated, this is terrible!"
- **Love & Warmth**: "I feel love and warmth, being with you"

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size in config files
   batch_size: 2
   gradient_accumulation_steps: 16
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
   ```

4. **Test Failures**
   ```bash
   # Run tests with verbose output
   pytest -v --tb=short
   ```

## 📚 Documentation

- [HOW_TO_USE.txt](HOW_TO_USE.txt) - User-friendly guide
- [RUN.md](RUN.md) - Detailed run instructions
- [REAL_DATA_IMPLEMENTATION.md](REAL_DATA_IMPLEMENTATION.md) - Real data training guide

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MoodyLyrics Dataset**: For providing emotion-labeled lyrics data
- **EMOPIA Dataset**: For emotion-labeled MIDI files
- **Lakh MIDI Dataset**: For large-scale MIDI training data
- **Hugging Face Transformers**: For DistilBERT implementation
- **PyTorch**: For deep learning framework

## 📞 Support

If you encounter issues:

1. Check the [troubleshooting section](#-troubleshooting) first
2. Search existing [Issues](https://github.com/deveshs18/Lyrics2Music/issues)
3. Create a new issue with:
   - Error message
   - System specifications
   - Steps to reproduce
   - Log files (if available)

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=deveshs18/Lyrics2Music&type=Date)](https://star-history.com/#deveshs18/Lyrics2Music&Date)

---

**Happy composing! 🎶**

Made with ❤️ by [Devesh](https://github.com/deveshs18)