# Lyric2Music Real Data Implementation

## 🎯 **Current Status: Ready for Real Data Training!**

### ✅ **What We've Accomplished:**

1. **✅ Dataset Analysis** - Analyzed MoodyLyrics, EMOPIA, and Lakh MIDI datasets
2. **✅ Data Structure Setup** - Created proper directory structure (runs/, cfg/, scripts/)
3. **✅ MoodyLyrics Preparation** - Converted mood categories to VA values (2,000 samples)
4. **✅ EMOPIA Preparation** - Extracted musical features for mapper training (1,078 samples)
5. **✅ Configuration Files** - Created training configs optimized for RTX 4060
6. **✅ Training Scripts** - Built complete training pipeline for real data

### 📊 **Dataset Statistics:**

#### **MoodyLyrics (Lyrics → VA)**
- **Total Samples**: 2,000 (balanced across 4 moods)
- **Mood Distribution**: 500 each for happy, angry, sad, relaxed
- **VA Mapping**: 
  - Happy: (0.8, 0.8) - High valence, high arousal
  - Angry: (-0.8, 0.8) - Low valence, high arousal  
  - Sad: (-0.8, -0.8) - Low valence, low arousal
  - Relaxed: (0.8, -0.8) - High valence, low arousal
- **Split**: 1,600 train / 200 val / 200 test

#### **EMOPIA (VA → Musical Controls)**
- **Total Samples**: 1,078 MIDI files with emotion labels
- **Quadrant Distribution**: Q1(250), Q2(265), Q3(253), Q4(310)
- **Musical Features Extracted**:
  - Tempo (9 bins: 0-60, 60-80, 80-100, 100-120, 120-140, 140-160, 160-180, 180-200, 200+)
  - Key Mode (24 modes: C_MAJOR, C_MINOR, etc.)
  - Note Density (6 bins: 0-1, 1-2, 2-4, 4-8, 8-16, 16+ notes/sec)
  - Velocity (6 bins: 0-20, 20-40, 40-60, 60-80, 80-100, 100-127)

### 🚀 **Ready to Train!**

#### **Option 1: Train Individual Models**
```bash
# Train Lyrics VA Model (DistilBERT)
python scripts/train_bert_real.py

# Train VA-to-Controls Mapper
python scripts/train_mapper_real.py
```

#### **Option 2: Train Complete Pipeline**
```bash
# Train everything at once
python scripts/train_real_pipeline.py
```

### 📁 **File Structure Created:**
```
Lyrics2Music/
├── runs/
│   ├── lyrics_va/          # MoodyLyrics processed data
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   ├── test.jsonl
│   │   └── stats.json
│   ├── mapper/              # EMOPIA processed data
│   │   ├── mapper_train.parquet
│   │   └── mapper_stats.json
│   ├── models/              # Trained models (after training)
│   └── logs/                # Training logs
├── cfg/                     # Configuration files
│   ├── train_lyrics_real.yaml
│   └── train_mapper_real.yaml
└── scripts/                 # Training scripts
    ├── prep_moody_lyrics_fixed.py
    ├── prep_emopia_mapper.py
    ├── train_bert_real.py
    ├── train_mapper_real.py
    └── train_real_pipeline.py
```

### 🎛️ **Training Configuration (RTX 4060 Optimized):**

#### **DistilBERT (Lyrics → VA)**
- **Model**: distilbert-base-uncased
- **Batch Size**: 8 (with gradient accumulation)
- **Learning Rate**: 3e-5
- **Epochs**: 5
- **Mixed Precision**: FP16 enabled
- **Max Length**: 512 tokens

#### **VA-to-Controls Mapper**
- **Architecture**: MLP [2 → 128 → 128 → outputs]
- **Batch Size**: 64
- **Learning Rate**: 2e-3
- **Epochs**: 20
- **Mixed Precision**: FP16 enabled
- **Outputs**: 4 control heads (tempo, key, density, velocity)

### 🎯 **Expected Performance Targets:**

#### **Lyrics VA Model**
- **Valence RMSE**: < 0.12
- **Arousal RMSE**: < 0.15
- **R² Score**: > 0.85

#### **VA-to-Controls Mapper**
- **Tempo Bin Accuracy**: ≥ 65%
- **Key Mode Accuracy**: ≥ 90%
- **Density Bin Accuracy**: ≥ 60%
- **Velocity Bin Accuracy**: ≥ 60%

### 🔄 **Next Steps (After Training):**

1. **Test Trained Models**
   ```bash
   # Test with your lyrics
   python process_lyrics.py
   ```

2. **Prepare Music Generation Data**
   - Tokenize Lakh MIDI dataset
   - Tokenize EMOPIA with labels
   - Create REMI-style tokens

3. **Train Music Transformer**
   - Decoder-only transformer
   - Control-conditioned generation
   - Multi-track MIDI generation

4. **Set Up Audio Rendering**
   - Install FluidSynth
   - Download SoundFont
   - Create WAV/MP3 output

5. **Create End-to-End Pipeline**
   - Lyrics → VA → Controls → MIDI → Audio
   - Real-time generation
   - Quality evaluation

### 🎵 **Current Demo System:**
Your current system with mock data is fully functional! You can:
- Input lyrics via `lyrics_input.txt`
- Generate MIDI files with `python process_lyrics.py`
- Listen to generated music with VLC or online players

### 🚨 **Important Notes:**

1. **Copyright**: MoodyLyrics actual lyrics were removed due to copyright. We're using placeholder lyrics for demonstration.

2. **Real Lyrics**: For production, download actual lyrics using:
   ```bash
   pip install py-lyrics
   # Then download lyrics for the song titles in MoodyLyrics
   ```

3. **Memory Usage**: Training is optimized for RTX 4060 (8-12GB VRAM) with mixed precision and gradient accumulation.

4. **Reproducibility**: All scripts use fixed seeds for reproducible results.

### 🎉 **Ready to Start Training!**

Choose your approach:
- **Quick Test**: Train individual models
- **Full Pipeline**: Run complete training pipeline
- **Keep Mock System**: Continue using current working system

The real data training will give you much more authentic and diverse music generation capabilities!

