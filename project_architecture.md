# 🎵 Lyrics2Music Project Architecture

## 📖 Overview
**Lyrics2Music** is an advanced AI system that generates structured, emotion-adaptive MIDI music from textual lyrics. It bridges Natural Language Processing (NLP) and Symbolic Music Generation to create songs that musically reflect the sentiment of the words.

---

## 🏗️ System Architecture

The system consists of two main AI models working in a pipeline:
1.  **Emotion Analysis Module (NLP)**
2.  **Structured Music Generation Module (Symbolic AI)**

### 🔄 High-Level Data Flow

```mermaid
graph LR
    A[User Lyrics] -->|Text| B(Emotion Analysis Model)
    B -->|Valence/Arousal| C{Musical Planner}
    C -->|Genre/Tempo/Instruments| D(Structured Music Transformer)
    D -->|Raw Tokens| E(Post-Processing)
    E -->|MIDI File| F[Final Song]
```

---

## 🧠 Component 1: Emotion Analysis (NLP)

*   **Goal:** Understand the emotional sentiment of the lyrics.
*   **Model:** `DistilBERT` (DistilBertForSequenceClassification).
*   **Task:** Regression (predicting continuous values).
*   **Outputs:**
    *   **Valence:** Positivity (0.0 = Sad/Dark, 1.0 = Happy/Bright).
    *   **Arousal:** Energy (0.0 = Calm/Sleepy, 1.0 = Energetic/Intense).
*   **Datasets Used:**
    *   **MoodyLyrics:** A dataset of lyrics labeled with emotion tags.
    *   **EMOPIA:** A dataset of piano music with emotion labels (used for cross-modal alignment).
*   **Training:** Trained using `MSELoss` to minimize the error between predicted and actual emotion scores.

---

## � Component 2: Structured Music Generation

*   **Goal:** Generate a full musical composition based on the emotional plan.
*   **Model:** `StructuredMusicTransformer` (Custom Decoder-only Transformer).
*   **Architecture:**
    *   **Type:** Autoregressive Decoder (GPT-style).
    *   **Layers:** 8 Decoder Layers.
    *   **Attention Heads:** 8 Heads.
    *   **Embedding Dimension:** 512.
    *   **Feed-Forward Dimension:** 2048.
    *   **Context Window:** 2048 tokens.

### 🧩 Auxiliary Prediction Heads
Unlike standard LLMs, this model has **4 specialized output heads** to ensure musical structure:

```mermaid
graph TD
    T[Transformer Decoder] --> H1(Token Head)
    T --> H2(Chord Head)
    T --> H3(Section Head)
    T --> H4(Bar Head)
    
    H1 -->|Next Token| O1[Note/Duration/Rest]
    H2 -->|Harmony| O2[Chord Progression]
    H3 -->|Structure| O3[Verse/Chorus/Bridge]
    H4 -->|Rhythm| O4[Bar Boundaries]
```

*   **Token Head:** Predicts the next musical event (Note On, Note Off, Duration).
*   **Chord Head:** Predicts the current chord (e.g., C Major, A Minor) to ensure harmonic consistency.
*   **Section Head:** Predicts which part of the song we are in (Verse, Chorus, Bridge).
*   **Bar Head:** Detects bar boundaries to keep rhythm steady.

---

## � Datasets Used for Music Training

The music model was trained on a massive corpus of symbolic music to learn genre, structure, and melody:

| Dataset | Description | Purpose |
| :--- | :--- | :--- |
| **Lakh MIDI (LMD)** | 170,000+ MIDI files | General musical knowledge, diverse genres. |
| **POP909** | 909 High-quality Pop songs | Learning clear melody, harmony, and pop structure. |
| **Pop-K (Pop1k7)** | ~1,700 K-Pop/Asian Pop songs | Modern rhythmic patterns and high-energy dynamics. |

---

## 🎼 Generation Process

### 1. Musical Planning
The **Musical Planner** translates Emotion (Valence/Arousal) into musical parameters:
*   **Genre Selection:** (e.g., Sad + Calm → *Heartbreak Ballad*).
*   **Instrumentation:** (e.g., *Heartbreak* → Violin + Piano + Cello).
*   **Tempo:** (e.g., Low Arousal → 60-70 BPM).
*   **Dynamics:** (e.g., Low Arousal → Velocity 40-60).

### 2. Tokenization (Structured REMI)
Music is converted into a sequence of tokens. We use an enhanced **REMI (Revamped MIDI)** representation:
*   `<BAR_START>`: New bar.
*   `<CHORD_C_MAJ>`: Current harmony.
*   `<NOTE_60_v80>`: Middle C, velocity 80.
*   `<DUR_4>`: Quarter note duration.

### 3. Autoregressive Generation
The model generates the song token-by-token.
*   **Note Density Enforcement:** A custom logic ensures at least **4 notes per bar** to prevent silence.
*   **Sampling:** We use `Temperature=0.85` for a balance of creativity and stability.

### 4. Post-Processing (The Polish)
Raw MIDI output is refined:
*   **Quantization:** Notes are snapped to a 1/16th grid for perfect timing.
*   **Legato:** Notes are extended to connect smoothly (no gaps).
*   **Glitch Removal:** Notes shorter than 1/32nd are removed.
*   **Sustain:** Romantic songs get extra note length for a lush feel.

---

## �️ Training Details

*   **Loss Function:** Multi-task Weighted Loss
    *   `Total Loss = Loss_Token + 0.3 * Loss_Chord + 0.2 * Loss_Section + 0.1 * Loss_Bar`
*   **Optimizer:** `AdamW` (Adaptive Moment Estimation with Weight Decay).
*   **Scheduler:** `CosineAnnealingLR` (gradually lowers learning rate).
*   **Hardware:** Optimized for training on consumer GPUs (RTX 3060/4060) using Gradient Checkpointing.
