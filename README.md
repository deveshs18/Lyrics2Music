# 🎵 Lyrics2Music

**Emotion-Adaptive Music Generation from Lyrics**

This project uses AI to generate structured, emotionally resonant MIDI music based on lyrics. It analyzes the sentiment of your text and composes a full song (Melody, Chords, Bass, Drums) in a matching genre.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Music
Run the generation script. It will read lyrics from `lyrics_input.txt` and generate a song.

```bash
python generate_music_structured.py
```

### 3. Check Output
Your generated music will be saved in the `demo_output/` folder as a `.mid` file.
*   **Tip:** Drag the MIDI file into any DAW (GarageBand, FL Studio, Ableton) or play it with a media player to listen.

---

## 📝 How to Use

1.  **Edit Lyrics:** Open `lyrics_input.txt` and paste your lyrics.
2.  **Run:** Execute `python generate_music_structured.py`.
3.  **Enjoy:** The system will:
    *   Detect the emotion (e.g., Sad, Happy, Romantic).
    *   Select the best instruments (e.g., Piano + Violin for heartbreak).
    *   Compose a unique song.

---

## 🎼 Features

*   **7 Music Genres:** Romantic, Heartbreak, Upbeat, Intense, Chill, Epic, Balanced.
*   **Smart Instrumentation:** Automatically picks instruments that fit the mood (e.g., No drums for ballads).
*   **Professional Polish:** Auto-quantization and smoothing for steady rhythm.
*   **Full Structure:** Generates Verse, Chorus, and Bridge sections.

---

## 🧠 Architecture

*   **Model:** 8-Layer Transformer Decoder (GPT-style).
*   **Data:** Trained on Lakh MIDI, POP909, and Pop-K datasets.
*   **Flow:** Lyrics → Emotion → Plan → Transformer → MIDI.

For deep technical details, see [project_architecture.md](project_architecture.md).