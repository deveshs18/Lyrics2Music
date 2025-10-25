"""
Demo application for lyric2music pipeline.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.common.seed import set_global_seed
from src.common.utils import setup_logging, load_config, ensure_dir, save_json, plot_va_timeline
from src.common.metrics import compute_comprehensive_metrics, compute_emotion_alignment_score
from src.nlp.bert_va_datamodule import extract_lyrics_sections, preprocess_lyrics
from src.nlp.train_bert_va import BertVAModel
from src.mapper.mapper_model import map_va_to_controls
from src.gen.model import generate_tokens_from_controls, save_tokens_as_midi
from src.render.synth import render_tokens_to_wav
from src.eval.cnn_model import predict_music_va


class Lyric2MusicPipeline:
    """
    Complete pipeline for emotion-driven music composition from lyrics.
    """
    
    def __init__(self, config_path: str = "configs/demo.yaml"):
        """
        Initialize the pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Set random seed for reproducibility
        set_global_seed(42)
        
        # Setup logging
        self.logger = setup_logging(
            log_level=self.config.get('logging', {}).get('level', 'INFO')
        )
        
        # Initialize models
        self.bert_va_model = None
        self.mapper_model = None
        self.generator_model = None
        self.evaluator_model = None
        
        # Load models if available
        self._load_models()
    
    def _load_models(self) -> None:
        """Load trained models if available."""
        try:
            # Load BERT VA model
            bert_path = self.config['models']['bert_va_path']
            if Path(bert_path).exists():
                self.bert_va_model = BertVAModel()
                checkpoint = torch.load(bert_path, map_location=self.device)
                self.bert_va_model.load_state_dict(checkpoint['model_state_dict'])
                self.bert_va_model.to(self.device)
                self.bert_va_model.eval()
                self.logger.info("BERT VA model loaded successfully")
            else:
                self.logger.warning(f"BERT VA model not found at {bert_path}")
            
            # Load mapper model
            mapper_path = self.config['models']['mapper_path']
            if Path(mapper_path).exists():
                from src.mapper.mapper_model import VAControlMapper
                self.mapper_model = VAControlMapper()
                checkpoint = torch.load(mapper_path, map_location=self.device)
                self.mapper_model.load_state_dict(checkpoint['model_state_dict'])
                self.mapper_model.to(self.device)
                self.mapper_model.eval()
                self.logger.info("Mapper model loaded successfully")
            else:
                self.logger.warning(f"Mapper model not found at {mapper_path}")
            
            # Load generator model
            generator_path = self.config['models']['generator_path']
            if Path(generator_path).exists():
                from src.gen.model import MusicTransformer
                self.generator_model = MusicTransformer()
                checkpoint = torch.load(generator_path, map_location=self.device)
                self.generator_model.load_state_dict(checkpoint['model_state_dict'])
                self.generator_model.to(self.device)
                self.generator_model.eval()
                self.logger.info("Generator model loaded successfully")
            else:
                self.logger.warning(f"Generator model not found at {generator_path}")
            
            # Load evaluator model
            evaluator_path = self.config['models']['evaluator_path']
            if Path(evaluator_path).exists():
                from src.eval.cnn_model import EmotionCNN
                self.evaluator_model = EmotionCNN()
                checkpoint = torch.load(evaluator_path, map_location=self.device)
                self.evaluator_model.load_state_dict(checkpoint['model_state_dict'])
                self.evaluator_model.to(self.device)
                self.evaluator_model.eval()
                self.logger.info("Evaluator model loaded successfully")
            else:
                self.logger.warning(f"Evaluator model not found at {evaluator_path}")
        
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
    
    def process_lyrics(self, lyrics: str) -> List[Dict[str, Any]]:
        """
        Process lyrics and extract emotion information.
        
        Args:
            lyrics: Raw lyrics text
            
        Returns:
            List of processed lyrics sections with emotion data
        """
        self.logger.info("Processing lyrics...")
        
        # Extract sections
        sections = extract_lyrics_sections(lyrics)
        
        # Process each section
        processed_sections = []
        for i, section in enumerate(sections):
            # Preprocess text
            processed_text = preprocess_lyrics(section)
            
            # Predict emotion if model is available
            if self.bert_va_model is not None:
                try:
                    # Tokenize text
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
                    
                    inputs = tokenizer(
                        processed_text,
                        return_tensors="pt",
                        truncation=True,
                        padding=True,
                        max_length=512
                    ).to(self.device)
                    
                    # Predict emotion
                    with torch.no_grad():
                        outputs = self.bert_va_model(**inputs)
                        va_pred = outputs['logits'].cpu().numpy()[0]
                        valence, arousal = va_pred[0], va_pred[1]
                except Exception as e:
                    self.logger.warning(f"Error predicting emotion for section {i}: {e}")
                    valence, arousal = 0.0, 0.0
            else:
                # Use default emotion values
                valence, arousal = 0.0, 0.0
            
            processed_sections.append({
                'text': processed_text,
                'section_id': i,
                'valence': valence,
                'arousal': arousal,
                'emotion': self._classify_emotion(valence, arousal)
            })
        
        return processed_sections
    
    def _classify_emotion(self, valence: float, arousal: float) -> str:
        """
        Classify emotion based on valence and arousal.
        
        Args:
            valence: Valence value
            arousal: Arousal value
            
        Returns:
            Emotion classification string
        """
        if valence >= 0.5 and arousal >= 0.5:
            return "excited"
        elif valence >= 0.5 and arousal < 0.5:
            return "happy"
        elif valence < 0.5 and arousal >= 0.5:
            return "angry"
        elif valence < 0.5 and arousal < 0.5:
            return "sad"
        else:
            return "neutral"
    
    def generate_controls(self, processed_sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate musical controls from processed lyrics.
        
        Args:
            processed_sections: List of processed lyrics sections
            
        Returns:
            List of control dictionaries
        """
        self.logger.info("Generating musical controls...")
        
        # Extract VA values
        va_sequence = [(section['valence'], section['arousal']) for section in processed_sections]
        
        # Map VA to controls
        if self.mapper_model is not None:
            try:
                controls = map_va_to_controls(va_sequence, self.config['models']['mapper_path'])
            except Exception as e:
                self.logger.warning(f"Error using mapper model: {e}")
                controls = self._generate_default_controls(va_sequence)
        else:
            controls = self._generate_default_controls(va_sequence)
        
        return controls
    
    def _generate_default_controls(self, va_sequence: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
        """
        Generate default controls based on VA values.
        
        Args:
            va_sequence: List of (valence, arousal) tuples
            
        Returns:
            List of control dictionaries
        """
        controls = []
        
        for valence, arousal in va_sequence:
            # Simple rule-based control generation
            if valence >= 0:
                key_mode = "C_MAJOR"
                energy_level = 3
            else:
                key_mode = "A_MINOR"
                energy_level = 2
            
            if arousal >= 0.5:
                tempo = 140
                note_density = 4
            elif arousal >= 0:
                tempo = 120
                note_density = 3
            else:
                tempo = 80
                note_density = 2
            
            controls.append({
                'key_mode': key_mode,
                'tempo': tempo,
                'note_density': note_density,
                'energy_level': energy_level,
                'instrument_palette': 'PIANO'
            })
        
        return controls
    
    def generate_music(self, controls: List[Dict[str, Any]], bars: int = 16) -> List[int]:
        """
        Generate music tokens from controls.
        
        Args:
            controls: List of control dictionaries
            bars: Number of bars to generate
            
        Returns:
            List of generated music tokens
        """
        self.logger.info("Generating music...")
        
        if self.generator_model is not None:
            try:
                tokens = generate_tokens_from_controls(controls, bars, self.config['models']['generator_path'])
            except Exception as e:
                self.logger.warning(f"Error using generator model: {e}")
                tokens = self._generate_default_tokens(controls, bars)
        else:
            tokens = self._generate_default_tokens(controls, bars)
        
        return tokens
    
    def _generate_default_tokens(self, controls: List[Dict[str, Any]], bars: int) -> List[int]:
        """
        Generate default tokens for demo purposes.
        
        Args:
            controls: List of control dictionaries
            bars: Number of bars to generate
            
        Returns:
            List of tokens
        """
        # Simple token generation for demo
        tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * (bars * 4)  # Placeholder tokens
        return tokens
    
    def render_audio(self, tokens: List[int], output_path: str) -> bool:
        """
        Render music tokens to audio.
        
        Args:
            tokens: List of music tokens
            output_path: Path to save audio file
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info("Rendering audio...")
        
        try:
            success = render_tokens_to_wav(
                tokens=tokens,
                output_path=output_path,
                tempo=self.config['generation']['temperature'],
                soundfont_path=self.config['rendering']['soundfont_path'],
                sample_rate=self.config['rendering']['sample_rate']
            )
            return success
        except Exception as e:
            self.logger.error(f"Error rendering audio: {e}")
            return False
    
    def evaluate_emotion(self, audio_path: str) -> Tuple[float, float]:
        """
        Evaluate emotion from generated audio.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (valence, arousal) predictions
        """
        self.logger.info("Evaluating emotion from audio...")
        
        if self.evaluator_model is not None:
            try:
                valence, arousal = predict_music_va(
                    audio_path,
                    self.config['models']['evaluator_path'],
                    sample_rate=self.config['evaluation']['sample_rate'],
                    n_mels=self.config['evaluation']['n_mels'],
                    n_fft=self.config['evaluation']['n_fft'],
                    hop_length=self.config['evaluation']['hop_length']
                )
                return valence, arousal
            except Exception as e:
                self.logger.warning(f"Error using evaluator model: {e}")
                return 0.0, 0.0
        else:
            return 0.0, 0.0
    
    def run_pipeline(
        self, 
        lyrics: str, 
        output_dir: str = "demo_output",
        bars: int = 16
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline.
        
        Args:
            lyrics: Input lyrics text
            output_dir: Output directory for results
            bars: Number of bars to generate
            
        Returns:
            Dictionary with pipeline results
        """
        self.logger.info("Starting lyric2music pipeline...")
        
        # Create output directory
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        # Step 1: Process lyrics
        processed_sections = self.process_lyrics(lyrics)
        
        # Step 2: Generate controls
        controls = self.generate_controls(processed_sections)
        
        # Step 3: Generate music
        tokens = self.generate_music(controls, bars)
        
        # Step 4: Save MIDI
        midi_path = output_dir / "generated_music.mid"
        if self.config['output']['save_midi']:
            try:
                save_tokens_as_midi(tokens, str(midi_path))
                self.logger.info(f"MIDI saved to {midi_path}")
            except Exception as e:
                self.logger.error(f"Error saving MIDI: {e}")
        
        # Step 5: Render audio
        audio_path = output_dir / f"generated_music.{self.config['rendering']['output_format']}"
        if self.config['output']['save_audio']:
            success = self.render_audio(tokens, str(audio_path))
            if success:
                self.logger.info(f"Audio saved to {audio_path}")
            else:
                self.logger.error("Failed to render audio")
        
        # Step 6: Evaluate emotion
        music_valence, music_arousal = 0.0, 0.0
        if self.config['output']['save_audio'] and audio_path.exists():
            music_valence, music_arousal = self.evaluate_emotion(str(audio_path))
        
        # Step 7: Compute metrics
        lyrics_va = [(section['valence'], section['arousal']) for section in processed_sections]
        music_va = [(music_valence, music_arousal)] * len(processed_sections)
        
        metrics = compute_comprehensive_metrics(lyrics_va, music_va, controls, controls)
        
        # Step 8: Save results
        results = {
            'lyrics': lyrics,
            'processed_sections': processed_sections,
            'controls': controls,
            'tokens': tokens,
            'midi_path': str(midi_path) if midi_path.exists() else None,
            'audio_path': str(audio_path) if audio_path.exists() else None,
            'music_emotion': {'valence': music_valence, 'arousal': music_arousal},
            'metrics': metrics
        }
        
        # Save metrics
        if self.config['output']['save_metrics']:
            metrics_path = output_dir / "metrics.json"
            save_json(metrics, str(metrics_path))
            self.logger.info(f"Metrics saved to {metrics_path}")
        
        # Save plots
        if self.config['output']['save_plots']:
            plot_path = output_dir / "va_timeline.png"
            plot_va_timeline(lyrics_va, music_va, str(plot_path))
            self.logger.info(f"VA timeline plot saved to {plot_path}")
        
        self.logger.info("Pipeline completed successfully!")
        return results


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description='Lyric2Music Demo')
    parser.add_argument('--lyrics', type=str, required=True,
                       help='Input lyrics text')
    parser.add_argument('--output_dir', type=str, default='demo_output',
                       help='Output directory for results')
    parser.add_argument('--config', type=str, default='configs/demo.yaml',
                       help='Path to config file')
    parser.add_argument('--bars', type=int, default=16,
                       help='Number of bars to generate')
    parser.add_argument('--emotion', type=str, default=None,
                       help='Override emotion (happy, sad, excited, calm)')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = Lyric2MusicPipeline(args.config)
    
    # Override emotion if specified
    if args.emotion:
        # Simple emotion override
        emotion_map = {
            'happy': (0.8, 0.6),
            'sad': (-0.7, -0.3),
            'excited': (0.6, 0.8),
            'calm': (0.4, -0.2)
        }
        if args.emotion in emotion_map:
            # This would require modifying the pipeline to accept emotion overrides
            pass
    
    # Run pipeline
    results = pipeline.run_pipeline(
        lyrics=args.lyrics,
        output_dir=args.output_dir,
        bars=args.bars
    )
    
    # Print results
    print("\n" + "="*50)
    print("LYRIC2MUSIC PIPELINE RESULTS")
    print("="*50)
    print(f"Input lyrics: {args.lyrics[:100]}...")
    print(f"Generated sections: {len(results['processed_sections'])}")
    print(f"Music emotion: {results['music_emotion']}")
    print(f"Metrics: {results['metrics']}")
    print(f"Output files saved to: {args.output_dir}")
    print("="*50)


if __name__ == '__main__':
    main()

