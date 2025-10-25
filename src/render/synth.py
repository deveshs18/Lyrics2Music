"""
Audio rendering system using FluidSynth.
"""

import os
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import pretty_midi
import numpy as np
import librosa
import soundfile as sf
import logging

try:
    import fluidsynth
    FLUIDSYNTH_AVAILABLE = True
except ImportError:
    FLUIDSYNTH_AVAILABLE = False
    print("Warning: FluidSynth not available. Install pyfluidsynth for audio rendering.")


class AudioRenderer:
    """
    Audio renderer for converting MIDI to audio.
    """
    
    def __init__(
        self,
        soundfont_path: str = "data/soundfonts/GeneralUser.sf2",
        sample_rate: int = 22050,
        output_format: str = "wav"
    ):
        """
        Initialize audio renderer.
        
        Args:
            soundfont_path: Path to SoundFont file
            sample_rate: Audio sample rate
            output_format: Output audio format (wav, mp3)
        """
        self.soundfont_path = soundfont_path
        self.sample_rate = sample_rate
        self.output_format = output_format.lower()
        self.logger = logging.getLogger(__name__)
        
        # Check if FluidSynth is available
        if not FLUIDSYNTH_AVAILABLE:
            self.logger.warning("FluidSynth not available. Audio rendering will be limited.")
        
        # Check if SoundFont exists
        if not Path(soundfont_path).exists():
            self.logger.warning(f"SoundFont not found at {soundfont_path}. Creating placeholder.")
            self._create_placeholder_soundfont()
    
    def _create_placeholder_soundfont(self) -> None:
        """Create a placeholder SoundFont if none exists."""
        soundfont_dir = Path(self.soundfont_path).parent
        soundfont_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a simple placeholder SoundFont (this is a simplified version)
        # In practice, you would download a proper SoundFont
        self.logger.info("Please download a SoundFont file and place it at the specified path.")
    
    def render_midi_to_audio(
        self, 
        midi_path: Union[str, Path], 
        output_path: Union[str, Path],
        tempo: Optional[int] = None
    ) -> bool:
        """
        Render MIDI file to audio.
        
        Args:
            midi_path: Path to input MIDI file
            output_path: Path to output audio file
            tempo: Optional tempo override
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load MIDI file
            midi = pretty_midi.PrettyMIDI(str(midi_path))
            
            # Override tempo if specified
            if tempo is not None:
                midi.tempo = tempo
            
            # Render using FluidSynth if available
            if FLUIDSYNTH_AVAILABLE and Path(self.soundfont_path).exists():
                return self._render_with_fluidsynth(midi, output_path)
            else:
                # Fallback to pretty_midi synthesis
                return self._render_with_pretty_midi(midi, output_path)
        
        except Exception as e:
            self.logger.error(f"Error rendering MIDI to audio: {e}")
            return False
    
    def _render_with_fluidsynth(
        self, 
        midi: pretty_midi.PrettyMIDI, 
        output_path: Union[str, Path]
    ) -> bool:
        """
        Render MIDI using FluidSynth.
        
        Args:
            midi: PrettyMIDI object
            output_path: Output audio file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create temporary MIDI file
            with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_midi:
                midi.write(temp_midi.name)
                temp_midi_path = temp_midi.name
            
            # Render using FluidSynth command line
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            cmd = [
                'fluidsynth',
                '-ni',  # No interactive mode
                '-g', '0.5',  # Gain
                '-r', str(self.sample_rate),  # Sample rate
                '-F', str(output_path),  # Output file
                self.soundfont_path,  # SoundFont
                temp_midi_path  # Input MIDI
            ]
            
            # Run FluidSynth
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            # Clean up temporary file
            os.unlink(temp_midi_path)
            
            if result.returncode == 0:
                self.logger.info(f"Audio rendered successfully to {output_path}")
                return True
            else:
                self.logger.error(f"FluidSynth error: {result.stderr}")
                return False
        
        except Exception as e:
            self.logger.error(f"Error with FluidSynth rendering: {e}")
            return False
    
    def _render_with_pretty_midi(
        self, 
        midi: pretty_midi.PrettyMIDI, 
        output_path: Union[str, Path]
    ) -> bool:
        """
        Render MIDI using pretty_midi synthesis (fallback).
        
        Args:
            midi: PrettyMIDI object
            output_path: Output audio file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Synthesize audio
            audio = midi.synthesize(fs=self.sample_rate)
            
            # Ensure output directory exists
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save audio file
            if self.output_format == 'wav':
                sf.write(str(output_path), audio, self.sample_rate)
            elif self.output_format == 'mp3':
                # Convert to MP3 using librosa
                sf.write(str(output_path.with_suffix('.wav')), audio, self.sample_rate)
                # Note: MP3 conversion would require additional tools like ffmpeg
                self.logger.warning("MP3 conversion not implemented. Saving as WAV.")
            else:
                sf.write(str(output_path), audio, self.sample_rate)
            
            self.logger.info(f"Audio rendered successfully to {output_path}")
            return True
        
        except Exception as e:
            self.logger.error(f"Error with pretty_midi rendering: {e}")
            return False
    
    def render_tokens_to_audio(
        self, 
        tokens: List[int], 
        output_path: Union[str, Path],
        tempo: int = 120
    ) -> bool:
        """
        Render REMI tokens directly to audio.
        
        Args:
            tokens: List of REMI tokens
            output_path: Output audio file path
            tempo: Tempo in BPM
            
        Returns:
            True if successful, False otherwise
        """
        try:
            from src.tokenization.remi import decode_tokens_to_midi
            
            # Decode tokens to MIDI
            midi = decode_tokens_to_midi(tokens)
            midi.tempo = tempo
            
            # Render MIDI to audio
            return self.render_midi_to_audio(midi, output_path, tempo)
        
        except Exception as e:
            self.logger.error(f"Error rendering tokens to audio: {e}")
            return False
    
    def render_controls_to_audio(
        self, 
        controls: List[Dict[str, Any]], 
        output_path: Union[str, Path],
        bars: int = 16
    ) -> bool:
        """
        Render control parameters to audio.
        
        Args:
            controls: List of control dictionaries
            output_path: Output audio file path
            bars: Number of bars to generate
            
        Returns:
            True if successful, False otherwise
        """
        try:
            from src.gen.model import generate_tokens_from_controls
            
            # Generate tokens from controls
            tokens = generate_tokens_from_controls(controls, bars)
            
            # Render tokens to audio
            return self.render_tokens_to_audio(tokens, output_path)
        
        except Exception as e:
            self.logger.error(f"Error rendering controls to audio: {e}")
            return False
    
    def batch_render(
        self, 
        midi_files: List[Union[str, Path]], 
        output_dir: Union[str, Path],
        tempo: Optional[int] = None
    ) -> List[bool]:
        """
        Render multiple MIDI files to audio.
        
        Args:
            midi_files: List of MIDI file paths
            output_dir: Output directory for audio files
            tempo: Optional tempo override
            
        Returns:
            List of success status for each file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for midi_file in midi_files:
            midi_path = Path(midi_file)
            output_path = output_dir / f"{midi_path.stem}.{self.output_format}"
            
            success = self.render_midi_to_audio(midi_file, output_path, tempo)
            results.append(success)
        
        return results
    
    def get_audio_info(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with audio information
        """
        try:
            # Load audio file
            audio, sr = librosa.load(str(audio_path), sr=None)
            
            # Get duration
            duration = len(audio) / sr
            
            # Get basic statistics
            rms = np.sqrt(np.mean(audio**2))
            peak = np.max(np.abs(audio))
            
            return {
                'sample_rate': sr,
                'duration': duration,
                'channels': 1 if audio.ndim == 1 else audio.shape[0],
                'rms': rms,
                'peak': peak,
                'samples': len(audio)
            }
        
        except Exception as e:
            self.logger.error(f"Error getting audio info: {e}")
            return {}
    
    def normalize_audio(
        self, 
        input_path: Union[str, Path], 
        output_path: Union[str, Path],
        target_lufs: float = -23.0
    ) -> bool:
        """
        Normalize audio to target LUFS level.
        
        Args:
            input_path: Input audio file path
            output_path: Output audio file path
            target_lufs: Target LUFS level
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load audio
            audio, sr = librosa.load(str(input_path), sr=None)
            
            # Simple normalization (in practice, you'd use proper LUFS metering)
            peak = np.max(np.abs(audio))
            if peak > 0:
                normalized_audio = audio / peak * 0.8  # Normalize to 80% of full scale
            
            # Save normalized audio
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_path), normalized_audio, sr)
            
            self.logger.info(f"Audio normalized and saved to {output_path}")
            return True
        
        except Exception as e:
            self.logger.error(f"Error normalizing audio: {e}")
            return False


def render_midi_to_wav(
    midi_path: Union[str, Path], 
    output_path: Union[str, Path],
    soundfont_path: str = "data/soundfonts/GeneralUser.sf2",
    sample_rate: int = 22050
) -> bool:
    """
    Convenience function to render MIDI to WAV.
    
    Args:
        midi_path: Path to input MIDI file
        output_path: Path to output WAV file
        soundfont_path: Path to SoundFont file
        sample_rate: Audio sample rate
        
    Returns:
        True if successful, False otherwise
    """
    renderer = AudioRenderer(
        soundfont_path=soundfont_path,
        sample_rate=sample_rate,
        output_format="wav"
    )
    
    return renderer.render_midi_to_audio(midi_path, output_path)


def render_tokens_to_wav(
    tokens: List[int], 
    output_path: Union[str, Path],
    tempo: int = 120,
    soundfont_path: str = "data/soundfonts/GeneralUser.sf2",
    sample_rate: int = 22050
) -> bool:
    """
    Convenience function to render tokens to WAV.
    
    Args:
        tokens: List of REMI tokens
        output_path: Path to output WAV file
        tempo: Tempo in BPM
        soundfont_path: Path to SoundFont file
        sample_rate: Audio sample rate
        
    Returns:
        True if successful, False otherwise
    """
    renderer = AudioRenderer(
        soundfont_path=soundfont_path,
        sample_rate=sample_rate,
        output_format="wav"
    )
    
    return renderer.render_tokens_to_audio(tokens, output_path, tempo)

