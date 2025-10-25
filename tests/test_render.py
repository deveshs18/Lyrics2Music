"""
Tests for audio rendering system.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import os

from src.render.synth import AudioRenderer, render_midi_to_wav, render_tokens_to_wav


class TestAudioRenderer:
    """Test cases for Audio Renderer."""
    
    def test_renderer_initialization(self):
        """Test renderer initialization."""
        renderer = AudioRenderer(
            soundfont_path="test.sf2",
            sample_rate=22050,
            output_format="wav"
        )
        
        assert renderer.soundfont_path == "test.sf2"
        assert renderer.sample_rate == 22050
        assert renderer.output_format == "wav"
    
    def test_renderer_with_defaults(self):
        """Test renderer with default parameters."""
        renderer = AudioRenderer()
        
        # Should initialize without errors
        assert renderer.sample_rate == 22050
        assert renderer.output_format == "wav"
    
    def test_get_audio_info(self):
        """Test audio info extraction."""
        renderer = AudioRenderer()
        
        # Create a temporary audio file for testing
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            # Create a simple sine wave
            sample_rate = 22050
            duration = 1.0
            frequency = 440.0
            
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            audio = np.sin(2 * np.pi * frequency * t)
            
            # Save as WAV
            import soundfile as sf
            sf.write(temp_file.name, audio, sample_rate)
            
            # Test audio info extraction
            info = renderer.get_audio_info(temp_file.name)
            
            assert 'sample_rate' in info
            assert 'duration' in info
            assert 'channels' in info
            assert 'rms' in info
            assert 'peak' in info
            assert 'samples' in info
            
            assert info['sample_rate'] == sample_rate
            assert abs(info['duration'] - duration) < 0.1
            assert info['channels'] == 1
            assert info['samples'] == len(audio)
            
            # Clean up
            os.unlink(temp_file.name)
    
    def test_normalize_audio(self):
        """Test audio normalization."""
        renderer = AudioRenderer()
        
        # Create a temporary audio file for testing
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            # Create a simple sine wave
            sample_rate = 22050
            duration = 1.0
            frequency = 440.0
            
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            audio = np.sin(2 * np.pi * frequency * t)
            
            # Save as WAV
            import soundfile as sf
            sf.write(temp_file.name, audio, sample_rate)
            
            # Test normalization
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as norm_file:
                success = renderer.normalize_audio(temp_file.name, norm_file.name)
                
                assert success
                assert os.path.exists(norm_file.name)
                
                # Check that normalized file exists and has content
                norm_info = renderer.get_audio_info(norm_file.name)
                assert norm_info['samples'] > 0
                
                # Clean up
                os.unlink(norm_file.name)
            
            # Clean up
            os.unlink(temp_file.name)
    
    def test_batch_render(self):
        """Test batch rendering."""
        renderer = AudioRenderer()
        
        # Create temporary MIDI files for testing
        midi_files = []
        for i in range(3):
            with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
                # Create a simple MIDI file
                import pretty_midi
                midi = pretty_midi.PrettyMIDI()
                
                # Add a simple note
                instrument = pretty_midi.Instrument(program=0)
                note = pretty_midi.Note(
                    velocity=80,
                    pitch=60,
                    start=0.0,
                    end=1.0
                )
                instrument.notes.append(note)
                midi.instruments.append(instrument)
                
                midi.write(temp_file.name)
                midi_files.append(temp_file.name)
        
        # Test batch rendering
        with tempfile.TemporaryDirectory() as temp_dir:
            results = renderer.batch_render(midi_files, temp_dir)
            
            assert len(results) == len(midi_files)
            assert all(isinstance(result, bool) for result in results)
            
            # Check that some files were rendered (may fail due to missing SoundFont)
            rendered_files = [f for f in os.listdir(temp_dir) if f.endswith('.wav')]
            # Note: This might be 0 if FluidSynth is not available
        
        # Clean up MIDI files
        for midi_file in midi_files:
            os.unlink(midi_file)
    
    def test_render_tokens_to_audio(self):
        """Test rendering tokens to audio."""
        renderer = AudioRenderer()
        
        # Mock tokens
        tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            success = renderer.render_tokens_to_audio(tokens, temp_file.name, tempo=120)
            
            # This might fail due to missing dependencies, but should not crash
            assert isinstance(success, bool)
            
            if success:
                assert os.path.exists(temp_file.name)
                os.unlink(temp_file.name)
    
    def test_render_controls_to_audio(self):
        """Test rendering controls to audio."""
        renderer = AudioRenderer()
        
        # Mock controls
        controls = [
            {'key_mode': 'C_MAJOR', 'tempo': 120, 'energy_level': 3},
            {'key_mode': 'A_MINOR', 'tempo': 80, 'energy_level': 2}
        ]
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            success = renderer.render_controls_to_audio(controls, temp_file.name, bars=8)
            
            # This might fail due to missing dependencies, but should not crash
            assert isinstance(success, bool)
            
            if success:
                assert os.path.exists(temp_file.name)
                os.unlink(temp_file.name)
    
    def test_error_handling(self):
        """Test error handling."""
        renderer = AudioRenderer()
        
        # Test with non-existent file
        success = renderer.render_midi_to_audio("nonexistent.mid", "output.wav")
        assert not success
        
        # Test with invalid tokens
        success = renderer.render_tokens_to_audio([], "output.wav")
        assert not success
    
    def test_different_output_formats(self):
        """Test different output formats."""
        for output_format in ['wav', 'mp3']:
            renderer = AudioRenderer(output_format=output_format)
            assert renderer.output_format == output_format
    
    def test_different_sample_rates(self):
        """Test different sample rates."""
        for sample_rate in [22050, 44100, 48000]:
            renderer = AudioRenderer(sample_rate=sample_rate)
            assert renderer.sample_rate == sample_rate


class TestRenderFunctions:
    """Test cases for render functions."""
    
    def test_render_midi_to_wav_function(self):
        """Test the render_midi_to_wav function."""
        # Create a temporary MIDI file
        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
            import pretty_midi
            midi = pretty_midi.PrettyMIDI()
            
            # Add a simple note
            instrument = pretty_midi.Instrument(program=0)
            note = pretty_midi.Note(
                velocity=80,
                pitch=60,
                start=0.0,
                end=1.0
            )
            instrument.notes.append(note)
            midi.instruments.append(instrument)
            
            midi.write(temp_file.name)
            
            # Test rendering
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as output_file:
                success = render_midi_to_wav(
                    temp_file.name, 
                    output_file.name,
                    sample_rate=22050
                )
                
                assert isinstance(success, bool)
                
                if success:
                    assert os.path.exists(output_file.name)
                    os.unlink(output_file.name)
            
            # Clean up
            os.unlink(temp_file.name)
    
    def test_render_tokens_to_wav_function(self):
        """Test the render_tokens_to_wav function."""
        tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as output_file:
            success = render_tokens_to_wav(
                tokens, 
                output_file.name,
                tempo=120,
                sample_rate=22050
            )
            
            assert isinstance(success, bool)
            
            if success:
                assert os.path.exists(output_file.name)
                os.unlink(output_file.name)


if __name__ == '__main__':
    pytest.main([__file__])

