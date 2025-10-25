#!/usr/bin/env python3
"""
Script to render MIDI files to audio.
"""

import argparse
from pathlib import Path
from typing import List

from src.render.synth import AudioRenderer


def render_midi_files(
    midi_files: List[str], 
    output_dir: str,
    soundfont_path: str = "data/soundfonts/GeneralUser.sf2",
    sample_rate: int = 22050,
    output_format: str = "wav"
) -> None:
    """
    Render multiple MIDI files to audio.
    
    Args:
        midi_files: List of MIDI file paths
        output_dir: Output directory for audio files
        soundfont_path: Path to SoundFont file
        sample_rate: Audio sample rate
        output_format: Output audio format
    """
    # Initialize renderer
    renderer = AudioRenderer(
        soundfont_path=soundfont_path,
        sample_rate=sample_rate,
        output_format=output_format
    )
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Render files
    results = renderer.batch_render(midi_files, output_dir)
    
    # Print results
    successful = sum(results)
    total = len(results)
    
    print(f"Successfully rendered {successful}/{total} files")
    print(f"Audio files saved to {output_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Render MIDI files to audio')
    parser.add_argument('--midi_files', type=str, nargs='+', required=True,
                       help='MIDI files to render')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for audio files')
    parser.add_argument('--soundfont', type=str, default='data/soundfonts/GeneralUser.sf2',
                       help='Path to SoundFont file')
    parser.add_argument('--sample_rate', type=int, default=22050,
                       help='Audio sample rate')
    parser.add_argument('--format', type=str, default='wav',
                       help='Output audio format')
    
    args = parser.parse_args()
    
    # Render MIDI files
    render_midi_files(
        midi_files=args.midi_files,
        output_dir=args.output_dir,
        soundfont_path=args.soundfont,
        sample_rate=args.sample_rate,
        output_format=args.format
    )


if __name__ == '__main__':
    main()

