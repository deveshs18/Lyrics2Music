#!/usr/bin/env python3
"""
Script to prepare lyrics data for training.
"""

import argparse
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import re

from src.nlp.bert_va_datamodule import preprocess_lyrics, extract_lyrics_sections


def load_lyrics_data(input_path: str) -> List[Dict[str, Any]]:
    """
    Load lyrics data from various formats.
    
    Args:
        input_path: Path to input data file
        
    Returns:
        List of lyrics data dictionaries
    """
    input_path = Path(input_path)
    
    if input_path.suffix == '.json':
        with open(input_path, 'r') as f:
            data = json.load(f)
    elif input_path.suffix == '.csv':
        df = pd.read_csv(input_path)
        data = df.to_dict('records')
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")
    
    return data


def process_lyrics_data(
    data: List[Dict[str, Any]], 
    text_field: str = 'text',
    emotion_field: str = 'emotion'
) -> List[Dict[str, Any]]:
    """
    Process lyrics data for training.
    
    Args:
        data: List of raw data dictionaries
        text_field: Name of text field
        emotion_field: Name of emotion field
        
    Returns:
        List of processed data dictionaries
    """
    processed_data = []
    
    for item in data:
        if text_field not in item:
            continue
        
        text = item[text_field]
        
        # Extract sections
        sections = extract_lyrics_sections(text)
        
        # Process each section
        for section in sections:
            processed_text = preprocess_lyrics(section)
            
            # Extract emotion information
            if emotion_field in item:
                emotion = item[emotion_field]
                valence, arousal = map_emotion_to_va(emotion)
            else:
                # Default neutral emotion
                valence, arousal = 0.0, 0.0
            
            processed_data.append({
                'text': processed_text,
                'va': [valence, arousal],
                'emotion': emotion if emotion_field in item else 'neutral'
            })
    
    return processed_data


def map_emotion_to_va(emotion: str) -> tuple:
    """
    Map emotion string to valence-arousal values.
    
    Args:
        emotion: Emotion string
        
    Returns:
        Tuple of (valence, arousal) values
    """
    emotion_map = {
        'happy': (0.8, 0.6),
        'sad': (-0.7, -0.3),
        'excited': (0.6, 0.8),
        'calm': (0.4, -0.2),
        'angry': (-0.8, 0.7),
        'fear': (-0.5, 0.6),
        'surprise': (0.7, 0.9),
        'disgust': (-0.6, 0.3),
        'neutral': (0.0, 0.0)
    }
    
    emotion_lower = emotion.lower()
    for key, value in emotion_map.items():
        if key in emotion_lower:
            return value
    
    return (0.0, 0.0)  # Default neutral


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Prepare lyrics data for training')
    parser.add_argument('--input', type=str, required=True,
                       help='Input data file path')
    parser.add_argument('--output', type=str, required=True,
                       help='Output data file path')
    parser.add_argument('--text_field', type=str, default='text',
                       help='Name of text field in input data')
    parser.add_argument('--emotion_field', type=str, default='emotion',
                       help='Name of emotion field in input data')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.input}...")
    data = load_lyrics_data(args.input)
    print(f"Loaded {len(data)} items")
    
    # Process data
    print("Processing lyrics data...")
    processed_data = process_lyrics_data(
        data, 
        text_field=args.text_field,
        emotion_field=args.emotion_field
    )
    print(f"Processed {len(processed_data)} sections")
    
    # Save processed data
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(processed_data, f, indent=2)
    
    print(f"Processed data saved to {args.output}")


if __name__ == '__main__':
    main()

