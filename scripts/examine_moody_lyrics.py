#!/usr/bin/env python3
"""Examine MoodyLyrics Excel file structure."""

import pandas as pd
from pathlib import Path

def examine_moody_lyrics():
    """Examine the structure of MoodyLyrics Excel file."""
    input_file = Path("MoodyLyrics/MoodyLyrics/ml_balanced.xlsx")
    
    print(f"Examining {input_file}...")
    
    # Read with different parameters to understand structure
    print("\n=== Reading with default parameters ===")
    df = pd.read_excel(input_file)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    
    print("\n=== Reading with header=1 ===")
    df2 = pd.read_excel(input_file, header=1)
    print(f"Shape: {df2.shape}")
    print(f"Columns: {list(df2.columns)}")
    print("\nFirst few rows:")
    print(df2.head())
    
    print("\n=== Reading with header=2 ===")
    df3 = pd.read_excel(input_file, header=2)
    print(f"Shape: {df3.shape}")
    print(f"Columns: {list(df3.columns)}")
    print("\nFirst few rows:")
    print(df3.head())
    
    print("\n=== Reading with no header ===")
    df4 = pd.read_excel(input_file, header=None)
    print(f"Shape: {df4.shape}")
    print("\nFirst 10 rows:")
    print(df4.head(10))

if __name__ == "__main__":
    examine_moody_lyrics()

