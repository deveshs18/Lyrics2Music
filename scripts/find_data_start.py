#!/usr/bin/env python3
"""Find where the actual data starts in MoodyLyrics Excel file."""

import pandas as pd
from pathlib import Path

def find_data_start():
    """Find where the actual data starts."""
    input_file = Path("MoodyLyrics/MoodyLyrics/ml_balanced.xlsx")
    
    print(f"Examining {input_file}...")
    
    # Read with no header to see all rows
    df = pd.read_excel(input_file, header=None)
    print(f"Total rows: {len(df)}")
    
    # Look for potential headers
    print("\n=== Looking for potential headers ===")
    for i in range(20):
        row = df.iloc[i]
        print(f"Row {i}: {list(row.values)}")
    
    # Look for rows that might contain 'lyrics', 'valence', 'arousal'
    print("\n=== Looking for data rows ===")
    for i in range(50):
        row = df.iloc[i]
        row_str = ' '.join([str(x) for x in row.values if pd.notna(x)]).lower()
        if any(keyword in row_str for keyword in ['lyrics', 'valence', 'arousal', 'song', 'artist']):
            print(f"Row {i}: {list(row.values)}")
    
    # Look for rows with actual data (not NaN)
    print("\n=== Looking for rows with actual data ===")
    for i in range(50):
        row = df.iloc[i]
        non_nan_count = sum(1 for x in row.values if pd.notna(x))
        if non_nan_count >= 3:  # At least 3 non-NaN values
            print(f"Row {i} ({non_nan_count} non-NaN): {list(row.values)}")

if __name__ == "__main__":
    find_data_start()

