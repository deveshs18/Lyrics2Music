#!/usr/bin/env python3
"""Debug data loading issue."""

import json
from pathlib import Path

# Load the data
data_path = Path("data/moody_lyrics")
with open(data_path, 'r') as f:
    data = json.load(f)

print(f"Data type: {type(data)}")
print(f"Data length: {len(data)}")
print(f"First sample: {data[0] if data else 'No data'}")

# Check if data has required fields
if data:
    sample = data[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Has 'text': {'text' in sample}")
    print(f"Has 'va': {'va' in sample}")
    if 'va' in sample:
        print(f"VA type: {type(sample['va'])}")
        print(f"VA value: {sample['va']}")

