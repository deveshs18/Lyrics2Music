"""
Step-by-step script to download POP909 dataset.
The dataset is hosted on Google Drive and requires manual download.
"""

print("""
================================================================================
POP909 DATASET DOWNLOAD INSTRUCTIONS
================================================================================

The POP909 dataset is hosted on Google Drive. Follow these steps:

STEP 1: Download the dataset
----------------------------
1. Visit: https://github.com/music-x-lab/POP909-Dataset
2. Click on the Google Drive link in the README
3. Download the entire dataset (approximately 1.2 GB)
4. Extract to: D:\\Lyrics2Music\\POP909

Expected folder structure:
D:\\Lyrics2Music\\POP909\\
    ├── 001/
    │   ├── 001.mid
    │   ├── 001.wav
    │   └── ...
    ├── 002/
    └── ...

STEP 2: Verify download
------------------------
After downloading, run this script again to verify the files.

Press Enter to continue if you've already downloaded the dataset...
""")

input()

# Verify the dataset
from pathlib import Path

pop909_dir = Path("D:/Lyrics2Music/POP909")

if not pop909_dir.exists():
    print(f"❌ ERROR: POP909 directory not found at {pop909_dir}")
    print(f"   Please download and extract the dataset to this location.")
    exit(1)

# Count MIDI files
midi_files = list(pop909_dir.rglob("*.mid"))
print(f"\n✅ Found {len(midi_files)} MIDI files in POP909 dataset")

if len(midi_files) < 900:
    print(f"⚠️  WARNING: Expected ~909 files, found {len(midi_files)}")
    print(f"   Dataset may be incomplete.")
else:
    print(f"✅ Dataset appears complete!")

print(f"\nNext step: Run the preparation script")
print(f"  python scripts/prepare_pop909_data.py")
