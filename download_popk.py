"""
Download Pop-K dataset from Zenodo.
This script provides instructions and verification for the Pop-K dataset.
"""

print("""
================================================================================
POP-K DATASET DOWNLOAD INSTRUCTIONS
================================================================================

The Pop-K dataset contains 305,815 modern pop music files (8-bar segments).
It's hosted on Zenodo and requires manual download.

STEP 1: Download the dataset
----------------------------
1. Open your browser and visit:
   https://zenodo.org/records/14504945

2. On the Zenodo page, look for the "Files" section

3. Click the download button for the main dataset file
   (Should be named something like "Pop-K.zip" or "pop-k-midi.zip")
   Size: ~2-3 GB

4. Save to: D:\Lyrics2Music\downloads\

5. Extract the ZIP file to: D:\Lyrics2Music\Pop-K\

Expected folder structure after extraction:
D:\Lyrics2Music\Pop-K\
    ├── (MIDI files or subfolders with MIDI files)
    └── ...

STEP 2: Verify download
------------------------
After downloading and extracting, run this script again to verify.

Press Enter to continue if you've already downloaded the dataset...
""")

input()

# Verify the dataset
from pathlib import Path

popk_dir = Path("D:/Lyrics2Music/Pop-K")

if not popk_dir.exists():
    print(f"❌ ERROR: Pop-K directory not found at {popk_dir}")
    print(f"   Please download and extract the dataset to this location.")
    print(f"\nAlternative: If you extracted to a different location,")
    print(f"   you can specify it when running the preparation script:")
    print(f"   python scripts/prepare_popk_data.py --popk_dir 'your/path/here'")
    exit(1)

# Count MIDI files
midi_files = list(popk_dir.rglob("*.mid")) + list(popk_dir.rglob("*.midi"))
print(f"\n✅ Found {len(midi_files)} MIDI files in Pop-K dataset")

if len(midi_files) < 100000:
    print(f"⚠️  WARNING: Expected ~305,000 files, found {len(midi_files)}")
    print(f"   Dataset may be incomplete or in a different format.")
    print(f"   Check the Zenodo page for the correct download.")
else:
    print(f"✅ Dataset appears complete!")

print(f"\nNext steps:")
print(f"  1. Create preparation script: I'll create this for you")
print(f"  2. Run: python scripts/prepare_popk_data.py")
print(f"  3. Combine with other datasets")
