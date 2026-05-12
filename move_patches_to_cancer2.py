"""
Move extracted patches from patches/cancer to patches/cancer2
This script should be run after patch extraction is complete
"""

import os
import shutil
from pathlib import Path

SOURCE_DIR = "patches/cancer"
TARGET_DIR = "patches/cancer2"

def move_patches():
    """Move all patch folders from cancer to cancer2"""
    
    if not os.path.exists(SOURCE_DIR):
        print(f"ERROR: {SOURCE_DIR} does not exist")
        return False
    
    # Create target directory if it doesn't exist
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    # Get all slide folders from cancer directory
    slide_dirs = [d for d in os.listdir(SOURCE_DIR) 
                  if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    print(f"Found {len(slide_dirs)} slide directories to move")
    
    moved_count = 0
    for slide_dir in slide_dirs:
        src = os.path.join(SOURCE_DIR, slide_dir)
        dst = os.path.join(TARGET_DIR, slide_dir)
        
        try:
            # Move the directory
            if os.path.exists(dst):
                print(f"Skipping {slide_dir} (already exists in target)")
            else:
                shutil.move(src, dst)
                print(f"Moved: {slide_dir}")
                moved_count += 1
        except Exception as e:
            print(f"ERROR moving {slide_dir}: {e}")
    
    print(f"\nMove complete! Moved {moved_count} directories")
    print(f"Patches are now in: {TARGET_DIR}")
    
    # Update metadata to reflect cancer2 label
    update_metadata_labels()
    
    return True


def update_metadata_labels():
    """Update the processed_slides.csv to change label from cancer to cancer2"""
    import pandas as pd
    
    processed_file = "metadata/processed_slides.csv"
    
    if not os.path.exists(processed_file):
        print("No processed_slides.csv found to update")
        return
    
    try:
        df = pd.read_csv(processed_file, dtype=str)
        df['label'] = df['label'].replace('cancer', 'cancer2')
        df.to_csv(processed_file, index=False)
        print("Updated metadata labels to cancer2")
    except Exception as e:
        print(f"Error updating metadata: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Moving patches to cancer2 directory")
    print("=" * 60)
    
    move_patches()
    
    print("=" * 60)
