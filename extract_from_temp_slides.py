"""
Extract patches from temp_slides folder and save to patches/cancer2
"""

import os
import sys
from pathlib import Path
from extract_patches import (
    load_slide,
    generate_tissue_mask,
    extract_patch,
    is_tissue_patch,
    compute_patch_hash,
    append_patch_metadata,
    update_processed_slide_status,
    log_failure,
    ensure_directories,
    initialize_csv,
)
import numpy as np
from tqdm import tqdm

# Configuration
TEMP_SLIDES_DIR = "temp_slides"
OUTPUT_PATCH_DIR = "patches/cancer2"
METADATA_ROOT = "metadata"
LOGS_ROOT = "logs"

PATCH_SIZE = 224
STRIDE = 224
TISSUE_THRESHOLD = 0.35
MAX_PATCHES_PER_SLIDE = 500
MASK_LEVEL = 6

# Setup paths
patch_metadata_csv = os.path.join(METADATA_ROOT, "patch_metadata_temp.csv")
processed_slides_csv = os.path.join(METADATA_ROOT, "processed_slides_temp.csv")
failed_slides_log = os.path.join(LOGS_ROOT, "failed_slides_temp.log")
preview_output_dir = os.path.join(LOGS_ROOT, "visualizations_temp")

# Ensure directories exist
ensure_directories([OUTPUT_PATCH_DIR, METADATA_ROOT, LOGS_ROOT, preview_output_dir])


def load_existing_hashes(metadata_path):
    """Load existing patch hashes to avoid duplicates"""
    if not os.path.exists(metadata_path):
        return set()
    try:
        import pandas as pd
        df = pd.read_csv(metadata_path, usecols=["patch_hash"], dtype={"patch_hash": str})
        return set(df["patch_hash"].dropna().astype(str).tolist())
    except Exception:
        return set()


def process_slide_temp(slide_path, output_base_dir):
    """Extract patches from a single SVS slide"""
    slide_name = os.path.splitext(os.path.basename(slide_path))[0]
    
    slide_output_dir = os.path.join(output_base_dir, slide_name)
    ensure_directories([slide_output_dir])

    update_processed_slide_status(
        processed_slides_csv,
        slide_name,
        slide_path,
        "cancer2",
        patch_count=0,
        status="processing",
        notes="Started extraction from temp_slides",
    )

    try:
        print(f"\nLoading slide: {slide_name}")
        slide = load_slide(slide_path)
        width, height = slide.dimensions
        print(f"  Slide dimensions: {width}x{height}")

        # Generate tissue mask
        print(f"  Generating tissue mask (level {MASK_LEVEL})...")
        mask = generate_tissue_mask(slide, mask_level=MASK_LEVEL)
        mask_h, mask_w = mask.shape
        scale_x = width / float(mask_w)
        scale_y = height / float(mask_h)

        # Generate position lists
        x_positions = list(range(0, width - PATCH_SIZE + 1, STRIDE))
        y_positions = list(range(0, height - PATCH_SIZE + 1, STRIDE))

        if not x_positions or not y_positions:
            raise RuntimeError("Slide dimensions are smaller than patch size.")

        existing_hashes = load_existing_hashes(patch_metadata_csv)
        patch_count = 0

        print(f"  Extracting patches (max {MAX_PATCHES_PER_SLIDE})...")
        for y in tqdm(y_positions, desc=f"{slide_name} rows", unit="row"):
            for x in x_positions:
                # Check mask region
                mask_x = int(x / scale_x)
                mask_y = int(y / scale_y)
                mask_w_region = max(1, int(np.ceil(PATCH_SIZE / scale_x)))
                mask_h_region = max(1, int(np.ceil(PATCH_SIZE / scale_y)))

                if mask_x + mask_w_region > mask_w:
                    mask_w_region = mask_w - mask_x
                if mask_y + mask_h_region > mask_h:
                    mask_h_region = mask_h - mask_y
                if mask_w_region <= 0 or mask_h_region <= 0:
                    continue

                mask_region = mask[mask_y:mask_y + mask_h_region, mask_x:mask_x + mask_w_region]
                tissue_ratio = np.count_nonzero(mask_region) / float(mask_region.size)

                if tissue_ratio < TISSUE_THRESHOLD:
                    continue

                # Extract and validate patch
                patch = extract_patch(slide, x, y, PATCH_SIZE)
                keep, actual_ratio = is_tissue_patch(patch, TISSUE_THRESHOLD)
                if not keep:
                    continue

                # Check for duplicates
                patch_hash = compute_patch_hash(patch)
                if patch_hash in existing_hashes:
                    continue

                existing_hashes.add(patch_hash)
                patch_count += 1

                # Save patch
                patch_filename = f"{slide_name}_x{x}_y{y}.png"
                output_path = os.path.join(slide_output_dir, patch_filename)
                patch.save(output_path, format="PNG")

                # Save metadata
                from datetime import datetime
                metadata_row = {
                    "patch_filename": patch_filename,
                    "slide_name": slide_name,
                    "x_coordinate": x,
                    "y_coordinate": y,
                    "tissue_percentage": round(float(actual_ratio), 4),
                    "patch_hash": patch_hash,
                    "class_label": "cancer2",
                    "extraction_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                }
                append_patch_metadata(patch_metadata_csv, metadata_row)

                if patch_count >= MAX_PATCHES_PER_SLIDE:
                    break
            if patch_count >= MAX_PATCHES_PER_SLIDE:
                break

        # Update status
        update_processed_slide_status(
            processed_slides_csv,
            slide_name,
            slide_path,
            "cancer2",
            patch_count=patch_count,
            status="completed",
            notes=f"Extraction successful - {patch_count} patches extracted",
        )

        slide.close()
        print(f"  Extracted {patch_count} patches")
        return patch_count

    except Exception as error:
        print(f"  ERROR: {error}")
        log_failure(failed_slides_log, slide_path, error)
        update_processed_slide_status(
            processed_slides_csv,
            slide_name,
            slide_path,
            "cancer2",
            patch_count=0,
            status="failed",
            notes=str(error),
        )
        return 0


def main():
    print("=" * 60)
    print("Extracting patches from temp_slides folder")
    print("=" * 60)

    # Find all SVS files in temp_slides
    if not os.path.exists(TEMP_SLIDES_DIR):
        print(f"ERROR: {TEMP_SLIDES_DIR} directory not found!")
        sys.exit(1)

    svs_files = []
    for file in os.listdir(TEMP_SLIDES_DIR):
        if file.lower().endswith(".svs"):
            svs_files.append(os.path.join(TEMP_SLIDES_DIR, file))

    if not svs_files:
        print(f"ERROR: No .svs files found in {TEMP_SLIDES_DIR}")
        sys.exit(1)

    print(f"\nFound {len(svs_files)} SVS files to process:")
    for f in svs_files:
        print(f"  - {os.path.basename(f)}")

    # Process each slide
    total_patches = 0
    for slide_path in svs_files:
        patches = process_slide_temp(slide_path, OUTPUT_PATCH_DIR)
        total_patches += patches

    print("\n" + "=" * 60)
    print(f"Extraction complete!")
    print(f"Total patches extracted: {total_patches}")
    print(f"Patches saved to: {OUTPUT_PATCH_DIR}")
    print(f"Metadata saved to: {patch_metadata_csv}")
    print("=" * 60)


if __name__ == "__main__":
    main()
