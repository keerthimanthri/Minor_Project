import argparse
import csv
import hashlib
import os
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from openslide import OpenSlide, OpenSlideUnsupportedFormatError
from tqdm import tqdm

# Optional OpenSlide DLL directory for Windows installs
OPENSLIDE_BIN_PATH = r"C:\openslide\bin"
if hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(OPENSLIDE_BIN_PATH)
    except OSError:
        pass


def ensure_directories(directories):
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Extract tissue-rich patches from thyroid whole-slide images and save metadata for future deep learning."
    )

    parser.add_argument(
        "--cancer-source",
        type=str,
        required=True,
        help="Root directory for cancer SVS slides (raw_svs).",
    )
    parser.add_argument(
        "--normal-source",
        type=str,
        required=True,
        help="Root directory for normal SVS slides (normal_svs).",
    )
    parser.add_argument(
        "--patch-root",
        type=str,
        default="patches",
        help="Root output directory for extracted patches.",
    )
    parser.add_argument(
        "--metadata-root",
        type=str,
        default="metadata",
        help="Root folder for metadata and slide tracking files.",
    )
    parser.add_argument(
        "--logs-root",
        type=str,
        default="logs",
        help="Root folder for logs and visualizations.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=224,
        help="Patch width and height in pixels.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=224,
        help="Patch extraction stride in pixels.",
    )
    parser.add_argument(
        "--tissue-threshold",
        type=float,
        default=0.35,
        help="Minimum tissue ratio required to save a patch (0.0-1.0).",
    )
    parser.add_argument(
        "--max-patches-per-slide",
        type=int,
        default=0,
        help="Maximum number of patches to save per slide. Use 0 for no limit.",
    )
    parser.add_argument(
        "--mask-level",
        type=int,
        default=6,
        help="OpenSlide level used for tissue mask generation.",
    )
    parser.add_argument(
        "--save-mask-preview",
        action="store_true",
        help="Save a tissue mask preview image for each slide.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip slides already marked completed in processed_slides.csv.",
    )

    return parser.parse_args()


def load_slide(slide_path):
    try:
        return OpenSlide(slide_path)
    except OpenSlideUnsupportedFormatError as error:
        raise RuntimeError(f"Unsupported slide format: {slide_path}") from error
    except Exception as error:
        raise RuntimeError(f"Failed to open slide {slide_path}: {error}") from error


def generate_tissue_mask(slide, mask_level=6, closure_kernel=7):
    if mask_level >= slide.level_count:
        mask_level = slide.level_count - 1

    thumbnail = slide.read_region((0, 0), mask_level, slide.level_dimensions[mask_level])
    thumbnail = thumbnail.convert("RGB")
    thumbnail_np = np.array(thumbnail)
    gray = cv2.cvtColor(thumbnail_np, cv2.COLOR_RGB2GRAY)

    _, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue_mask = cv2.bitwise_not(otsu_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closure_kernel, closure_kernel))
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    tissue_mask = cv2.dilate(tissue_mask, kernel, iterations=1)

    binary_mask = (tissue_mask > 0).astype(np.uint8)
    return binary_mask


def compute_patch_hash(patch_image):
    if isinstance(patch_image, Image.Image):
        patch_bytes = patch_image.tobytes()
    else:
        patch_bytes = np.asarray(patch_image).tobytes()
    return hashlib.md5(patch_bytes).hexdigest()


def initialize_csv(path, fieldnames):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()


def load_existing_hashes(metadata_path):
    if not os.path.exists(metadata_path):
        return set()

    try:
        df = pd.read_csv(metadata_path, usecols=["patch_hash"], dtype={"patch_hash": str})
        return set(df["patch_hash"].dropna().astype(str).tolist())
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return set()
    except Exception as error:
        raise RuntimeError(f"Unable to read patch metadata: {error}") from error


def append_patch_metadata(metadata_path, row):
    fieldnames = [
        "patch_filename",
        "slide_name",
        "x_coordinate",
        "y_coordinate",
        "tissue_percentage",
        "patch_hash",
        "class_label",
        "extraction_timestamp",
    ]
    initialize_csv(metadata_path, fieldnames)
    with open(metadata_path, mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writerow(row)


def load_processed_slide_status(processed_path):
    if not os.path.exists(processed_path):
        return {}

    try:
        df = pd.read_csv(processed_path, dtype=str)
        return {row["slide_name"]: row.to_dict() for _, row in df.iterrows()}
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return {}
    except Exception as error:
        raise RuntimeError(f"Unable to read processed slides file: {error}") from error


def update_processed_slide_status(processed_path, slide_name, source_path, label, patch_count, status, notes=""):
    fieldnames = [
        "slide_name",
        "source_path",
        "label",
        "extraction_timestamp",
        "total_patches",
        "status",
        "notes",
    ]
    initialize_csv(processed_path, fieldnames)

    try:
        existing = pd.read_csv(processed_path, dtype=str)
    except pd.errors.EmptyDataError:
        existing = pd.DataFrame(columns=fieldnames)

    existing = existing[existing["slide_name"] != slide_name]
    new_row = {
        "slide_name": slide_name,
        "source_path": source_path,
        "label": label,
        "extraction_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "total_patches": str(patch_count),
        "status": status,
        "notes": notes,
    }
    existing = pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True)
    existing.to_csv(processed_path, index=False)


def log_failure(log_path, slide_path, error):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    message = f"{timestamp}\t{slide_path}\t{type(error).__name__}\t{error}\n"
    with open(log_path, mode="a", encoding="utf-8") as log_file:
        log_file.write(message)


def is_tissue_patch(patch_image, threshold):
    patch_np = np.array(patch_image)
    gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
    tissue_pixels = np.sum(gray < 220)
    tissue_ratio = tissue_pixels / gray.size
    return tissue_ratio >= threshold, tissue_ratio


def extract_patch(slide, x, y, patch_size):
    patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
    return patch


def visualize_tissue_mask(slide_name, mask, output_path, patch_coords=None):
    canvas = (mask * 255).astype(np.uint8)
    canvas_color = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    overlay = cv2.applyColorMap(canvas, cv2.COLORMAP_JET)
    preview = cv2.addWeighted(overlay, 0.6, canvas_color, 0.4, 0)

    if patch_coords:
        for x, y in patch_coords[:200]:
            cv2.circle(preview, (x, y), 2, (255, 255, 255), -1)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, preview)


def get_slide_paths(source_dir, label):
    slides = []
    for root, _, files in os.walk(source_dir):
        for filename in files:
            if filename.lower().endswith(".svs"):
                slides.append((os.path.join(root, filename), label))
    return slides


def preprocess_patch_for_resnet(patch_image, target_size=(224, 224)):
    if patch_image.size != target_size:
        patch_image = patch_image.resize(target_size, Image.BILINEAR)
    array = np.asarray(patch_image).astype(np.float32)
    array = array[..., ::-1]
    array[..., 0] -= 103.939
    array[..., 1] -= 116.779
    array[..., 2] -= 123.68
    return array


def process_slide(slide_path, label, args, processed_index, existing_hashes):
    slide_name = os.path.splitext(os.path.basename(slide_path))[0]
    if args.resume and processed_index.get(slide_name, {}).get("status") == "completed":
        print(f"Skipping already completed slide: {slide_name}")
        return 0

    slide_output_dir = os.path.join(args.patch_root, label, slide_name)
    ensure_directories([
        slide_output_dir,
        args.metadata_root,
        args.logs_root,
        args.preview_output_dir,
    ])

    update_processed_slide_status(
        args.processed_slides_csv,
        slide_name,
        slide_path,
        label,
        patch_count=0,
        status="processing",
        notes="Started extraction",
    )

    try:
        slide = load_slide(slide_path)
        width, height = slide.dimensions
        mask = generate_tissue_mask(slide, mask_level=args.mask_level)
        mask_h, mask_w = mask.shape
        scale_x = width / float(mask_w)
        scale_y = height / float(mask_h)

        x_positions = list(range(0, width - args.patch_size + 1, args.stride))
        y_positions = list(range(0, height - args.patch_size + 1, args.stride))

        if not x_positions or not y_positions:
            raise RuntimeError("Slide dimensions are smaller than patch size.")

        patch_count = 0
        preview_coords = []

        for y in tqdm(y_positions, desc=f"{slide_name} rows", unit="row"):
            for x in x_positions:
                mask_x = int(x / scale_x)
                mask_y = int(y / scale_y)
                mask_w_region = max(1, int(np.ceil(args.patch_size / scale_x)))
                mask_h_region = max(1, int(np.ceil(args.patch_size / scale_y)))

                if mask_x + mask_w_region > mask_w:
                    mask_w_region = mask_w - mask_x
                if mask_y + mask_h_region > mask_h:
                    mask_h_region = mask_h - mask_y
                if mask_w_region <= 0 or mask_h_region <= 0:
                    continue

                mask_region = mask[mask_y:mask_y + mask_h_region, mask_x:mask_x + mask_w_region]
                tissue_ratio = np.count_nonzero(mask_region) / float(mask_region.size)

                if tissue_ratio < args.tissue_threshold:
                    continue

                patch = extract_patch(slide, x, y, args.patch_size)
                keep, actual_ratio = is_tissue_patch(patch, args.tissue_threshold)
                if not keep:
                    continue

                patch_hash = compute_patch_hash(patch)
                if patch_hash in existing_hashes:
                    continue

                existing_hashes.add(patch_hash)
                patch_count += 1
                preview_coords.append((int(mask_x), int(mask_y)))

                patch_filename = f"{slide_name}_x{x}_y{y}.png"
                output_path = os.path.join(slide_output_dir, patch_filename)
                patch.save(output_path, format="PNG")

                metadata_row = {
                    "patch_filename": patch_filename,
                    "slide_name": slide_name,
                    "x_coordinate": x,
                    "y_coordinate": y,
                    "tissue_percentage": round(float(actual_ratio), 4),
                    "patch_hash": patch_hash,
                    "class_label": label,
                    "extraction_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                }
                append_patch_metadata(args.patch_metadata_csv, metadata_row)

                if args.max_patches_per_slide > 0 and patch_count >= args.max_patches_per_slide:
                    break
            if args.max_patches_per_slide > 0 and patch_count >= args.max_patches_per_slide:
                break

        if args.save_mask_preview:
            preview_path = os.path.join(args.preview_output_dir, f"{slide_name}_mask_preview.png")
            visualize_tissue_mask(slide_name, mask, preview_path, patch_coords=preview_coords)

        update_processed_slide_status(
            args.processed_slides_csv,
            slide_name,
            slide_path,
            label,
            patch_count=patch_count,
            status="completed",
            notes="Extraction successful",
        )

        slide.close()
        return patch_count

    except Exception as error:
        log_failure(args.failed_slides_log, slide_path, error)
        update_processed_slide_status(
            args.processed_slides_csv,
            slide_name,
            slide_path,
            label,
            patch_count=0,
            status="failed",
            notes=str(error),
        )
        return 0


def main():
    args = parse_arguments()
    args.patch_metadata_csv = os.path.join(args.metadata_root, "patch_metadata.csv")
    args.processed_slides_csv = os.path.join(args.metadata_root, "processed_slides.csv")
    args.failed_slides_log = os.path.join(args.logs_root, "failed_slides.log")
    args.preview_output_dir = os.path.join(args.logs_root, "visualizations")

    ensure_directories([
        args.patch_root,
        args.metadata_root,
        args.logs_root,
        args.preview_output_dir,
    ])

    cancer_slides = get_slide_paths(args.cancer_source, "cancer")
    normal_slides = get_slide_paths(args.normal_source, "normal")
    slides = cancer_slides + normal_slides

    if not slides:
        raise RuntimeError("No .svs slides found in the provided source directories.")

    existing_hashes = load_existing_hashes(args.patch_metadata_csv)
    processed_index = load_processed_slide_status(args.processed_slides_csv)

    total_patches = 0
    for slide_path, label in slides:
        extracted = process_slide(slide_path, label, args, processed_index, existing_hashes)
        total_patches += extracted

    print(f"\nPatch extraction complete. Total patches extracted: {total_patches}")


if __name__ == "__main__":
    main()
