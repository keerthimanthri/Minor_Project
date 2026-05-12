import argparse
import csv
import math
import os
import random
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tqdm import tqdm


def ensure_directories(paths):
    for path in paths:
        os.makedirs(path, exist_ok=True)


def setup_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    print("TensorFlow Version:", tf.__version__)
    print("Available GPUs:", gpus)

    if not gpus:
        print("WARNING: No GPU found. The pipeline will run on CPU.")
        return

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    print("GPU memory growth enabled.")


def infer_patient_id(patch_path, label):
    filename = os.path.basename(patch_path)
    folder = os.path.basename(os.path.dirname(patch_path))

    if "_x" in filename:
        return filename.split("_x")[0]
    if folder.lower() in {"cancer", "normal"}:
        return os.path.basename(os.path.dirname(os.path.dirname(patch_path)))
    return folder or label


def scan_patch_paths(patches_root):
    records = []
    for label in ["cancer"]:
        root_dir = os.path.join(patches_root, label)
        if not os.path.isdir(root_dir):
            continue

        for slide_dir, _, files in os.walk(root_dir):
            for file in files:
                if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                full_path = os.path.join(slide_dir, file)
                patient_id = infer_patient_id(full_path, label)
                records.append(
                    {
                        "patch_path": full_path,
                        "patch_name": file,
                        "label": label,
                        "patient_id": patient_id,
                    }
                )

    return sorted(records, key=lambda x: x["patch_path"])


def initialize_csv(path, fieldnames):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()


def load_processed_features(processed_csv):
    if not os.path.exists(processed_csv):
        return set()

    try:
        df = pd.read_csv(processed_csv, dtype=str)
        return set(df["patch_name"].dropna().tolist())
    except Exception:
        return set()


def append_csv_row(path, row, fieldnames):
    initialize_csv(path, fieldnames)
    with open(path, mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writerow(row)


def make_feature_path(features_root, record):
    patient_dir = os.path.join(features_root, record["label"], record["patient_id"])
    os.makedirs(patient_dir, exist_ok=True)
    base_name, _ = os.path.splitext(record["patch_name"])
    return os.path.join(patient_dir, f"{base_name}.npy")


def safe_load_image(path):
    try:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32)
        image = preprocess_input(image)
        return image, None
    except Exception as exc:
        return None, str(exc)


def build_dataset(records, batch_size):
    paths = [r["patch_path"] for r in records]
    patch_names = [r["patch_name"] for r in records]
    labels = [r["label"] for r in records]
    patient_ids = [r["patient_id"] for r in records]
    feature_paths = [r["feature_path"] for r in records]

    dataset = tf.data.Dataset.from_tensor_slices((paths, patch_names, labels, patient_ids, feature_paths))

    def _load_and_preprocess(path, patch_name, label, patient_id, feature_path):
        def _py_load(path_tensor):
            # Convert the TensorFlow string tensor to a Python string
            path_str = path_tensor.numpy().decode("utf-8")
            image_array, error = safe_load_image(path_str)
            if image_array is None:
                image_array = np.zeros((224, 224, 3), dtype=np.float32)
                valid = np.int32(0)
            else:
                valid = np.int32(1)
            return image_array, valid

        image_array, valid = tf.py_function(
            _py_load,
            [path],
            [tf.float32, tf.int32],
        )
        image_array.set_shape((224, 224, 3))
        valid.set_shape(())

        return image_array, patch_name, label, patient_id, feature_path, valid

    dataset = dataset.map(
        _load_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.filter(lambda image, patch_name, label, patient_id, feature_path, valid: tf.equal(valid, 1))
    dataset = dataset.map(
        lambda image, patch_name, label, patient_id, feature_path, valid: (image, patch_name, label, patient_id, feature_path),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def save_feature(feature_vector, feature_path):
    np.save(feature_path, feature_vector)


def extract_features(args):
    setup_gpu()

    feature_metadata_csv = os.path.join(args.metadata_root, "feature_metadata.csv")
    processed_csv = os.path.join(args.metadata_root, "processed_features.csv")
    error_log = os.path.join(args.logs_root, "feature_extraction_errors.log")

    ensure_directories([args.features_root, args.metadata_root, args.logs_root])

    records = scan_patch_paths(args.patch_root)
    if not records:
        raise RuntimeError(f"No patch images found under {args.patch_root}")

    processed_patches = load_processed_features(processed_csv)
    records = [r for r in records if r["patch_name"] not in processed_patches]

    for record in records:
        record["feature_path"] = make_feature_path(args.features_root, record)

    if not records:
        print("All patch features already processed.")
        return

    model = ResNet50(include_top=False, weights="imagenet", pooling="avg")
    print("Loaded ResNet50 for feature extraction.")

    init_feature_fields = ["patch_name", "patient_id", "label", "feature_path", "extraction_timestamp"]
    init_processed_fields = ["patch_name", "feature_path", "status", "extraction_timestamp"]
    initialize_csv(feature_metadata_csv, init_feature_fields)
    initialize_csv(processed_csv, init_processed_fields)

    dataset = build_dataset(records, args.batch_size)
    total_batches = math.ceil(len(records) / args.batch_size)

    extracted_count = 0
    failed_count = 0

    for batch in tqdm(dataset, total=total_batches, desc="Extracting batches", unit="batch"):
        images, patch_names, labels, patient_ids, feature_paths = batch
        try:
            features = model(images, training=False).numpy()
        except Exception as exc:
            message = f"Model failed on batch: {exc}"
            print(message)
            with open(error_log, mode="a", encoding="utf-8") as log_file:
                log_file.write(f"{datetime.utcnow().isoformat()}\t{message}\n")
            failed_count += len(patch_names)
            continue

        batch_size = features.shape[0]
        for idx in range(batch_size):
            patch_name = patch_names[idx].numpy().decode("utf-8")
            label = labels[idx].numpy().decode("utf-8")
            patient_id = patient_ids[idx].numpy().decode("utf-8")
            feature_path = feature_paths[idx].numpy().decode("utf-8")
            feature_vector = features[idx]

            try:
                save_feature(feature_vector, feature_path)
                append_csv_row(
                    feature_metadata_csv,
                    {
                        "patch_name": patch_name,
                        "patient_id": patient_id,
                        "label": label,
                        "feature_path": feature_path,
                        "extraction_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    },
                    init_feature_fields,
                )
                append_csv_row(
                    processed_csv,
                    {
                        "patch_name": patch_name,
                        "feature_path": feature_path,
                        "status": "completed",
                        "extraction_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    },
                    init_processed_fields,
                )
                extracted_count += 1
            except Exception as exc:
                failed_count += 1
                with open(error_log, mode="a", encoding="utf-8") as log_file:
                    log_file.write(f"{datetime.utcnow().isoformat()}\t{feature_path}\t{exc}\n")

    print(f"Feature extraction complete. Extracted: {extracted_count}, failed: {failed_count}")


def visualize_random_patches(args, sample_count=16, output_name="feature_preview.png"):
    records = scan_patch_paths(args.patch_root)
    if not records:
        return

    sample = random.sample(records, min(sample_count, len(records)))
    images = []
    for record in sample:
        try:
            with Image.open(record["patch_path"]) as img:
                img = img.convert("RGB").resize((128, 128), Image.BILINEAR)
                images.append((img, record["label"]))
        except Exception:
            continue

    if not images:
        return

    grid_cols = 4
    grid_rows = math.ceil(len(images) / grid_cols)
    canvas = Image.new("RGB", (128 * grid_cols, 128 * grid_rows), (255, 255, 255))

    for idx, (img, label) in enumerate(images):
        x = (idx % grid_cols) * 128
        y = (idx // grid_cols) * 128
        canvas.paste(img, (x, y))

    output_path = os.path.join(args.logs_root, output_name)
    canvas.save(output_path)
    print(f"Saved random patch visualization to {output_path}")


def count_class_balance(args):
    records = scan_patch_paths(args.patch_root)
    counts = pd.DataFrame(records)["label"].value_counts()
    print("Class balance:")
    print(counts.to_string())


def parse_args():
    parser = argparse.ArgumentParser(
        description="GPU-optimized ResNet50 feature extraction for histopathology patch datasets."
    )
    parser.add_argument(
        "--patch-root",
        type=str,
        default="patches",
        help="Root folder containing cancer/ and normal/ patch directories.",
    )
    parser.add_argument(
        "--features-root",
        type=str,
        default="features",
        help="Root folder where feature .npy files will be stored.",
    )
    parser.add_argument(
        "--metadata-root",
        type=str,
        default="metadata",
        help="Root folder for feature metadata CSV files.",
    )
    parser.add_argument(
        "--logs-root",
        type=str,
        default="logs",
        help="Root folder for logs and visualizations.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for ResNet50 feature extraction.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already processed patches using processed_features.csv.",
    )
    parser.add_argument(
        "--visualize-random",
        action="store_true",
        help="Save a random patch visualization image for dataset verification.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.visualize_random:
        visualize_random_patches(args)
    extract_features(args)
    count_class_balance(args)


if __name__ == "__main__":
    main()
