import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import re

def extract_base_tcga_id(folder_name):
    """Extract base TCGA ID from folder name (remove UUID part)"""
    # Pattern: TCGA-XX-XXXX-...UUID
    match = re.match(r'(TCGA-[^-]+-[^-]+)', folder_name)
    return match.group(1) if match else folder_name

def aggregate_patient_features(features_dir, patient_folder):
    """Aggregate all patch features for a patient into a single 2048-dim vector."""
    patient_dir = features_dir / patient_folder
    if not patient_dir.exists():
        return None

    embeddings = []
    for npy_file in patient_dir.glob('*.npy'):
        try:
            emb = np.load(npy_file)
            embeddings.append(emb)
        except Exception as e:
            print(f"Error loading {npy_file}: {e}")
            continue

    if not embeddings:
        return None

    # Average the embeddings
    aggregated = np.mean(np.array(embeddings), axis=0)
    return aggregated

def main():
    features_dir = Path('features/cancer')
    genomic_file = 'genomic_features_tcga.csv'
    output_csv = 'histology_features_aggregated.csv'

    print("Loading genomic features...")
    genomic_df = pd.read_csv(genomic_file)
    # Handle duplicate genomic entries by averaging
    if genomic_df['tcga_id'].duplicated().any():
        print(f"Found {genomic_df['tcga_id'].duplicated().sum()} duplicate genomic entries, averaging...")
        genomic_df = genomic_df.groupby('tcga_id').mean().reset_index()
    genomic_df.set_index('tcga_id', inplace=True)

    print(f"Found {len(genomic_df)} unique genomic samples")

    # Get all patient folders
    patient_folders = [f for f in os.listdir(features_dir) if os.path.isdir(features_dir / f)]

    print(f"Found {len(patient_folders)} histology patient folders")

    # Aggregate features and match with genomic data
    histology_data = {}  # Use dict to handle duplicates by averaging

    print("Aggregating histology features and matching with genomic data...")
    for patient_folder in tqdm(patient_folders):
        base_id = extract_base_tcga_id(patient_folder)

        # Check if this patient exists in genomic data
        if base_id in genomic_df.index:
            features = aggregate_patient_features(features_dir, patient_folder)
            if features is not None:
                if base_id not in histology_data:
                    histology_data[base_id] = []
                histology_data[base_id].append(features)

    # Average histology features for patients with multiple samples
    final_histology_data = {}
    for patient_id, feature_list in histology_data.items():
        if len(feature_list) > 1:
            # Average multiple samples for this patient
            final_histology_data[patient_id] = np.mean(feature_list, axis=0)
        else:
            final_histology_data[patient_id] = feature_list[0]

    matched_count = len(final_histology_data)
    print(f"Successfully matched {matched_count} unique patients between histology and genomic data")

    # Create DataFrame
    histology_df = pd.DataFrame.from_dict(final_histology_data, orient='index')
    histology_df.columns = [f'hist_{i}' for i in range(histology_df.shape[1])]

    # Combine with genomic features
    combined_df = pd.concat([genomic_df.loc[histology_df.index], histology_df], axis=1)

    # Save to CSV
    combined_df.to_csv(output_csv)
    print(f"Saved combined features to {output_csv}")
    print(f"Shape: {combined_df.shape}")
    print(f"Genomic features: {len([c for c in combined_df.columns if not c.startswith('hist_')])}")
    print(f"Histology features: {len([c for c in combined_df.columns if c.startswith('hist_')])}")

    # Also save histology features separately
    histology_only_csv = 'histology_features_tcga.csv'
    histology_df.to_csv(histology_only_csv)
    print(f"Saved histology features only to {histology_only_csv}")

if __name__ == '__main__':
    main()