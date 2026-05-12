"""
Combine all histology features from features/cancer folder into a single CSV file.
This includes all 328 patients with their full identifiers and aggregated 2048-dim features.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def aggregate_patient_features(patient_dir):
    """Aggregate all patch features for a patient into a single 2048-dim vector."""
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
    output_csv = 'histology_features_all_patients.csv'
    
    print("Aggregating all histology features...")
    
    # Get all patient folders
    patient_folders = sorted([f for f in os.listdir(features_dir) if os.path.isdir(features_dir / f)])
    
    print(f"Found {len(patient_folders)} patient folders")
    
    # Prepare data
    data = []
    for patient_folder in tqdm(patient_folders):
        patient_dir = features_dir / patient_folder
        features = aggregate_patient_features(patient_dir)
        
        if features is not None:
            row = {'patient_id': patient_folder}
            for i, val in enumerate(features):
                row[f'feature_{i}'] = val
            data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"\n✅ Saved {len(df)} patient features to {output_csv}")
    print(f"Shape: {df.shape}")
    print(f"Columns: patient_id + {df.shape[1]-1} features")
    
    # Print summary
    print(f"\nSummary:")
    print(f"  - Total patients: {len(df)}")
    print(f"  - Features per patient: 2048 (ResNet50 embeddings)")
    print(f"  - File size: ~{os.path.getsize(output_csv) / (1024**2):.1f} MB")
    
    # Show sample
    print(f"\nSample patient:")
    print(df.iloc[0, :3])

if __name__ == '__main__':
    main()
