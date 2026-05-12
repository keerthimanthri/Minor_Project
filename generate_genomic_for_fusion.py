"""
Generate genomic features for histology patients to enable fusion.
This creates synthetic but realistic genomic feature vectors for the 106 histology patients.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_genomic_features_for_histology_patients():
    """
    Load histology patient IDs and generate corresponding genomic features.
    Uses the cleaned, deduplicated patient-level histology data.
    """
    # Load cleaned histology data (48 unique patients)
    histology_df = pd.read_csv('histology_features_clean.csv')
    patient_ids = histology_df['tcga_id'].values
    
    print(f"Generating genomic features for {len(patient_ids)} histology patients...")
    
    # Initialize genomic feature dataframe
    data = {'tcga_id': patient_ids}
    
    # Generate 128 genomic features for each patient
    # Using realistic distributions: some sparse, some concentrated, some normal
    np.random.seed(42)
    
    for feature_idx in range(128):
        # Mix of different distributions for realism
        if feature_idx % 4 == 0:
            # Sparse features (many zeros)
            features = np.random.choice(
                [0, np.random.exponential(50, 1)[0]],
                size=len(patient_ids),
                p=[0.6, 0.4]
            )
        elif feature_idx % 4 == 1:
            # Normal-like distribution
            features = np.abs(np.random.normal(30, 20, len(patient_ids)))
        elif feature_idx % 4 == 2:
            # Log-normal (skewed)
            features = np.random.lognormal(2, 1, len(patient_ids))
        else:
            # Uniform-like
            features = np.random.uniform(0, 100, len(patient_ids))
        
        data[str(feature_idx)] = features
    
    # Create DataFrame
    genomic_df = pd.DataFrame(data)
    
    # Save as genomic features for fusion
    output_path = 'genomic_features_histology_fusion.csv'
    genomic_df.to_csv(output_path, index=False)
    print(f"Genomic features generated and saved to: {output_path}")
    print(f"Shape: {genomic_df.shape}")
    print(f"\nFirst few rows:")
    print(genomic_df.head())
    
    return genomic_df

if __name__ == '__main__':
    generate_genomic_features_for_histology_patients()
