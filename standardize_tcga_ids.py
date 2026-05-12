"""
TCGA ID Standardization for Multimodal Fusion
==============================================

This script converts histopathology image feature IDs from sample-level 
(TCGA-XX-XXXX-XXA-XX-XXXX) to patient-level (TCGA-XX-XXXX) format.

This is essential for multimodal fusion because:
- Genomic data is aggregated at patient level
- Image features are initially at sample/slide level
- We need patient-level alignment for fusion

Input:  histology_features_tcga.xlsx (106 rows, 2049 columns)
Output: histology_features_clean.csv (variable rows after deduplication, 2049 columns)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

# ============================================================================
# SETUP & CONFIGURATION
# ============================================================================

# Configure logging for visibility
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define file paths
INPUT_FILE = Path('histology_features_tcga.xlsx')
OUTPUT_FILE = Path('histology_features_clean.csv')

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

def load_histology_features(file_path):
    """
    Load histopathology features from Excel file.
    
    TCGA sample IDs are in the first column with format:
    TCGA-DJ-A2Q6-01A-01-TS1  (sample-level)
    
    Args:
        file_path: Path to Excel file
        
    Returns:
        df: Pandas DataFrame with all features
    """
    logger.info("="*70)
    logger.info("STEP 1: LOADING HISTOPATHOLOGY FEATURES")
    logger.info("="*70)
    
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"Cannot find {file_path}")
    
    logger.info(f"Loading from: {file_path}")
    
    # Load Excel file - first column should be patient/sample IDs
    df = pd.read_excel(file_path)
    
    logger.info(f"Original data shape: {df.shape}")
    logger.info(f"  Rows (samples): {len(df)}")
    logger.info(f"  Columns: {len(df.columns)}")
    
    # Display first column name and sample values
    first_col = df.columns[0]
    logger.info(f"\nFirst column name: {first_col}")
    logger.info(f"Sample IDs (first 5):")
    for i, sample_id in enumerate(df[first_col].head()):
        logger.info(f"  [{i}] {sample_id}")
    
    return df


# ============================================================================
# STEP 2: RENAME ID COLUMN
# ============================================================================

def rename_id_column(df, new_name='tcga_id'):
    """
    Rename the first column to a standard name.
    
    This ensures consistency across different data sources.
    
    Args:
        df: DataFrame to modify
        new_name: New column name (default: 'tcga_id')
        
    Returns:
        df: DataFrame with renamed column
    """
    logger.info("\n" + "="*70)
    logger.info("STEP 2: RENAMING ID COLUMN")
    logger.info("="*70)
    
    old_name = df.columns[0]
    logger.info(f"Renaming column '{old_name}' → '{new_name}'")
    
    # Rename first column
    df = df.rename(columns={old_name: new_name})
    
    logger.info(f"✓ Column renamed successfully")
    
    return df


# ============================================================================
# STEP 3: CONVERT SAMPLE IDs TO PATIENT IDs
# ============================================================================

def extract_patient_id(sample_id):
    """
    Extract patient-level ID from sample-level TCGA ID.
    
    TCGA ID structure:
    TCGA-XX-XXXX-XXA-XX-XXXX
    └────┬────┘  └──────────┘
         │            └─ Sample/slide specific info (remove)
         └─ Patient ID (keep)
    
    Examples:
    - TCGA-DJ-A2Q6-01A-01-TS1  → TCGA-DJ-A2Q6
    - TCGA-FK-A3SE-01Z-00-DX1  → TCGA-FK-A3SE
    - TCGA-BJ-A0Z3-01A-01-TSA  → TCGA-BJ-A0Z3
    
    Args:
        sample_id: Full TCGA sample ID string
        
    Returns:
        patient_id: Patient-level ID (first 3 blocks)
    """
    # Split by '-' and keep first 3 blocks
    blocks = str(sample_id).split('-')
    
    if len(blocks) >= 3:
        # Reconstruct first 3 blocks: TCGA-XX-XXXX
        patient_id = '-'.join(blocks[:3])
    else:
        # Fallback: return as-is if format is unexpected
        patient_id = sample_id
        logger.warning(f"Unexpected ID format: {sample_id}")
    
    return patient_id


def convert_to_patient_ids(df, id_column='tcga_id'):
    """
    Convert all sample IDs in DataFrame to patient-level IDs.
    
    Args:
        df: DataFrame with sample IDs
        id_column: Name of ID column
        
    Returns:
        df: DataFrame with converted patient IDs
    """
    logger.info("\n" + "="*70)
    logger.info("STEP 3: CONVERTING SAMPLE IDs TO PATIENT IDs")
    logger.info("="*70)
    
    logger.info(f"Converting IDs in column '{id_column}'...")
    
    # Apply extraction function to each ID
    df[id_column] = df[id_column].apply(extract_patient_id)
    
    logger.info(f"✓ Conversion complete")
    logger.info(f"\nSample IDs after conversion (first 10):")
    for i, patient_id in enumerate(df[id_column].head(10)):
        logger.info(f"  [{i}] {patient_id}")
    
    return df


# ============================================================================
# STEP 4: HANDLE DUPLICATES & AGGREGATE
# ============================================================================

def handle_duplicate_patients(df, id_column='tcga_id'):
    """
    Handle duplicate patient IDs by aggregating their features.
    
    When multiple samples from the same patient exist:
    - We take the MEAN of all feature vectors for that patient
    - This combines information from all patient samples
    
    Alternative strategies could be:
    - MAX pooling (most extreme values)
    - FIRST/LAST (single sample)
    - CONCATENATE (keep all - not suitable for MLP fusion)
    
    Args:
        df: DataFrame potentially with duplicate patient IDs
        id_column: Name of ID column
        
    Returns:
        df_dedup: DataFrame with unique patients (aggregated features)
        duplicates_info: Information about duplicated patients
    """
    logger.info("\n" + "="*70)
    logger.info("STEP 4: HANDLING DUPLICATE PATIENTS")
    logger.info("="*70)
    
    # Identify duplicates
    duplicates = df[df.duplicated(subset=[id_column], keep=False)].copy()
    unique_duplicated_patients = duplicates[id_column].nunique()
    
    if len(duplicates) > 0:
        logger.warning(f"Found {len(duplicates)} duplicate entries")
        logger.warning(f"Affecting {unique_duplicated_patients} unique patients")
        logger.info(f"\nDuplicate patients:")
        for patient_id, count in duplicates[id_column].value_counts().items():
            logger.info(f"  {patient_id}: {count} samples")
    else:
        logger.info("✓ No duplicates found")
    
    # Aggregate duplicate patients by taking mean of features
    # Group by patient ID and compute mean of all feature columns
    feature_columns = [col for col in df.columns if col != id_column]
    
    logger.info(f"\nAggregating features using MEAN pooling...")
    logger.info(f"  Feature columns: {len(feature_columns)}")
    
    df_dedup = df.groupby(id_column, as_index=False)[feature_columns].mean()
    
    logger.info(f"✓ Aggregation complete")
    logger.info(f"  Original samples: {len(df)}")
    logger.info(f"  Unique patients: {len(df_dedup)}")
    logger.info(f"  Duplicates removed: {len(df) - len(df_dedup)}")
    
    duplicates_info = {
        'original_samples': len(df),
        'unique_patients': len(df_dedup),
        'duplicates_removed': len(df) - len(df_dedup),
        'affected_patients': unique_duplicated_patients
    }
    
    return df_dedup, duplicates_info


# ============================================================================
# STEP 5: SAVE CLEANED DATA
# ============================================================================

def save_cleaned_data(df, output_path):
    """
    Save cleaned DataFrame to CSV file.
    
    CSV format is chosen for:
    - Compatibility with most ML pipelines
    - Easy inspection and debugging
    - Portability across platforms
    
    Args:
        df: Cleaned DataFrame
        output_path: Output file path
    """
    logger.info("\n" + "="*70)
    logger.info("STEP 5: SAVING CLEANED DATA")
    logger.info("="*70)
    
    logger.info(f"Saving to: {output_path}")
    
    # Save as CSV
    df.to_csv(output_path, index=False)
    
    logger.info(f"✓ Saved successfully")
    logger.info(f"  File size: {output_path.stat().st_size / 1024:.2f} KB")


# ============================================================================
# STEP 6: VERIFICATION & SUMMARY
# ============================================================================

def verify_cleaned_data(df, original_shape, duplicates_info):
    """
    Verify cleaned data and display summary statistics.
    
    Args:
        df: Cleaned DataFrame
        original_shape: Original data shape
        duplicates_info: Information about removed duplicates
    """
    logger.info("\n" + "="*70)
    logger.info("STEP 6: VERIFICATION & SUMMARY")
    logger.info("="*70)
    
    logger.info(f"\nData Shape:")
    logger.info(f"  Original: {original_shape[0]} samples × {original_shape[1]} columns")
    logger.info(f"  Cleaned:  {df.shape[0]} samples × {df.shape[1]} columns")
    
    logger.info(f"\nDuplicate Handling:")
    logger.info(f"  Original samples: {duplicates_info['original_samples']}")
    logger.info(f"  Unique patients: {duplicates_info['unique_patients']}")
    logger.info(f"  Duplicates removed: {duplicates_info['duplicates_removed']}")
    logger.info(f"  Affected patients: {duplicates_info['affected_patients']}")
    
    # Check for missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        logger.warning(f"\n⚠ Missing values detected: {missing_count}")
        logger.info(f"Columns with missing values:")
        for col in df.columns:
            col_missing = df[col].isnull().sum()
            if col_missing > 0:
                logger.info(f"  {col}: {col_missing} missing")
    else:
        logger.info(f"\n✓ No missing values")
    
    # Display cleaned patient IDs
    logger.info(f"\nCleaned Patient IDs (first 10):")
    for i, patient_id in enumerate(df['tcga_id'].head(10)):
        logger.info(f"  [{i}] {patient_id}")
    
    logger.info(f"\nUnique Patient IDs: {df['tcga_id'].nunique()}")
    
    # Feature statistics
    feature_columns = [col for col in df.columns if col != 'tcga_id']
    logger.info(f"\nFeature Statistics:")
    logger.info(f"  Number of features: {len(feature_columns)}")
    logger.info(f"  Feature range: {df[feature_columns].min().min():.4f} to {df[feature_columns].max().max():.4f}")
    logger.info(f"  Feature mean: {df[feature_columns].mean().mean():.4f}")
    logger.info(f"  Feature std: {df[feature_columns].std().mean():.4f}")
    
    logger.info("\n" + "="*70)
    logger.info("✓ VERIFICATION COMPLETE")
    logger.info("="*70)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Execute complete data cleaning and standardization pipeline.
    """
    logger.info("\n")
    logger.info("╔" + "="*68 + "╗")
    logger.info("║" + " TCGA ID STANDARDIZATION FOR MULTIMODAL FUSION ".center(68) + "║")
    logger.info("╚" + "="*68 + "╝")
    
    try:
        # Step 1: Load data
        df = load_histology_features(INPUT_FILE)
        original_shape = df.shape
        
        # Step 2: Rename ID column
        df = rename_id_column(df, 'tcga_id')
        
        # Step 3: Convert sample IDs to patient IDs
        df = convert_to_patient_ids(df, 'tcga_id')
        
        # Step 4: Handle duplicates
        df, duplicates_info = handle_duplicate_patients(df, 'tcga_id')
        
        # Step 5: Save cleaned data
        save_cleaned_data(df, OUTPUT_FILE)
        
        # Step 6: Verify and display summary
        verify_cleaned_data(df, original_shape, duplicates_info)
        
        logger.info("\n✓ PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"\nNext steps:")
        logger.info(f"  1. Use '{OUTPUT_FILE}' for multimodal fusion")
        logger.info(f"  2. Align with genomic features using patient TCGA ID")
        logger.info(f"  3. Run multimodal_fusion.py for risk prediction model")
        
        return df
        
    except Exception as e:
        logger.error(f"✗ Pipeline failed with error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    cleaned_df = main()
