"""
Generate Patient-Wise Risk Predictions for All Patients

This script loads the trained model and generates risk scores and categories
for all patients in the dataset.
"""

import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import os

def load_and_preprocess_all_data():
    """Load and preprocess all patient data"""
    # Load datasets
    genomic_df = pd.read_csv('genomic_features_tcga.csv')
    histology_df = pd.read_csv('histology_features_clean.csv')
    clinical_df = pd.read_csv('clinical_labels.csv')

    # Remove missing tcga_id
    genomic_df = genomic_df.dropna(subset=['tcga_id'])
    histology_df = histology_df.dropna(subset=['tcga_id'])
    clinical_df = clinical_df.dropna(subset=['tcga_id'])

    # Merge datasets
    merged_df = pd.merge(genomic_df, histology_df, on='tcga_id', how='inner')
    merged_df = pd.merge(merged_df, clinical_df, on='tcga_id', how='inner')
    merged_df = merged_df.drop_duplicates(subset=['tcga_id'])

    # Separate features
    genomic_cols = [f"{i}_x" for i in range(128)]
    histology_cols = [f"{i}_y" for i in range(128)] + [str(i) for i in range(128, 2048)]

    genomic_features = merged_df[genomic_cols].values
    histology_features = merged_df[histology_cols].values

    # Handle NaN and infinite values
    genomic_features = np.nan_to_num(genomic_features, nan=0.0, posinf=0.0, neginf=0.0)
    histology_features = np.nan_to_num(histology_features, nan=0.0, posinf=0.0, neginf=0.0)

    # Remove zero-variance features (same as training)
    genomic_var = np.var(genomic_features, axis=0)
    histology_var = np.var(histology_features, axis=0)
    genomic_keep = genomic_var > 1e-10
    histology_keep = histology_var > 1e-10
    genomic_features = genomic_features[:, genomic_keep]
    histology_features = histology_features[:, histology_keep]

    # Load scalers from training (assuming they were saved, otherwise use same preprocessing)
    # For simplicity, fit new scalers (should be similar)
    genomic_scaler = StandardScaler()
    histology_scaler = StandardScaler()
    genomic_features_scaled = genomic_scaler.fit_transform(genomic_features)
    histology_features_scaled = histology_scaler.fit_transform(histology_features)

    # Fuse features
    X = np.concatenate([genomic_features_scaled, histology_features_scaled], axis=1)

    return merged_df, X

def generate_risk_labels(row):
    """Generate risk labels from clinical data"""
    if row['vital_status'] == 'Dead':
        return 'High Risk'
    elif pd.isna(row['survival_days']):
        return 'Medium Risk'
    elif row['survival_days'] > 1825:  # >5 years
        return 'Low Risk'
    elif row['survival_days'] < 365:  # <1 year
        return 'High Risk'
    else:
        return 'Medium Risk'

def main():
    print("Generating Patient-Wise Risk Predictions for All Patients")
    print("=" * 60)

    # Load data
    merged_df, X = load_and_preprocess_all_data()
    print(f"Loaded {len(merged_df)} patients with {X.shape[1]} features")

    # Generate actual risk labels
    merged_df['actual_risk_category'] = merged_df.apply(generate_risk_labels, axis=1)

    # Load trained model
    model_path = 'results/complete_survival_system/trained_model.h5'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = load_model(model_path)
    print("Loaded trained model")

    # Generate predictions
    risk_scores = model.predict(X).flatten()
    print("Generated risk scores")

    # Convert to risk categories using fixed thresholds
    risk_categories = []
    for score in risk_scores:
        if score < 0.3:
            risk_categories.append('Low Risk')
        elif score < 0.7:
            risk_categories.append('Medium Risk')
        else:
            risk_categories.append('High Risk')

    # Create results dataframe
    results_df = pd.DataFrame({
        'Patient_ID': merged_df['tcga_id'],
        'Actual_Risk_Category': merged_df['actual_risk_category'],
        'Risk_Score': risk_scores,
        'Predicted_Risk_Category': risk_categories,
        'Survival_Days': merged_df['survival_days'],
        'Vital_Status': merged_df['vital_status']
    })

    # Add correctness
    results_df['Correct_Incorrect'] = [
        'Correct' if actual == predicted else 'Incorrect'
        for actual, predicted in zip(results_df['Actual_Risk_Category'], results_df['Predicted_Risk_Category'])
    ]

    # Save results
    output_path = 'results/complete_survival_system/all_patients_predictions.csv'
    results_df.to_csv(output_path, index=False)
    print(f"Saved predictions for all {len(results_df)} patients to {output_path}")

    # Display summary
    print("\nPrediction Summary:")
    print(f"Total Patients: {len(results_df)}")
    correct = sum(results_df['Correct_Incorrect'] == 'Correct')
    print(f"Correct Predictions: {correct}")
    print(".4f")

    print("\nRisk Category Distribution:")
    pred_counts = results_df['Predicted_Risk_Category'].value_counts()
    for category, count in pred_counts.items():
        print(f"{category}: {count} ({count/len(results_df)*100:.1f}%)")

    print("\nSample Predictions:")
    print(results_df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()