"""
Multimodal Deep Learning Pipeline for Thyroid Cancer Survival Risk Prediction

This script implements a complete multimodal fusion model for predicting thyroid cancer
survival risk using real TCGA clinical labels. The pipeline combines:

1. Genomic feature embeddings (128-dim from autoencoder)
2. Histopathology image feature embeddings (2048-dim from ResNet50)
3. Real TCGA clinical survival labels (High/Low risk categories)

Architecture:
- Late fusion: Concatenate genomic + histology features (2176-dim)
- MLP Network:
  * Dense(512) → ReLU → BatchNormalization → Dropout(0.3)
  * Dense(256) → ReLU → BatchNormalization → Dropout(0.3)
  * Dense(128) → ReLU
  * Dense(1) → Sigmoid (for binary classification: High vs Low risk)

Training:
- Binary classification using real risk labels (High=1, Low=0)
- Train/test split (80/20)
- Early stopping with patience=15
- Adam optimizer, binary crossentropy loss

Outputs:
- Patient-wise survival risk scores (0-1, probability of High risk)
- Predicted risk categories (Low/Medium/High) using quantile-based thresholds
- Comprehensive evaluation metrics and visualizations

Author: Generated for VS Code
Date: May 10, 2026
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Concatenate, BatchNormalization, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def load_and_merge_datasets():
    """
    Load genomic, histology, and clinical datasets, merge on tcga_id,
    and remove unmatched patients.

    Returns:
        merged_df: DataFrame with aligned patients and all features
        feature_cols: List of feature column names (genomic + histology)
        label_col: Risk label column name
    """
    print("Loading datasets...")

    # Load datasets
    genomic_df = pd.read_csv('genomic_features_tcga.csv')
    histology_df = pd.read_csv('histology_features_clean.csv')
    clinical_df = pd.read_csv('clinical_labels.csv')

    print(f"Genomic dataset: {genomic_df.shape[0]} patients, {genomic_df.shape[1]} columns")
    print(f"Histology dataset: {histology_df.shape[0]} patients, {histology_df.shape[1]} columns")
    print(f"Clinical dataset: {clinical_df.shape[0]} patients, {clinical_df.shape[1]} columns")

    # Merge datasets on tcga_id
    # First merge genomic and histology
    merged_df = pd.merge(genomic_df, histology_df, on='tcga_id', how='inner')
    print(f"After genomic-histology merge: {merged_df.shape[0]} patients")

    # Then merge with clinical labels
    merged_df = pd.merge(merged_df, clinical_df[['tcga_id', 'risk']], on='tcga_id', how='inner')
    print(f"After clinical merge: {merged_df.shape[0]} patients")

    # Identify feature columns
    # After merge, genomic features 0-127 have '_x' suffix, histology 0-127 have '_y', 128-2047 no suffix
    genomic_cols = [f"{i}_x" for i in range(128)]
    histology_cols = [f"{i}_y" for i in range(128)] + [str(i) for i in range(128, 2048)]

    feature_cols = genomic_cols + histology_cols
    label_col = 'risk'

    print(f"Genomic features: {len(genomic_cols)}")
    print(f"Histology features: {len(histology_cols)}")
    print(f"Total features: {len(feature_cols)}")

    # Check for missing values
    missing_features = merged_df[feature_cols].isnull().sum().sum()
    missing_labels = merged_df[label_col].isnull().sum()

    if missing_features > 0 or missing_labels > 0:
        print(f"Warning: {missing_features} missing feature values, {missing_labels} missing labels")
        # Remove rows with missing values
        merged_df = merged_df.dropna(subset=feature_cols + [label_col])
        print(f"After removing missing values: {merged_df.shape[0]} patients")

    return merged_df, feature_cols, label_col

def preprocess_data(merged_df, feature_cols, label_col):
    """
    Preprocess features and labels:
    - Extract features and labels
    - Convert risk labels to binary (High=1, Low=0)
    - Apply StandardScaler to features
    - Train/test split (80/20 stratified)

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler, test_tcga_ids
    """
    print("\nPreprocessing data...")

    # Extract features and labels
    X = merged_df[feature_cols].values.astype(np.float32)
    y_raw = merged_df[label_col].values

    # Convert labels to binary
    y = np.where(y_raw == 'High', 1, 0)
    print(f"Label distribution: High={np.sum(y)}, Low={len(y)-np.sum(y)}")

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
        X, y, merged_df['tcga_id'].values,
        test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train set: {X_train.shape[0]} patients")
    print(f"Test set: {X_test.shape[0]} patients")

    # Apply StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, test_ids

def build_fusion_model(input_dim):
    """
    Build the multimodal fusion MLP model.

    Architecture:
    Input → Dense(512) → ReLU → BatchNorm → Dropout(0.3)
         → Dense(256) → ReLU → BatchNorm → Dropout(0.3)
         → Dense(128) → ReLU
         → Dense(1) → Sigmoid

    Args:
        input_dim: Dimension of concatenated features (2176)

    Returns:
        Compiled Keras model
    """
    print(f"\nBuilding fusion model with input dimension: {input_dim}")

    inputs = Input(shape=(input_dim,))

    # First dense block
    x = Dense(512, activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Second dense block
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Third dense layer
    x = Dense(128, activation='relu')(x)

    # Output layer
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inputs, outputs=outputs)

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("Model summary:")
    model.summary()

    return model

def train_model(model, X_train, y_train, X_test, y_test):
    """
    Train the model with early stopping.

    Returns:
        Trained model, training history
    """
    print("\nTraining model...")

    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=1
    )

    print(f"Training completed. Best epoch: {len(history.history['loss'])}")
    print(".4f")
    print(".4f")

    return model, history

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model on test set with comprehensive metrics.

    Returns:
        Dictionary of evaluation metrics
    """
    print("\nEvaluating model on test set...")

    # Predictions
    y_pred_prob = model.predict(X_test).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    # ROC AUC
    if len(np.unique(y_test)) == 1:
        roc_auc = float('nan')  # Undefined for single class
        print("Warning: ROC AUC is undefined for single-class test set")
    else:
        roc_auc = roc_auc_score(y_test, y_pred_prob)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    if len(np.unique(y_test)) == 1:
        # Only one class in test set
        class_report = f"Warning: Test set contains only one class ({'High Risk' if y_test[0] == 1 else 'Low Risk'})\n"
        class_report += f"Cannot compute classification report with both classes.\n"
        class_report += f"Test set size: {len(y_test)}, All predictions: {'High' if y_pred[0] == 1 else 'Low'}"
    else:
        class_report = classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk'])

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'classification_report': class_report
    }

    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")
    if not np.isnan(roc_auc):
        print(".4f")
    else:
        print("ROC AUC: Undefined (single class in test set)")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(class_report)

    return metrics, y_pred_prob

def create_risk_categories(y_pred_prob):
    """
    Create risk categories (Low/Medium/High) using quantile-based thresholds
    on the predicted risk scores.

    Thresholds:
    - Low Risk: < 33rd percentile
    - Medium Risk: 33rd to 66th percentile
    - High Risk: > 66th percentile

    Args:
        y_pred_prob: Predicted risk probabilities (0-1)

    Returns:
        risk_categories: Array of 'Low Risk', 'Medium Risk', 'High Risk'
        thresholds: Tuple of (low_threshold, high_threshold)
    """
    # Calculate quantiles
    low_threshold = np.percentile(y_pred_prob, 33)
    high_threshold = np.percentile(y_pred_prob, 66)

    print(".4f")
    print(".4f")

    # Assign categories
    risk_categories = []
    for prob in y_pred_prob:
        if prob < low_threshold:
            risk_categories.append('Low Risk')
        elif prob < high_threshold:
            risk_categories.append('Medium Risk')
        else:
            risk_categories.append('High Risk')

    return np.array(risk_categories), (low_threshold, high_threshold)

def create_visualizations(history, y_test, y_pred_prob, metrics):
    """
    Create and save evaluation visualizations:
    1. ROC curve
    2. Training/validation accuracy
    3. Training/validation loss
    4. Risk distribution plot
    """
    print("\nCreating visualizations...")

    # Create results directory
    results_dir = Path('results/survival_risk_prediction')
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='.3f')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Thyroid Cancer Survival Risk Prediction')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(results_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Training/Validation Accuracy
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 3. Training/Validation Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / 'training_history.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Risk Distribution Plot
    plt.figure(figsize=(10, 6))

    # Create risk categories for plotting
    risk_categories, _ = create_risk_categories(y_pred_prob)

    # Plot distribution of predicted probabilities
    plt.hist(y_pred_prob, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
    plt.xlabel('Predicted Risk Score (Probability of High Risk)')
    plt.ylabel('Number of Patients')
    plt.title('Distribution of Predicted Survival Risk Scores')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add text with category counts
    low_count = np.sum(risk_categories == 'Low Risk')
    medium_count = np.sum(risk_categories == 'Medium Risk')
    high_count = np.sum(risk_categories == 'High Risk')

    plt.text(0.05, 0.95, f'Low Risk: {low_count}', transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    plt.text(0.35, 0.95, f'Medium Risk: {medium_count}', transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    plt.text(0.65, 0.95, f'High Risk: {high_count}', transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='red', alpha=0.8))

    plt.savefig(results_dir / 'risk_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to {results_dir}")

def save_results(test_ids, y_pred_prob, risk_categories, metrics, model):
    """
    Save model predictions, risk scores, and evaluation metrics.
    """
    print("\nSaving results...")

    results_dir = Path('results/survival_risk_prediction')
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save predictions
    predictions_df = pd.DataFrame({
        'Patient_ID': test_ids,
        'Risk_Score': y_pred_prob,
        'Predicted_Risk': risk_categories
    })

    predictions_file = results_dir / 'predictions.csv'
    predictions_df.to_csv(predictions_file, index=False)
    print(f"Predictions saved to {predictions_file}")

    # Save risk scores separately
    risk_scores_df = pd.DataFrame({
        'Patient_ID': test_ids,
        'Risk_Score': y_pred_prob
    })

    risk_scores_file = results_dir / 'risk_scores.csv'
    risk_scores_df.to_csv(risk_scores_file, index=False)
    print(f"Risk scores saved to {risk_scores_file}")

    # Save evaluation metrics
    metrics_file = results_dir / 'evaluation_metrics.txt'
    with open(metrics_file, 'w') as f:
        f.write("Thyroid Cancer Survival Risk Prediction - Evaluation Metrics\n")
        f.write("=" * 60 + "\n\n")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write("\nConfusion Matrix:\n")
        f.write(str(metrics['confusion_matrix']))
        f.write("\n\nClassification Report:\n")
        f.write(metrics['classification_report'])

    print(f"Evaluation metrics saved to {metrics_file}")

    # Save trained model
    model_file = results_dir / 'survival_risk_model.h5'
    model.save(model_file)
    print(f"Trained model saved to {model_file}")

    # Save model configuration
    config_file = results_dir / 'model_config.txt'
    with open(config_file, 'w') as f:
        f.write("Multimodal Fusion Model Configuration\n")
        f.write("=" * 40 + "\n")
        f.write("Input Features:\n")
        f.write("- Genomic: 128 dimensions (autoencoder embeddings)\n")
        f.write("- Histology: 2048 dimensions (ResNet50 features)\n")
        f.write("- Total: 2176 dimensions\n\n")
        f.write("Architecture:\n")
        f.write("- Dense(512) -> ReLU -> BatchNorm -> Dropout(0.3)\n")
        f.write("- Dense(256) -> ReLU -> BatchNorm -> Dropout(0.3)\n")
        f.write("- Dense(128) -> ReLU\n")
        f.write("- Dense(1) -> Sigmoid\n\n")
        f.write("Training:\n")
        f.write("- Optimizer: Adam (lr=1e-3)\n")
        f.write("- Loss: Binary Crossentropy\n")
        f.write("- Early Stopping: patience=15\n")
        f.write("- Batch Size: 16\n")
        f.write("- Max Epochs: 100\n")

    print(f"Model configuration saved to {config_file}")

def main():
    """
    Main pipeline execution.
    """
    print("Starting Multimodal Thyroid Cancer Survival Risk Prediction Pipeline")
    print("=" * 70)

    # Step 1: Load and merge datasets
    merged_df, feature_cols, label_col = load_and_merge_datasets()

    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test, scaler, test_ids = preprocess_data(
        merged_df, feature_cols, label_col
    )

    # Step 3: Build model
    input_dim = X_train.shape[1]
    model = build_fusion_model(input_dim)

    # Step 4: Train model
    model, history = train_model(model, X_train, y_train, X_test, y_test)

    # Step 5: Evaluate model
    metrics, y_pred_prob = evaluate_model(model, X_test, y_test)

    # Step 6: Create risk categories
    risk_categories, thresholds = create_risk_categories(y_pred_prob)

    # Step 7: Create visualizations
    create_visualizations(history, y_test, y_pred_prob, metrics)

    # Step 8: Save results
    save_results(test_ids, y_pred_prob, risk_categories, metrics, model)

    print("\n" + "=" * 70)
    print("Pipeline completed successfully!")
    print("Results saved in: results/survival_risk_prediction/")
    print("=" * 70)

    # Print sample predictions
    print("\nSample Predictions:")
    sample_df = pd.DataFrame({
        'Patient_ID': test_ids[:5],
        'Risk_Score': y_pred_prob[:5],
        'Predicted_Risk': risk_categories[:5]
    })
    print(sample_df.to_string(index=False))

if __name__ == "__main__":
    main()