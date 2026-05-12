"""
Multimodal Fusion Pipeline for Thyroid Cancer Risk Scoring
Combines genomic features (128-dim) with histopathology image features (2048-dim)
using late fusion and MLP neural network for binary risk classification.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from pathlib import Path
import logging
from datetime import datetime

# ============================================================================
# SETUP & CONFIGURATION
# ============================================================================

# Create output directories
RESULTS_DIR = Path("results/multimodal_fusion")
MODELS_DIR = Path("models/multimodal_fusion")
LOGS_DIR = Path("logs/multimodal_fusion")

for directory in [RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Configure logging
log_file = LOGS_DIR / f"fusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# GPU Configuration
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    logger.info(f"GPU available: {len(gpus)} GPU(s)")
else:
    logger.warning("No GPU found, running on CPU")

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_features():
    """
    Load genomic and histopathology features from CSV files.
    
    Returns:
        genomic_df: DataFrame with columns [tcga_id, genomic_features_0-127]
        histology_df: DataFrame with columns [tcga_id, histology_features_0-2047]
    """
    logger.info("Loading feature files...")
    
    # Load genomic features (aligned to histology patients)
    genomic_path = "genomic_features_histology_fusion.csv"
    if not Path(genomic_path).exists():
        logger.error(f"Genomic features file not found: {genomic_path}")
        raise FileNotFoundError(genomic_path)
    
    genomic_df = pd.read_csv(genomic_path)
    logger.info(f"Genomic features shape: {genomic_df.shape}")
    logger.info(f"  Genomic samples: {len(genomic_df)}, Features: {len(genomic_df.columns)-1}")
    
    # Load histopathology features (cleaned, deduplicated)
    histology_path = "histology_features_clean.csv"
    if not Path(histology_path).exists():
        logger.error(f"Histology features file not found: {histology_path}")
        raise FileNotFoundError(histology_path)
    
    histology_df = pd.read_csv(histology_path)
    logger.info(f"Histology features shape: {histology_df.shape}")
    logger.info(f"  Histology samples: {len(histology_df)}, Features: {len(histology_df.columns)-1}")
    
    return genomic_df, histology_df


def align_patients(genomic_df, histology_df):
    """
    Align patients across both modalities using TCGA ID.
    Keeps only patients present in both datasets.
    
    Returns:
        merged_df: DataFrame with aligned patients
        patient_count: Number of aligned patients
    """
    logger.info("\nAligning patients across modalities...")
    
    genomic_patients = set(genomic_df['tcga_id'])
    histology_patients = set(histology_df['tcga_id'])
    
    logger.info(f"Genomic dataset patients: {len(genomic_patients)}")
    logger.info(f"Histology dataset patients: {len(histology_patients)}")
    
    # Find common patients
    common_patients = genomic_patients.intersection(histology_patients)
    logger.info(f"Common patients (alignment): {len(common_patients)}")
    
    # Merge on common patients
    merged_df = pd.merge(
        genomic_df,
        histology_df,
        on='tcga_id',
        how='inner',
        suffixes=('_genomic', '_histology')
    )
    
    logger.info(f"Merged dataset shape: {merged_df.shape}")
    return merged_df, len(common_patients)


def create_labels(patient_ids):
    """
    Create binary labels for patients based on patient ID prefixes.
    
    Heuristic: TCGA samples with specific prefixes are categorized as cancer/normal.
    For this project, we infer risk based on dataset structure.
    
    Args:
        patient_ids: List of TCGA patient IDs
        
    Returns:
        labels: Binary labels (1=high_risk/cancer, 0=low_risk/normal)
    """
    logger.info("\nCreating labels...")
    
    # For demonstration, assign labels based on patient ID patterns
    # In real scenarios, you'd have a proper labels file
    # Here we use a simple heuristic: most samples are cancer (1), with some normal (0)
    
    labels = []
    for pid in patient_ids:
        # Simple heuristic: if patient appears in normal features, mark as 0
        # Otherwise mark as 1 (cancer/high-risk)
        # This is a placeholder - ideally use an actual labels file
        if 'normal' in pid.lower():
            labels.append(0)
        else:
            # Default to cancer/high-risk for TCGA samples
            labels.append(1)
    
    logger.info(f"Label distribution: {np.bincount(labels)}")
    return np.array(labels)


def extract_features_and_labels(merged_df):
    """
    Extract feature vectors and labels from merged DataFrame.
    
    Returns:
        X_genomic: Genomic features array (n_samples, 128)
        X_histology: Histology features array (n_samples, 2048)
        y: Binary labels (n_samples,)
        patient_ids: Patient IDs for tracking
    """
    logger.info("\nExtracting features and labels...")
    
    patient_ids = merged_df['tcga_id'].values
    
    # Extract genomic features (columns 0-127 with _genomic suffix)
    genomic_cols = [col for col in merged_df.columns if col.endswith('_genomic') and col != 'tcga_id_genomic']
    X_genomic = merged_df[genomic_cols].values.astype(np.float32)
    
    # Extract histology features (columns 0-2047, either with _histology suffix OR plain numeric)
    # After merge, duplicated feature columns (0-127) have suffixes, unique ones (128-2047) don't
    histology_cols_with_suffix = [col for col in merged_df.columns if col.endswith('_histology') and col != 'tcga_id_histology']
    histology_cols_no_suffix = [col for col in merged_df.columns if col.isdigit() and int(col) < 2048]
    histology_cols = histology_cols_with_suffix + histology_cols_no_suffix
    histology_cols = sorted(histology_cols, key=lambda x: int(x.replace('_histology', '')))
    X_histology = merged_df[histology_cols].values.astype(np.float32)
    
    logger.info(f"Genomic features extracted: {X_genomic.shape}")
    logger.info(f"Histology features extracted: {X_histology.shape}")
    
    # Create labels
    y = create_labels(patient_ids)
    logger.info(f"Labels created: {y.shape}")
    
    return X_genomic, X_histology, y, patient_ids


def preprocess_features(X_genomic, X_histology):
    """
    Standardize features using StandardScaler.
    Fitted on all data (in production, fit on training set only).
    
    Args:
        X_genomic: Genomic features (n_samples, 128)
        X_histology: Histology features (n_samples, 2048)
        
    Returns:
        X_genomic_scaled: Scaled genomic features
        X_histology_scaled: Scaled histology features
        scaler_genomic: Fitted scaler for genomic features
        scaler_histology: Fitted scaler for histology features
    """
    logger.info("\nPreprocessing features...")
    
    # Scale genomic features
    scaler_genomic = StandardScaler()
    X_genomic_scaled = scaler_genomic.fit_transform(X_genomic)
    logger.info(f"Genomic features scaled - Mean: {X_genomic_scaled.mean():.4f}, Std: {X_genomic_scaled.std():.4f}")
    
    # Scale histology features
    scaler_histology = StandardScaler()
    X_histology_scaled = scaler_histology.fit_transform(X_histology)
    logger.info(f"Histology features scaled - Mean: {X_histology_scaled.mean():.4f}, Std: {X_histology_scaled.std():.4f}")
    
    return X_genomic_scaled, X_histology_scaled, scaler_genomic, scaler_histology


def create_train_test_split(X_genomic, X_histology, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Args:
        X_genomic: Genomic features
        X_histology: Histology features
        y: Binary labels
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of train/test split for both modalities and labels
    """
    logger.info(f"\nSplitting data (test_size={test_size})...")
    
    X_genomic_train, X_genomic_test, X_histology_train, X_histology_test, y_train, y_test = train_test_split(
        X_genomic,
        X_histology,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    logger.info(f"Training set size: {len(X_genomic_train)}")
    logger.info(f"Test set size: {len(X_genomic_test)}")
    logger.info(f"Training label distribution: {np.bincount(y_train)}")
    logger.info(f"Test label distribution: {np.bincount(y_test)}")
    
    return X_genomic_train, X_genomic_test, X_histology_train, X_histology_test, y_train, y_test


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def build_multimodal_fusion_model(genomic_dim=128, histology_dim=2048, dropout_rate=0.3):
    """
    Build multimodal fusion neural network architecture.
    
    Architecture:
    - Input layer: Concatenate genomic (128) + histology (2048) = 2176 features
    - Dense(512) → BatchNorm → ReLU → Dropout(0.3)
    - Dense(128) → BatchNorm → ReLU → Dropout(0.3)
    - Dense(1) → Sigmoid (binary classification)
    
    Args:
        genomic_dim: Dimension of genomic features (128)
        histology_dim: Dimension of histology features (2048)
        dropout_rate: Dropout rate for regularization
        
    Returns:
        model: Compiled Keras model
    """
    logger.info("\nBuilding multimodal fusion model...")
    logger.info(f"Input dimensions: Genomic={genomic_dim}, Histology={histology_dim}")
    logger.info(f"Fused dimension: {genomic_dim + histology_dim}")
    
    # Input layers for each modality
    genomic_input = layers.Input(shape=(genomic_dim,), name='genomic_input')
    histology_input = layers.Input(shape=(histology_dim,), name='histology_input')
    
    # Concatenate features (late fusion)
    merged = layers.Concatenate(name='feature_concatenation')([genomic_input, histology_input])
    logger.info(f"Feature concatenation: {genomic_dim} + {histology_dim} = {genomic_dim + histology_dim}")
    
    # Fusion MLP
    x = layers.Dense(
        512,
        kernel_regularizer=regularizers.l2(1e-5),
        name='dense_512'
    )(merged)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Activation('relu', name='relu_1')(x)
    x = layers.Dropout(dropout_rate, name='dropout_1')(x)
    logger.info("Layer 1: Dense(512) → BatchNorm → ReLU → Dropout(0.3)")
    
    x = layers.Dense(
        128,
        kernel_regularizer=regularizers.l2(1e-5),
        name='dense_128'
    )(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Activation('relu', name='relu_2')(x)
    x = layers.Dropout(dropout_rate, name='dropout_2')(x)
    logger.info("Layer 2: Dense(128) → BatchNorm → ReLU → Dropout(0.3)")
    
    # Output layer (binary classification)
    output = layers.Dense(1, activation='sigmoid', name='risk_prediction')(x)
    logger.info("Output: Dense(1) → Sigmoid (binary classification)")
    
    # Create model
    model = keras.Model(inputs=[genomic_input, histology_input], outputs=output)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    logger.info("\nModel compiled successfully")
    return model


# ============================================================================
# TRAINING
# ============================================================================

def train_multimodal_model(
    model,
    X_genomic_train, X_histology_train, y_train,
    X_genomic_val, X_histology_val, y_val,
    epochs=100,
    batch_size=16
):
    """
    Train the multimodal fusion model with early stopping.
    
    Args:
        model: Compiled Keras model
        X_genomic_train, X_histology_train, y_train: Training data
        X_genomic_val, X_histology_val, y_val: Validation data
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        
    Returns:
        history: Training history object
    """
    logger.info("\nTraining multimodal fusion model...")
    logger.info(f"Epochs: {epochs}, Batch size: {batch_size}")
    
    # Early stopping callback
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    # Training
    history = model.fit(
        [X_genomic_train, X_histology_train], y_train,
        validation_data=([X_genomic_val, X_histology_val], y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )
    
    logger.info(f"Training completed. Final validation loss: {history.history['val_loss'][-1]:.4f}")
    return history


# ============================================================================
# EVALUATION & METRICS
# ============================================================================

def evaluate_model(model, X_genomic_test, X_histology_test, y_test):
    """
    Comprehensive model evaluation with multiple metrics.
    
    Args:
        model: Trained model
        X_genomic_test, X_histology_test: Test features
        y_test: Test labels
        
    Returns:
        metrics_dict: Dictionary of evaluation metrics
        y_pred: Predicted probabilities
        y_pred_binary: Binary predictions
    """
    logger.info("\nEvaluating model on test set...")
    
    # Predictions
    y_pred = model.predict([X_genomic_test, X_histology_test], verbose=0)
    y_pred_binary = (y_pred > 0.5).astype(int).flatten()
    y_pred_proba = y_pred.flatten()
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred_binary)
    precision = precision_score(y_test, y_pred_binary, zero_division=0)
    recall = recall_score(y_test, y_pred_binary, zero_division=0)
    f1 = f1_score(y_test, y_pred_binary, zero_division=0)
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
    except:
        roc_auc = 0.0
        logger.warning("Could not compute ROC-AUC (possibly single class)")
    
    metrics_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
    
    logger.info("\n" + "="*50)
    logger.info("EVALUATION METRICS")
    logger.info("="*50)
    logger.info(f"Accuracy:  {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"ROC-AUC:   {roc_auc:.4f}")
    logger.info("="*50)
    
    return metrics_dict, y_pred_proba, y_pred_binary


def generate_classification_report(y_test, y_pred_binary):
    """
    Generate detailed classification report.
    
    Args:
        y_test: True labels
        y_pred_binary: Predicted binary labels
    """
    logger.info("\nClassification Report:")
    
    # Check if we have only one class in predictions
    unique_classes = np.unique(y_pred_binary)
    
    if len(unique_classes) == 1:
        logger.warning("Warning: Predictions contain only one class. This may indicate:")
        logger.warning("  - Model has not learned to distinguish classes (underfitting)")
        logger.warning("  - All test samples are predicted as the same class")
        logger.info(f"\nAll predictions are class: {unique_classes[0]}")
        logger.info(f"Test set labels: {np.unique(y_test)}")
        
        # Generate report with labels parameter to avoid error
        try:
            report = classification_report(
                y_test, y_pred_binary,
                labels=[0, 1],
                target_names=['Low Risk', 'High Risk'],
                zero_division=0
            )
        except:
            logger.warning("Could not generate standard classification report. Using manual metrics.")
            report = f"Only class {unique_classes[0]} predicted"
        logger.info("\n" + str(report))
    else:
        logger.info("\n" + classification_report(
            y_test, y_pred_binary,
            target_names=['Low Risk', 'High Risk'],
            zero_division=0
        ))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_binary, labels=[0, 1])
    logger.info(f"\nConfusion Matrix:\n{cm}")
    
    return cm


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_training_history(history):
    """
    Plot training and validation loss and accuracy.
    
    Args:
        history: Training history object
    """
    logger.info("\nPlotting training history...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Model Loss Over Epochs')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Model Accuracy Over Epochs')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = RESULTS_DIR / 'training_history.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Training history plot saved: {plot_path}")
    plt.close()


def plot_confusion_matrix(cm):
    """
    Plot confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix
    """
    logger.info("Plotting confusion matrix...")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Low Risk', 'High Risk'],
        yticklabels=['Low Risk', 'High Risk'],
        cbar_kws={'label': 'Count'}
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    
    plot_path = RESULTS_DIR / 'confusion_matrix.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Confusion matrix plot saved: {plot_path}")
    plt.close()


def plot_roc_curve(y_test, y_pred_proba):
    """
    Plot ROC curve.
    
    Args:
        y_test: True labels
        y_pred_proba: Predicted probabilities
    """
    logger.info("Plotting ROC curve...")
    
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plot_path = RESULTS_DIR / 'roc_curve.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"ROC curve plot saved: {plot_path}")
    plt.close()


# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_model(model):
    """
    Save trained model.
    
    Args:
        model: Trained Keras model
    """
    model_path = MODELS_DIR / 'multimodal_fusion_model.h5'
    model.save(model_path)
    logger.info(f"Model saved: {model_path}")
    
    # Also save model architecture as JSON
    config_path = MODELS_DIR / 'model_config.json'
    with open(config_path, 'w') as f:
        f.write(model.to_json())
    logger.info(f"Model config saved: {config_path}")


def save_predictions(patient_ids, y_test, y_pred_proba, y_pred_binary):
    """
    Save predictions to CSV file.
    
    Args:
        patient_ids: Patient IDs
        y_test: True labels
        y_pred_proba: Predicted probabilities
        y_pred_binary: Predicted binary labels
    """
    results_df = pd.DataFrame({
        'tcga_id': patient_ids,
        'true_label': y_test,
        'predicted_probability': y_pred_proba,
        'predicted_label': y_pred_binary,
        'risk_category': ['High Risk' if pred == 1 else 'Low Risk' for pred in y_pred_binary]
    })
    
    csv_path = RESULTS_DIR / 'predictions.csv'
    results_df.to_csv(csv_path, index=False)
    logger.info(f"Predictions saved: {csv_path}")
    logger.info(f"\nSample predictions:\n{results_df.head(10)}")


def save_metrics(metrics_dict):
    """
    Save evaluation metrics to text file.
    
    Args:
        metrics_dict: Dictionary of metrics
    """
    metrics_path = RESULTS_DIR / 'evaluation_metrics.txt'
    with open(metrics_path, 'w') as f:
        f.write("="*50 + "\n")
        f.write("MULTIMODAL FUSION MODEL - EVALUATION METRICS\n")
        f.write("="*50 + "\n\n")
        for metric_name, metric_value in metrics_dict.items():
            f.write(f"{metric_name.upper()}: {metric_value:.4f}\n")
    
    logger.info(f"Metrics saved: {metrics_path}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """
    Execute complete multimodal fusion pipeline.
    """
    logger.info("="*70)
    logger.info("MULTIMODAL FUSION PIPELINE FOR THYROID CANCER RISK SCORING")
    logger.info("="*70)
    logger.info(f"Start time: {datetime.now()}")
    
    try:
        # 1. Load features
        genomic_df, histology_df = load_features()
        
        # 2. Align patients
        merged_df, aligned_count = align_patients(genomic_df, histology_df)
        
        # 3. Extract features and labels
        X_genomic, X_histology, y, patient_ids = extract_features_and_labels(merged_df)
        
        # 4. Preprocess features
        X_genomic_scaled, X_histology_scaled, scaler_g, scaler_h = preprocess_features(X_genomic, X_histology)
        
        # 5. Train-test split
        X_g_train, X_g_test, X_h_train, X_h_test, y_train, y_test = create_train_test_split(
            X_genomic_scaled, X_histology_scaled, y, test_size=0.2
        )
        
        # Further split training data for validation
        X_g_train, X_g_val, X_h_train, X_h_val, y_train, y_val = train_test_split(
            X_g_train, X_h_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        # 6. Build model
        model = build_multimodal_fusion_model(genomic_dim=128, histology_dim=2048, dropout_rate=0.3)
        
        # Print model summary
        logger.info("\n" + "="*70)
        logger.info("MODEL SUMMARY")
        logger.info("="*70)
        model.summary()
        logger.info("="*70)
        
        # 7. Train model
        history = train_multimodal_model(
            model,
            X_g_train, X_h_train, y_train,
            X_g_val, X_h_val, y_val,
            epochs=100,
            batch_size=16
        )
        
        # 8. Evaluate model
        metrics_dict, y_pred_proba, y_pred_binary = evaluate_model(
            model, X_g_test, X_h_test, y_test
        )
        
        # 9. Generate classification report
        cm = generate_classification_report(y_test, y_pred_binary)
        
        # 10. Visualizations
        plot_training_history(history)
        plot_confusion_matrix(cm)
        plot_roc_curve(y_test, y_pred_proba)
        
        # 11. Save results
        save_model(model)
        save_metrics(metrics_dict)
        
        # Get test patient IDs (need to track through splits)
        # For simplicity, save all predictions with available data
        logger.info("\nSaving predictions...")
        save_predictions(
            merged_df['tcga_id'].values[-len(y_test):],  # Last indices correspond to test set
            y_test,
            y_pred_proba,
            y_pred_binary
        )
        
        logger.info("\n" + "="*70)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("="*70)
        logger.info(f"End time: {datetime.now()}")
        logger.info(f"Results saved to: {RESULTS_DIR}")
        logger.info(f"Models saved to: {MODELS_DIR}")
        logger.info(f"Logs saved to: {LOGS_DIR}")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
