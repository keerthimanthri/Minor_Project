"""
Complete Multimodal Thyroid Cancer Survival Risk Prediction System

This system implements a comprehensive AI-driven clinical decision support tool
for thyroid cancer survival risk prediction using real TCGA-THCA data.

Features:
- Multimodal fusion of genomic and histopathology features
- Real TCGA clinical survival data for label generation
- Clinically meaningful risk stratification
- Class imbalance handling
- Comprehensive evaluation and visualization
- Publication-quality outputs

Author: Generated for VS Code
Date: May 10, 2026
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, auc
)
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Concatenate, BatchNormalization, Dropout
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
from imblearn.over_sampling import SMOTE
from collections import Counter

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def load_and_preprocess_data():
    """
    Load and preprocess all datasets with comprehensive data cleaning.

    Returns:
        merged_df: Cleaned merged dataframe
        feature_info: Dictionary with feature information
    """
    print("=" * 60)
    print("DATA PROCESSING")
    print("=" * 60)

    # Load datasets
    print("Loading datasets...")
    genomic_df = pd.read_csv('genomic_features_tcga.csv')
    histology_df = pd.read_csv('histology_features_clean.csv')
    clinical_df = pd.read_csv('clinical_labels.csv')

    print(f"Genomic dataset: {genomic_df.shape[0]} patients, {genomic_df.shape[1]} columns")
    print(f"Histology dataset: {histology_df.shape[0]} patients, {histology_df.shape[1]} columns")
    print(f"Clinical dataset: {clinical_df.shape[0]} patients, {clinical_df.shape[1]} columns")

    # Remove rows with missing tcga_id
    genomic_df = genomic_df.dropna(subset=['tcga_id'])
    histology_df = histology_df.dropna(subset=['tcga_id'])
    clinical_df = clinical_df.dropna(subset=['tcga_id'])

    print(f"After removing missing tcga_id: Genomic={genomic_df.shape[0]}, Histology={histology_df.shape[0]}, Clinical={clinical_df.shape[0]}")

    # Merge datasets
    merged_df = pd.merge(genomic_df, histology_df, on='tcga_id', how='inner')
    merged_df = pd.merge(merged_df, clinical_df, on='tcga_id', how='inner')

    print(f"Final merged dataset: {merged_df.shape[0]} patients, {merged_df.shape[1]} columns")
    print(f"Number of matched patients: {merged_df.shape[0]}")

    # Remove duplicates based on tcga_id
    initial_count = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=['tcga_id'])
    if len(merged_df) < initial_count:
        print(f"Removed {initial_count - len(merged_df)} duplicate patients")

    return merged_df

def process_features_and_labels(merged_df):
    """
    Process features and generate labels from real clinical data.

    Returns:
        X: Feature matrix
        y: Binary labels (0=Low/Medium, 1=High for training)
        y_multiclass: Multiclass labels for evaluation
        feature_info: Feature dimension info
        label_info: Label distribution info
    """
    print("\n" + "=" * 60)
    print("FEATURE PROCESSING & LABEL GENERATION")
    print("=" * 60)

    # Separate features
    genomic_cols = [f"{i}_x" for i in range(128)]
    histology_cols = [f"{i}_y" for i in range(128)] + [str(i) for i in range(128, 2048)]

    genomic_features = merged_df[genomic_cols].values
    histology_features = merged_df[histology_cols].values

    print(f"Genomic features shape: {genomic_features.shape}")
    print(f"Histology features shape: {histology_features.shape}")

    # Handle NaN and infinite values
    genomic_features = np.nan_to_num(genomic_features, nan=0.0, posinf=0.0, neginf=0.0)
    histology_features = np.nan_to_num(histology_features, nan=0.0, posinf=0.0, neginf=0.0)

    # Remove zero-variance features
    genomic_var = np.var(genomic_features, axis=0)
    histology_var = np.var(histology_features, axis=0)

    genomic_keep = genomic_var > 1e-10
    histology_keep = histology_var > 1e-10

    genomic_features = genomic_features[:, genomic_keep]
    histology_features = histology_features[:, histology_keep]

    print(f"After removing zero-variance features: Genomic={genomic_features.shape[1]}, Histology={histology_features.shape[1]}")

    # Normalize features
    genomic_scaler = StandardScaler()
    histology_scaler = StandardScaler()

    genomic_features_scaled = genomic_scaler.fit_transform(genomic_features)
    histology_features_scaled = histology_scaler.fit_transform(histology_features)

    # Feature fusion
    X = np.concatenate([genomic_features_scaled, histology_features_scaled], axis=1)

    print(f"Fused feature dimension: {X.shape[1]} (Genomic: {genomic_features_scaled.shape[1]} + Histology: {histology_features_scaled.shape[1]})")

    # Generate risk labels from clinical data
    def get_risk_label(row):
        """Generate risk labels based on clinical survival data"""
        if row['vital_status'] == 'Dead':
            return 'High Risk'
        elif pd.isna(row['survival_days']):
            return 'Medium Risk'  # Unknown survival
        elif row['survival_days'] > 1825:  # >5 years
            return 'Low Risk'
        elif row['survival_days'] < 365:  # <1 year
            return 'High Risk'
        else:
            return 'Medium Risk'

    merged_df['risk_category'] = merged_df.apply(get_risk_label, axis=1)

    # Convert to numeric for training (binary: High vs not High)
    risk_mapping = {'Low Risk': 0, 'Medium Risk': 0, 'High Risk': 1}
    y = merged_df['risk_category'].map(risk_mapping).values

    # Multiclass for evaluation
    multiclass_mapping = {'Low Risk': 0, 'Medium Risk': 1, 'High Risk': 2}
    y_multiclass = merged_df['risk_category'].map(multiclass_mapping).values

    # Display label distribution
    print("\nRisk category distribution:")
    risk_counts = merged_df['risk_category'].value_counts()
    for category, count in risk_counts.items():
        print(f"{category}: {count} patients ({count/len(merged_df)*100:.1f}%)")

    feature_info = {
        'genomic_dim': genomic_features_scaled.shape[1],
        'histology_dim': histology_features_scaled.shape[1],
        'fused_dim': X.shape[1]
    }

    label_info = {
        'binary_distribution': Counter(y),
        'multiclass_distribution': Counter(y_multiclass),
        'categories': merged_df['risk_category'].values,
        'patient_ids': merged_df['tcga_id'].values
    }

    return X, y, y_multiclass, feature_info, label_info

def handle_class_imbalance(X, y):
    """
    Detect and handle class imbalance using multiple strategies.

    Returns:
        X_balanced, y_balanced, class_weights
    """
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE HANDLING")
    print("=" * 60)

    print("Original class distribution:", Counter(y))

    # Compute class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
    class_weight_dict = dict(zip(np.unique(y), class_weights))

    print(f"Class weights: {class_weight_dict}")

    # Optional SMOTE oversampling - disabled for small datasets
    print("SMOTE disabled for small datasets to maintain data integrity")
    X_balanced, y_balanced = X, y

    return X_balanced, y_balanced, class_weight_dict

def build_model(input_dim):
    """
    Build the multimodal fusion neural network.

    Returns:
        Compiled Keras model
    """
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE")
    print("=" * 60)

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

    # Compile with learning rate scheduling
    optimizer = Adam(learning_rate=1e-3)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("Model summary:")
    model.summary()

    return model

def train_model(model, X_train, y_train, X_test, y_test, class_weight_dict):
    """
    Train the model with callbacks and monitoring.

    Returns:
        Trained model, training history
    """
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    # Create results directory
    results_dir = Path('results/complete_survival_system')
    results_dir.mkdir(parents=True, exist_ok=True)

    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = ModelCheckpoint(
        results_dir / 'best_model.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    )

    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=16,
        callbacks=[early_stopping, checkpoint, reduce_lr],
        class_weight=class_weight_dict,
        verbose=1
    )

    print(f"Training completed. Best epoch: {len(history.history['loss'])}")
    print(".4f")
    print(".4f")

    return model, history

def evaluate_model(model, X_test, y_test, y_multiclass_test, categories_test):
    """
    Comprehensive model evaluation.

    Returns:
        Dictionary of evaluation metrics
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Predictions
    y_pred_prob = model.predict(X_test).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)

    # Binary metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_test, y_pred_prob)
    except:
        roc_auc = float('nan')

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Specificity
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        specificity = 0

    # Classification report
    try:
        class_report = classification_report(y_test, y_pred, target_names=['Not High Risk', 'High Risk'])
    except:
        class_report = "Unable to generate classification report"

    # Risk categories using fixed thresholds
    risk_categories = []
    for prob in y_pred_prob:
        if prob < 0.3:
            risk_categories.append('Low Risk')
        elif prob < 0.7:
            risk_categories.append('Medium Risk')
        else:
            risk_categories.append('High Risk')

    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")
    if not np.isnan(roc_auc):
        print(".4f")
    print(".4f")

    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(class_report)

    # Detect potential issues
    if accuracy == 1.0 and len(np.unique(y_test)) > 1:
        print("\nWARNING: Perfect accuracy detected - possible overfitting or data leakage")

    if len(np.unique(y_pred)) == 1:
        print(f"\nWARNING: Model predicts only one class ({'High Risk' if y_pred[0] == 1 else 'Not High Risk'})")

    if abs(precision - recall) > 0.3:
        print("\nWARNING: Large gap between precision and recall - potential imbalance issues")

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'specificity': specificity,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'predictions': {
            'probabilities': y_pred_prob,
            'binary': y_pred,
            'risk_categories': risk_categories
        }
    }

    return metrics

def create_visualizations(history, metrics, y_test, y_multiclass_test, categories_test):
    """
    Generate comprehensive visualizations.
    """
    print("\n" + "=" * 60)
    print("VISUALIZATIONS")
    print("=" * 60)

    results_dir = Path('results/complete_survival_system')
    results_dir.mkdir(parents=True, exist_ok=True)

    y_pred_prob = metrics['predictions']['probabilities']
    y_pred = metrics['predictions']['binary']

    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = metrics['confusion_matrix']
    if cm.shape == (2, 2):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not High Risk', 'High Risk'],
                    yticklabels=['Not High Risk', 'High Risk'])
    else:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - Thyroid Cancer Risk Prediction')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(results_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. ROC Curve
    plt.figure(figsize=(8, 6))
    if len(np.unique(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label='.3f')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Thyroid Cancer Risk Prediction')
        plt.legend(loc="lower right")
    else:
        plt.text(0.5, 0.5, 'ROC curve not available\n(single class in test set)',
                ha='center', va='center', transform=plt.gca().transAxes)
    plt.grid(True, alpha=0.3)
    plt.savefig(results_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    if len(np.unique(y_test)) > 1:
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_prob)
        pr_auc = auc(recall_curve, precision_curve)
        plt.plot(recall_curve, precision_curve, color='blue', lw=2,
                label='.3f')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Thyroid Cancer Risk Prediction')
        plt.legend(loc="lower left")
    else:
        plt.text(0.5, 0.5, 'PR curve not available\n(single class in test set)',
                ha='center', va='center', transform=plt.gca().transAxes)
    plt.grid(True, alpha=0.3)
    plt.savefig(results_dir / 'precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Training Curves
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Risk Score Distribution
    ax3.hist(y_pred_prob, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.axvline(x=0.3, color='green', linestyle='--', linewidth=2, label='Low Risk Threshold')
    ax3.axvline(x=0.7, color='red', linestyle='--', linewidth=2, label='High Risk Threshold')
    ax3.set_xlabel('Predicted Risk Score')
    ax3.set_ylabel('Number of Patients')
    ax3.set_title('Risk Score Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Class Distribution
    unique, counts = np.unique(categories_test, return_counts=True)
    ax4.bar(unique, counts, alpha=0.7, color=['green', 'yellow', 'red'])
    ax4.set_xlabel('Risk Category')
    ax4.set_ylabel('Number of Patients')
    ax4.set_title('True Risk Category Distribution')
    ax4.set_xticks([0, 1, 2])
    ax4.set_xticklabels(['Low Risk', 'Medium Risk', 'High Risk'])
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to {results_dir}")

def generate_patient_outputs(test_ids, categories_test, y_pred_prob, risk_categories):
    """
    Generate patient-wise prediction outputs.
    """
    print("\n" + "=" * 60)
    print("PATIENT-WISE OUTPUTS")
    print("=" * 60)

    results_dir = Path('results/complete_survival_system')

    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'Patient_ID': test_ids,
        'Actual_Label': categories_test,
        'Risk_Score': y_pred_prob,
        'Predicted_Risk_Category': risk_categories,
        'Correct_Incorrect': ['Correct' if actual == predicted else 'Incorrect'
                            for actual, predicted in zip(categories_test, risk_categories)]
    })

    # Save predictions
    predictions_file = results_dir / 'predictions.csv'
    predictions_df.to_csv(predictions_file, index=False)

    print(f"Patient predictions saved to {predictions_file}")
    print(f"\nTotal predictions: {len(predictions_df)}")
    print(f"Correct predictions: {sum(predictions_df['Correct_Incorrect'] == 'Correct')}")
    print(f"Accuracy: {sum(predictions_df['Correct_Incorrect'] == 'Correct') / len(predictions_df):.4f}")

    # Display sample predictions
    print("\nSample Predictions:")
    sample = predictions_df.head(10)
    print(sample.to_string(index=False))

    return predictions_df

def save_evaluation_metrics(metrics):
    """
    Save evaluation metrics to CSV.
    """
    results_dir = Path('results/complete_survival_system')

    # Create metrics dataframe
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'ROC_AUC', 'Specificity'],
        'Value': [
            metrics['accuracy'],
            metrics['precision'],
            metrics['recall'],
            metrics['f1_score'],
            metrics['roc_auc'] if not np.isnan(metrics['roc_auc']) else 'N/A',
            metrics['specificity']
        ]
    })

    metrics_file = results_dir / 'evaluation_metrics.csv'
    metrics_df.to_csv(metrics_file, index=False)

    # Save classification report
    report_file = results_dir / 'classification_report.txt'
    with open(report_file, 'w') as f:
        f.write("Thyroid Cancer Survival Risk Prediction - Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(metrics['classification_report'])

    print(f"Evaluation metrics saved to {metrics_file}")
    print(f"Classification report saved to {report_file}")

def save_model_and_config(model):
    """
    Save trained model and configuration.
    """
    results_dir = Path('results/complete_survival_system')

    # Save model
    model_file = results_dir / 'trained_model.h5'
    model.save(model_file)
    print(f"Trained model saved to {model_file}")

    # Save configuration
    config_file = results_dir / 'model_config.txt'
    with open(config_file, 'w') as f:
        f.write("Complete Multimodal Thyroid Cancer Survival Risk Prediction System\n")
        f.write("=" * 70 + "\n")
        f.write("Model Architecture:\n")
        f.write("- Dense(512) -> ReLU -> BatchNorm -> Dropout(0.3)\n")
        f.write("- Dense(256) -> ReLU -> BatchNorm -> Dropout(0.3)\n")
        f.write("- Dense(128) -> ReLU\n")
        f.write("- Dense(1) -> Sigmoid\n\n")
        f.write("Training Configuration:\n")
        f.write("- Optimizer: Adam (lr=1e-3 with ReduceLROnPlateau)\n")
        f.write("- Loss: Binary Crossentropy\n")
        f.write("- Early Stopping: patience=20\n")
        f.write("- Model Checkpointing: Best validation loss\n")
        f.write("- Batch Size: 16\n")
        f.write("- Max Epochs: 100\n")
        f.write("- Class Weighting: Balanced\n\n")
        f.write("Risk Categories (Fixed Thresholds):\n")
        f.write("- Low Risk: 0.0 <= Score < 0.3\n")
        f.write("- Medium Risk: 0.3 <= Score < 0.7\n")
        f.write("- High Risk: 0.7 <= Score <= 1.0\n")

    print(f"Model configuration saved to {config_file}")

def final_report(feature_info, label_info, history, metrics, X_train, X_test):
    """
    Generate final comprehensive report.
    """
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)

    print("DATA SUMMARY:")
    print(f"- Total patients used: {len(label_info['patient_ids'])}")
    print(f"- Train set size: {X_train.shape[0]} patients")
    print(f"- Test set size: {X_test.shape[0]} patients")
    print(f"- Feature dimensions: Genomic={feature_info['genomic_dim']}, Histology={feature_info['histology_dim']}, Fused={feature_info['fused_dim']}")

    print("\nCLASS BALANCE:")
    total = sum(label_info['binary_distribution'].values())
    for cls, count in label_info['binary_distribution'].items():
        label_name = 'High Risk' if cls == 1 else 'Not High Risk'
        print(".1f")

    print("\nTRAINING RESULTS:")
    print(f"- Best validation loss: {min(history.history['val_loss']):.4f}")
    print(f"- Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"- Training epochs: {len(history.history['loss'])}")

    print("\nTEST PERFORMANCE:")
    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")
    if not np.isnan(metrics['roc_auc']):
        print(".4f")
    print(".4f")

    print("\nMODEL RELIABILITY ANALYSIS:")

    # Generalization check
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    test_acc = metrics['accuracy']

    if abs(train_acc - val_acc) < 0.1 and abs(val_acc - test_acc) < 0.1:
        print("- Model generalizes well (no significant overfitting)")
    elif train_acc > val_acc + 0.1:
        print("- Warning: Potential overfitting detected")
    else:
        print("- Model shows reasonable generalization")

    # Class imbalance impact
    if len(label_info['binary_distribution']) > 1:
        minority_ratio = min(label_info['binary_distribution'].values()) / max(label_info['binary_distribution'].values())
        if minority_ratio < 0.1:
            print("- Severe class imbalance may affect performance")
        elif minority_ratio < 0.3:
            print("- Moderate class imbalance detected")
        else:
            print("- Class balance is acceptable")

    # Clinical reliability
    if metrics['recall'] > 0.8 and metrics['precision'] > 0.7:
        print("- Model shows good clinical reliability for risk prediction")
    elif metrics['recall'] < 0.6:
        print("- Warning: Low sensitivity may miss high-risk patients")
    else:
        print("- Model reliability needs clinical validation")

    print("\nAll outputs saved in: results/complete_survival_system/")

def main():
    """
    Main execution pipeline.
    """
    print("Complete Multimodal Thyroid Cancer Survival Risk Prediction System")
    print("=" * 70)

    # 1. Data Processing
    merged_df = load_and_preprocess_data()

    # 2. Feature Processing & Label Generation
    X, y, y_multiclass, feature_info, label_info = process_features_and_labels(merged_df)

    # 3. Class Imbalance Handling
    X_balanced, y_balanced, class_weight_dict = handle_class_imbalance(X, y)

    # 4. Train/Test Split
    X_train, X_test, y_train, y_test, y_multiclass_train, y_multiclass_test, categories_train, categories_test, train_ids, test_ids = train_test_split(
        X_balanced, y_balanced, y_multiclass, label_info['categories'], label_info['patient_ids'],
        test_size=0.2, random_state=42, stratify=y_balanced
    )

    # 5. Build Model
    model = build_model(X_train.shape[1])

    # 6. Train Model
    model, history = train_model(model, X_train, y_train, X_test, y_test, class_weight_dict)

    # 7. Evaluate Model
    metrics = evaluate_model(model, X_test, y_test, y_multiclass_test, categories_test)

    # 8. Create Visualizations
    create_visualizations(history, metrics, y_test, y_multiclass_test, categories_test)

    # 9. Generate Patient Outputs
    predictions_df = generate_patient_outputs(test_ids, categories_test,
                                            metrics['predictions']['probabilities'],
                                            metrics['predictions']['risk_categories'])

    # 10. Save Everything
    save_evaluation_metrics(metrics)
    save_model_and_config(model)

    # 11. Final Report
    final_report(feature_info, label_info, history, metrics, X_train, X_test)

if __name__ == "__main__":
    main()