"""
Evaluation metrics and utilities for histopathology risk scoring.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List
import logging

logger = logging.getLogger(__name__)

def calculate_classification_metrics(y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   y_pred_proba: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
    metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
    metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')

    # AUC if probabilities available
    if y_pred_proba is not None:
        try:
            if y_pred_proba.shape[1] == 2:  # Binary case
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            else:  # Multi-class
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
        except Exception as e:
            logger.warning(f"Could not calculate AUC: {e}")
            metrics['auc'] = None

    return metrics

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    metrics['mse'] = mean_squared_error(y_true, y_pred)
    metrics['rmse'] = np.sqrt(metrics['mse'])
    metrics['r2_score'] = r2_score(y_true, y_pred)

    return metrics

def plot_confusion_matrix(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         class_names: List[str],
                         save_path: str = None) -> plt.Figure:
    """
    Plot confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Class names
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")

    return plt.gcf()

def plot_roc_curve(y_true: np.ndarray,
                  y_pred_proba: np.ndarray,
                  class_names: List[str],
                  save_path: str = None) -> plt.Figure:
    """
    Plot ROC curve for multi-class classification.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        class_names: Class names
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc

    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    n_classes = len(class_names)

    plt.figure(figsize=(8, 6))

    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        plt.plot(fpr[i], tpr[i], label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc="lower right")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved ROC curve to {save_path}")

    return plt.gcf()

def plot_regression_results(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          save_path: str = None) -> plt.Figure:
    """
    Plot regression results: predicted vs true values.

    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('True Risk Score')
    plt.ylabel('Predicted Risk Score')
    plt.title('Regression Results')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved regression plot to {save_path}")

    return plt.gcf()

def plot_training_history(history: Dict[str, List[float]],
                         save_path: str = None) -> plt.Figure:
    """
    Plot training history.

    Args:
        history: Training history dictionary
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    plt.figure(figsize=(12, 4))

    # Loss
    plt.subplot(1, 3, 1)
    plt.plot(history['loss'], label='Training Loss')
    if 'val_loss' in history:
        plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy (if available)
    if 'accuracy' in history:
        plt.subplot(1, 3, 2)
        plt.plot(history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history:
            plt.plot(history['val_accuracy'], label='Validation Accuracy')
        plt.title('Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

    # MAE (if available)
    if 'mae' in history:
        plt.subplot(1, 3, 3)
        plt.plot(history['mae'], label='Training MAE')
        if 'val_mae' in history:
            plt.plot(history['val_mae'], label='Validation MAE')
        plt.title('MAE')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved training history to {save_path}")

    return plt.gcf()

def generate_classification_report(y_true: np.ndarray,
                                 y_pred: np.ndarray,
                                 class_names: List[str],
                                 save_path: str = None) -> str:
    """
    Generate detailed classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Class names
        save_path: Path to save report

    Returns:
        Classification report string
    """
    report = classification_report(y_true, y_pred, target_names=class_names)

    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        logger.info(f"Saved classification report to {save_path}")

    return report

def save_metrics_to_csv(metrics: Dict[str, float],
                       save_path: str) -> None:
    """
    Save metrics to CSV file.

    Args:
        metrics: Metrics dictionary
        save_path: Path to save CSV
    """
    df = pd.DataFrame([metrics])
    df.to_csv(save_path, index=False)
    logger.info(f"Saved metrics to {save_path}")

def calculate_patient_level_metrics(y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  patient_ids: List[str],
                                  task_mode: str) -> Dict[str, float]:
    """
    Calculate metrics at patient level (accounting for potential duplicates).

    Args:
        y_true: True labels/scores
        y_pred: Predicted labels/scores
        patient_ids: Patient IDs
        task_mode: 'classification' or 'regression'

    Returns:
        Patient-level metrics
    """
    # Remove duplicates by taking first occurrence per patient
    df = pd.DataFrame({
        'patient_id': patient_ids,
        'y_true': y_true,
        'y_pred': y_pred
    })

    df_unique = df.drop_duplicates(subset='patient_id')

    if task_mode == 'classification':
        return calculate_classification_metrics(
            df_unique['y_true'].values,
            df_unique['y_pred'].values
        )
    else:
        return calculate_regression_metrics(
            df_unique['y_true'].values,
            df_unique['y_pred'].values
        )