"""
Visualization utilities for histopathology risk scoring.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

def plot_embedding_visualization(features: np.ndarray,
                               labels: np.ndarray,
                               method: str = 'tsne',
                               class_names: List[str] = None,
                               save_path: str = None) -> plt.Figure:
    """
    Visualize patient embeddings using dimensionality reduction.

    Args:
        features: Patient embeddings
        labels: Patient labels
        method: 'tsne', 'pca', or 'umap'
        class_names: Class names for legend
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)-1))
    elif method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
    elif method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")

    try:
        embeddings_2d = reducer.fit_transform(features)
    except Exception as e:
        logger.error(f"Failed to reduce dimensions: {e}")
        return None

    plt.figure(figsize=(10, 8))

    if class_names:
        for i, class_name in enumerate(class_names):
            mask = labels == i
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       label=class_name, alpha=0.7)
        plt.legend()
    else:
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(label='Risk Score' if len(np.unique(labels)) > 3 else 'Class')

    plt.title(f'Patient Embeddings ({method.upper()})')
    plt.xlabel(f'{method.upper()} 1')
    plt.ylabel(f'{method.upper()} 2')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved embedding visualization to {save_path}")

    return plt.gcf()

def plot_attention_heatmap(attention_weights: np.ndarray,
                          patch_names: List[str],
                          patient_id: str,
                          save_path: str = None) -> plt.Figure:
    """
    Plot attention heatmap for a patient's patches.

    Args:
        attention_weights: Attention weights array (num_patches,)
        patch_names: Patch names
        patient_id: Patient ID
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    plt.figure(figsize=(12, 6))

    # Sort by attention weight
    sorted_idx = np.argsort(attention_weights.squeeze())[::-1]
    sorted_weights = attention_weights.squeeze()[sorted_idx]
    sorted_names = [patch_names[i] for i in sorted_idx]

    plt.barh(range(len(sorted_weights)), sorted_weights)
    plt.yticks(range(len(sorted_names)), sorted_names)
    plt.xlabel('Attention Weight')
    plt.title(f'Attention Weights for Patient {patient_id}')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved attention heatmap to {save_path}")

    return plt.gcf()

def plot_feature_importance(feature_importance: np.ndarray,
                           feature_names: List[str] = None,
                           top_k: int = 20,
                           save_path: str = None) -> plt.Figure:
    """
    Plot feature importance.

    Args:
        feature_importance: Feature importance scores
        feature_names: Feature names
        top_k: Number of top features to show
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    # Get top k features
    if len(feature_importance) > top_k:
        top_idx = np.argsort(feature_importance)[-top_k:]
        importance = feature_importance[top_idx]
        names = [feature_names[i] if feature_names else f'Feature {i}' for i in top_idx]
    else:
        importance = feature_importance
        names = feature_names if feature_names else [f'Feature {i}' for i in range(len(feature_importance))]

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importance)), importance)
    plt.yticks(range(len(names)), names)
    plt.xlabel('Importance Score')
    plt.title(f'Top {top_k} Feature Importance')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved feature importance plot to {save_path}")

    return plt.gcf()

def plot_risk_distribution(labels: np.ndarray,
                          predictions: np.ndarray,
                          class_names: List[str] = None,
                          task_mode: str = 'classification',
                          save_path: str = None) -> plt.Figure:
    """
    Plot risk score/label distribution.

    Args:
        labels: True labels/scores
        predictions: Predicted labels/scores
        class_names: Class names
        task_mode: 'classification' or 'regression'
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    if task_mode == 'classification':
        # True labels
        true_counts = np.bincount(labels)
        ax1.bar(range(len(true_counts)), true_counts, alpha=0.7, label='True')
        ax1.set_title('True Risk Classes')
        ax1.set_xlabel('Risk Class')
        ax1.set_ylabel('Count')
        if class_names:
            ax1.set_xticks(range(len(class_names)))
            ax1.set_xticklabels(class_names)

        # Predictions
        pred_counts = np.bincount(predictions)
        ax2.bar(range(len(pred_counts)), pred_counts, alpha=0.7, color='orange', label='Predicted')
        ax2.set_title('Predicted Risk Classes')
        ax2.set_xlabel('Risk Class')
        ax2.set_ylabel('Count')
        if class_names:
            ax2.set_xticks(range(len(class_names)))
            ax2.set_xticklabels(class_names)
    else:
        # Regression
        ax1.hist(labels, bins=20, alpha=0.7, label='True')
        ax1.set_title('True Risk Scores')
        ax1.set_xlabel('Risk Score')
        ax1.set_ylabel('Frequency')

        ax2.hist(predictions, bins=20, alpha=0.7, color='orange', label='Predicted')
        ax2.set_title('Predicted Risk Scores')
        ax2.set_xlabel('Risk Score')
        ax2.set_ylabel('Frequency')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved risk distribution plot to {save_path}")

    return plt.gcf()

def create_comprehensive_report(metrics: Dict[str, float],
                              training_history: Dict[str, List[float]],
                              task_mode: str,
                              save_dir: str) -> None:
    """
    Create comprehensive evaluation report with multiple plots.

    Args:
        metrics: Evaluation metrics
        training_history: Training history
        task_mode: Task mode
        save_dir: Directory to save plots
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    # Training history
    plot_training_history(training_history, os.path.join(save_dir, 'training_history.png'))

    # Metrics summary
    plt.figure(figsize=(8, 6))
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())

    plt.barh(metric_names, metric_values)
    plt.title('Evaluation Metrics')
    plt.xlabel('Score')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()

    logger.info(f"Created comprehensive report in {save_dir}")

def plot_attention_evolution(attention_history: List[np.ndarray],
                           patient_id: str,
                           save_path: str = None) -> plt.Figure:
    """
    Plot how attention weights evolve during training.

    Args:
        attention_history: List of attention weights per epoch
        patient_id: Patient ID
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    if not attention_history:
        return None

    plt.figure(figsize=(12, 8))

    # Plot attention for each patch over epochs
    attention_array = np.array(attention_history)  # (epochs, num_patches)

    for patch_idx in range(attention_array.shape[1]):
        plt.plot(attention_array[:, patch_idx], label=f'Patch {patch_idx}', alpha=0.7)

    plt.xlabel('Epoch')
    plt.ylabel('Attention Weight')
    plt.title(f'Attention Evolution for Patient {patient_id}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved attention evolution plot to {save_path}")

    return plt.gcf()

def visualize_patch_attention_on_image(attention_weights: np.ndarray,
                                     patch_coords: List[Tuple[int, int]],
                                     slide_image: np.ndarray = None,
                                     save_path: str = None) -> plt.Figure:
    """
    Visualize attention weights overlaid on histology image.

    Args:
        attention_weights: Attention weights for patches
        patch_coords: Patch coordinates (x, y)
        slide_image: Slide image (thumbnail)
        save_path: Path to save plot

    Returns:
        Matplotlib figure
    """
    if slide_image is None:
        # Create blank canvas
        max_x = max(coord[0] for coord in patch_coords) + 224
        max_y = max(coord[1] for coord in patch_coords) + 224
        slide_image = np.ones((max_y, max_x, 3), dtype=np.uint8) * 255

    plt.figure(figsize=(12, 8))
    plt.imshow(slide_image)

    # Normalize attention weights for color mapping
    norm_weights = (attention_weights - attention_weights.min()) / (attention_weights.max() - attention_weights.min())

    # Plot patches with attention-based colors
    for (x, y), weight in zip(patch_coords, norm_weights.squeeze()):
        color = plt.cm.Reds(weight)
        rect = plt.Rectangle((x, y), 224, 224, fill=True, color=color, alpha=0.6)
        plt.gca().add_patch(rect)

    plt.title('Attention-based Patch Visualization')
    plt.axis('off')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved patch attention visualization to {save_path}")

    return plt.gcf()