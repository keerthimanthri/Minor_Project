"""
Patient-level aggregation utilities for histopathology risk scoring.
Aggregates patch embeddings into patient representations using various methods.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
from config import ATTENTION_CONFIG, RISK_SCORE_MAP
import logging

logger = logging.getLogger(__name__)

class PatientAggregator:
    """Aggregates patch embeddings to patient-level representations."""

    def __init__(self, aggregation_method: str = 'mean', top_k: int = ATTENTION_CONFIG.get('max_patches', 32), scaler: Optional[StandardScaler] = None):
        """
        Initialize patient aggregator.

        Args:
            aggregation_method: 'mean', 'max', 'attention', or 'none'
            top_k: Number of top patches to select per patient
            scaler: Optional feature scaler
        """
        self.aggregation_method = aggregation_method
        self.top_k = top_k
        self.scaler = scaler or StandardScaler()

    def load_patient_embeddings(self, histology_metadata: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Load embeddings for all patients.

        Args:
            histology_metadata: DataFrame with patch metadata

        Returns:
            Dictionary mapping patient_id to array of patch embeddings
        """
        patient_embeddings = {}

        for patient_id in histology_metadata['patient_id'].unique():
            patient_data = histology_metadata[histology_metadata['patient_id'] == patient_id]

            embeddings = []
            for _, row in patient_data.iterrows():
                try:
                    embedding = np.load(row['feature_path'])
                    embeddings.append(embedding)
                except Exception as e:
                    logger.warning(f"Failed to load embedding for {row['patch_name']}: {e}")
                    continue

            if embeddings:
                patient_embeddings[patient_id] = np.array(embeddings)
            else:
                logger.warning(f"No valid embeddings found for patient {patient_id}")

        return patient_embeddings

    def select_top_k_patches(self, patch_embeddings: np.ndarray) -> np.ndarray:
        """
        Select top-K patches for a patient using L2 norm ranking.

        Args:
            patch_embeddings: Array of shape (num_patches, embedding_dim)

        Returns:
            Top-K patch embeddings
        """
        if patch_embeddings.shape[0] <= self.top_k:
            return patch_embeddings

        norm_scores = np.linalg.norm(patch_embeddings, axis=1)
        top_idx = np.argsort(norm_scores)[-self.top_k:]
        return patch_embeddings[top_idx]

    def aggregate_patient(self, patch_embeddings: np.ndarray) -> np.ndarray:
        """
        Aggregate patch embeddings for a single patient.

        Args:
            patch_embeddings: Array of shape (num_patches, embedding_dim)

        Returns:
            Patient-level embedding or array of embeddings if method='none'
        """
        if self.aggregation_method == 'none':
            return self.select_top_k_patches(patch_embeddings)
        elif self.aggregation_method == 'mean':
            return np.mean(self.select_top_k_patches(patch_embeddings), axis=0)
        elif self.aggregation_method == 'max':
            return np.max(self.select_top_k_patches(patch_embeddings), axis=0)
        elif self.aggregation_method == 'attention':
            # Simple attention proxy: mean of top-K patches
            return self._attention_aggregate(self.select_top_k_patches(patch_embeddings))
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")

    def _attention_aggregate(self, patch_embeddings: np.ndarray) -> np.ndarray:
        """Simple attention-based aggregation."""
        # For now, use mean. Will be replaced with learned attention in MIL model
        return np.mean(patch_embeddings, axis=0)

    def aggregate_all_patients(self, patient_embeddings: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Aggregate embeddings for all patients.

        Args:
            patient_embeddings: Dict of patient_id -> patch embeddings

        Returns:
            Dict of patient_id -> patient embedding
        """
        aggregated = {}
        for patient_id, embeddings in patient_embeddings.items():
            try:
                # Scale, select, and aggregate patches
                scaled_embeddings = self.scaler.fit_transform(embeddings)
                aggregated[patient_id] = self.aggregate_patient(scaled_embeddings)
            except Exception as e:
                logger.error(f"Failed to aggregate patient {patient_id}: {e}")
                continue

        return aggregated

    def get_patient_features_and_labels(self,
                                      aggregated_embeddings: Dict[str, np.ndarray],
                                      patient_labels: pd.DataFrame,
                                      task_mode: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and labels for training.

        Args:
            aggregated_embeddings: Patient embeddings
            patient_labels: Patient labels DataFrame
            task_mode: 'classification' or 'regression'

        Returns:
            Features array, labels array, patient IDs list
        """
        features = []
        labels = []
        patient_ids = []

        label_map = {'low': 0, 'medium': 1, 'high': 2}

        for patient_id, embedding in aggregated_embeddings.items():
            if patient_id in patient_labels['patient_id'].values:
                label_row = patient_labels[patient_labels['patient_id'] == patient_id]
                if task_mode == 'classification':
                    risk_label = label_row['risk_label'].values[0]
                    labels.append(label_map[risk_label])
                else:  # regression
                    if 'risk_score' in label_row.columns:
                        risk_score = label_row['risk_score'].values[0]
                    else:
                        risk_label = label_row['risk_label'].values[0]
                        risk_score = RISK_SCORE_MAP.get(risk_label, 0.5)
                    labels.append(float(risk_score))

                if self.aggregation_method == 'none':
                    max_patches = ATTENTION_CONFIG.get('max_patches', 128)
                    if embedding.shape[0] > max_patches:
                        embedding = embedding[:max_patches]
                features.append(embedding)
                patient_ids.append(patient_id)

        # For attention models, features is list of arrays (different shapes)
        # For other models, convert to numpy array
        if self.aggregation_method == 'none':
            # Keep as list of arrays for variable-length sequences
            pass
        else:
            features = np.array(features)

        return features, np.array(labels), patient_ids


def create_patient_dataset(histology_metadata_path: str,
                          patient_labels_path: str,
                          aggregation_method: str = 'mean',
                          task_mode: str = 'classification',
                          top_k: int = ATTENTION_CONFIG.get('max_patches', 32)) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Create patient-level dataset from histology metadata.

    Args:
        histology_metadata_path: Path to histology metadata CSV
        patient_labels_path: Path to patient labels CSV
        aggregation_method: Aggregation method
        task_mode: Task mode

    Returns:
        Features, labels, patient IDs
    """
    # Load data
    histology_metadata = pd.read_csv(histology_metadata_path)
    patient_labels = pd.read_csv(patient_labels_path)

    # Initialize aggregator
    aggregator = PatientAggregator(aggregation_method=aggregation_method, top_k=top_k)

    # Load patient embeddings
    patient_embeddings = aggregator.load_patient_embeddings(histology_metadata)

    # Aggregate to patient level
    aggregated_embeddings = aggregator.aggregate_all_patients(patient_embeddings)

    # Get features and labels
    features, labels, patient_ids = aggregator.get_patient_features_and_labels(
        aggregated_embeddings, patient_labels, task_mode
    )

    logger.info(f"Created dataset with {len(features)} patients")
    if isinstance(features, list):
        logger.info(f"Feature shapes: {[f.shape for f in features[:3]]}...")  # Show first 3
    else:
        logger.info(f"Feature shape: {features.shape}")
    logger.info(f"Label distribution: {np.bincount(labels) if task_mode == 'classification' else 'Regression'}")

    return features, labels, patient_ids