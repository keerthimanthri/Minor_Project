"""
Main training script for histopathology risk scoring pipeline.
Supports multiple model architectures and evaluation modes.
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import joblib
import matplotlib.pyplot as plt
from typing import List

# Import local modules
from config import *
from patient_aggregation import create_patient_dataset
from attention_mil import create_attention_mil_model, create_attention_mil_with_transformer
from metrics_utils import (
    calculate_classification_metrics,
    calculate_regression_metrics,
    save_metrics_to_csv,
    generate_classification_report,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_regression_results,
    plot_training_history
)
from visualization_utils import plot_risk_distribution

# Setup logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT,
    handlers=[
        logging.FileHandler(TRAINING_LOG),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def setup_gpu():
    """Setup GPU configuration."""
    try:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}")

            # Enable mixed precision if available
            if GPU_CONFIG['mixed_precision']:
                policy = tf.keras.mixed_precision.Policy('mixed_float16')
                tf.keras.mixed_precision.set_global_policy(policy)
                logger.info("Enabled mixed precision training")
        else:
            logger.warning("No GPU found, using CPU")
    except Exception as e:
        logger.error(f"GPU setup failed: {e}")

def create_model(model_type: str, task_mode: str, num_classes: int = 3, embedding_dim: int = None):
    """Create model based on type and task."""
    embedding_dim = embedding_dim or HYPERPARAMS['embedding_dim']

    if model_type == 'mlp':
        return create_mlp_model(embedding_dim,
                               HYPERPARAMS['hidden_dims'],
                               num_classes, task_mode)
    elif model_type in ['attention_mil', 'attention_regression']:
        return create_attention_mil_model(HYPERPARAMS['embedding_dim'],
                                        ATTENTION_CONFIG.get('hidden_dims', HYPERPARAMS['hidden_dims']),
                                        ATTENTION_CONFIG['attention_dim'],
                                        HYPERPARAMS['dropout_rate'],
                                        num_classes, task_mode)
    elif model_type == 'transformer':
        return create_attention_mil_with_transformer(HYPERPARAMS['embedding_dim'],
                                                   ATTENTION_CONFIG['attention_dim'],
                                                   TRANSFORMER_CONFIG['num_heads'],
                                                   TRANSFORMER_CONFIG['num_layers'],
                                                   TRANSFORMER_CONFIG['ff_dim'],
                                                   TRANSFORMER_CONFIG['dropout_rate'],
                                                   num_classes, task_mode)
    elif model_type == 'regression':
        return create_regression_model(embedding_dim,
                                     HYPERPARAMS['hidden_dims'],
                                     HYPERPARAMS['dropout_rate'])
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def create_mlp_model(embedding_dim: int, hidden_dims: List[int],
                    num_classes: int, task_mode: str):
    """Create MLP model for risk classification."""
    inputs = tf.keras.Input(shape=(embedding_dim,))

    x = inputs
    for dim in hidden_dims:
        x = tf.keras.layers.Dense(dim, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(HYPERPARAMS['dropout_rate'])(x)

    if task_mode == 'classification':
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
        loss = 'categorical_crossentropy'
        metrics = ['accuracy']
    else:
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        loss = 'mse'
        metrics = ['mae']

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=HYPERPARAMS['learning_rate']),
        loss=loss,
        metrics=metrics
    )

    return model

def create_regression_model(embedding_dim: int, hidden_dims: List[int], dropout_rate: float):
    """Create regression model for continuous risk scoring."""
    inputs = tf.keras.Input(shape=(embedding_dim,))

    x = inputs
    for dim in hidden_dims:
        x = tf.keras.layers.Dense(dim, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=HYPERPARAMS['learning_rate']),
        loss='mse',
        metrics=['mae']
    )

    return model


def create_sklearn_model(model_type: str, task_mode: str):
    """Create a fast sklearn baseline classifier."""
    if task_mode != 'classification':
        raise ValueError('Sklearn baseline only supports classification.')

    if model_type == 'gbdt':
        return GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_SEED
        )
    elif model_type == 'rf':
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
    else:
        raise ValueError(f'Unknown sklearn model type: {model_type}')


def create_genomic_dataset(task_mode: str):
    """Create a dataset from genomic features CSV."""
    genomic_df = pd.read_csv(GENOMIC_FEATURES)
    if genomic_df.empty:
        raise ValueError(f"Genomic dataset '{GENOMIC_FEATURES}' contains no rows. Upload genomic data rows before training.")

    labels_df = pd.read_csv(PATIENT_LABELS)
    feature_columns = [c for c in genomic_df.columns if c != 'tcga_id']
    features = []
    labels = []
    patient_ids = []
    label_map = {'low': 0, 'medium': 1, 'high': 2}

    for _, row in genomic_df.iterrows():
        tcga_id = str(row['tcga_id']).strip()
        matched = labels_df[labels_df['patient_id'].str.contains(tcga_id, na=False)]
        if matched.empty:
            continue

        label_row = matched.iloc[0]
        if task_mode == 'classification':
            labels.append(label_map[label_row['risk_label']])
        else:
            if 'risk_score' in label_row.columns:
                labels.append(float(label_row['risk_score']))
            else:
                labels.append(float(RISK_SCORE_MAP.get(label_row['risk_label'], 0.5)))

        features.append(row[feature_columns].astype(np.float32).to_numpy())
        patient_ids.append(label_row['patient_id'])

    if not features:
        raise ValueError("No genomic samples matched patient labels. Check tcga_id values in genomic_features_tcga.csv.")

    return np.vstack(features), np.array(labels, dtype=np.float32), patient_ids


def train_sklearn_model(model, train_features, train_labels):
    """Train a sklearn model."""
    model.fit(train_features, train_labels)
    return model


def evaluate_sklearn_model(model, test_features, test_labels, task_mode):
    """Evaluate a sklearn classifier and save metrics."""
    logger.info("Evaluating sklearn baseline model...")
    y_pred = model.predict(test_features)
    y_pred_proba = model.predict_proba(test_features) if task_mode == 'classification' else None

    if task_mode == 'classification':
        metrics = calculate_classification_metrics(test_labels, y_pred, y_pred_proba)
        plot_confusion_matrix(test_labels, y_pred, RISK_CLASSES, CONFUSION_MATRIX_PLOT)
        if y_pred_proba is not None:
            plot_roc_curve(test_labels, y_pred_proba, RISK_CLASSES, ROC_CURVE_PLOT)
        generate_classification_report(test_labels, y_pred, RISK_CLASSES, CLASSIFICATION_REPORT)
    else:
        metrics = calculate_regression_metrics(test_labels, y_pred)
        plot_regression_results(test_labels, y_pred, REGRESSION_PLOT)

    save_metrics_to_csv(metrics, RESULTS_DIR / "evaluation_metrics.csv")
    logger.info(f"Evaluation metrics: {metrics}")
    return metrics, y_pred


def prepare_data(task_mode: str, aggregation_method: str, model_type: str, data_source: str, top_k: int = ATTENTION_CONFIG['max_patches']):
    """Prepare patient-level dataset."""
    logger.info("Loading and preparing data...")

    if data_source == 'genomic':
        if model_type in ['attention_mil', 'attention_regression', 'transformer']:
            raise ValueError('Genomic data currently supports non-MIL models only (mlp, gbdt, rf, regression).')
        features, labels, patient_ids = create_genomic_dataset(task_mode)
    else:
        # For histology-based models
        if model_type in ['attention_mil', 'attention_regression', 'transformer']:
            features, labels, patient_ids = create_patient_dataset(
                HISTOLOGY_METADATA, PATIENT_LABELS, 'none', task_mode, top_k=top_k
            )
            # features will be list of arrays, one per patient
        else:
            # For other models, aggregate to single patient embedding
            features, labels, patient_ids = create_patient_dataset(
                HISTOLOGY_METADATA, PATIENT_LABELS, aggregation_method, task_mode, top_k=top_k
            )

    # Prepare labels
    if task_mode == 'classification':
        if model_type in ['mlp', 'attention_mil', 'attention_regression', 'transformer']:
            label_encoder = LabelEncoder()
            labels_encoded = label_encoder.fit_transform(labels)
            labels = tf.keras.utils.to_categorical(labels_encoded, num_classes=NUM_CLASSES)
        else:
            labels = np.array(labels, dtype=int)
    else:
        labels = np.array(labels, dtype=np.float32)

    # Split data
    stratify_labels = None
    if task_mode == 'classification':
        stratify_labels = labels.argmax(axis=1) if labels.ndim > 1 else labels

    train_features, test_features, train_labels, test_labels, train_ids, test_ids = train_test_split(
        features, labels, patient_ids,
        test_size=1-TRAIN_RATIO,
        random_state=RANDOM_SEED,
        stratify=stratify_labels
    )

    stratify_labels = None
    if task_mode == 'classification':
        stratify_labels = test_labels.argmax(axis=1) if test_labels.ndim > 1 else test_labels

    val_features, test_features, val_labels, test_labels, val_ids, test_ids = train_test_split(
        test_features, test_labels, test_ids,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=stratify_labels
    )

    logger.info(f"Train: {len(train_features)}, Val: {len(val_features)}, Test: {len(test_features)}")

    return (train_features, train_labels, train_ids,
            val_features, val_labels, val_ids,
            test_features, test_labels, test_ids)

def compute_class_weights(labels, task_mode):
    """Compute class weights for imbalanced data."""
    if task_mode == 'classification':
        y_classes = np.argmax(labels, axis=1)
        class_weights = compute_class_weight('balanced', classes=np.unique(y_classes), y=y_classes)
        return dict(enumerate(class_weights))
    return None

def create_data_pipeline(features, labels, batch_size, shuffle=True, model_type='mlp'):
    """Create TensorFlow data pipeline."""
    if model_type in ['attention_mil', 'attention_regression', 'transformer']:
        embedding_dim = features[0].shape[1]
        label_shape = labels.shape[1] if labels.ndim > 1 else []

        def generator():
            for feature, label in zip(features, labels):
                yield feature.astype(np.float32), label.astype(np.float32)

        output_signature = (
            tf.TensorSpec(shape=(None, embedding_dim), dtype=tf.float32),
            tf.TensorSpec(shape=(label_shape,), dtype=tf.float32) if label_shape != [] else tf.TensorSpec(shape=(), dtype=tf.float32)
        )

        dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(features))

        padded_shapes = ([None, embedding_dim], label_shape)
        dataset = dataset.padded_batch(batch_size, padded_shapes=padded_shapes, padding_values=(0.0, 0.0))
    else:
        dataset = tf.data.Dataset.from_tensor_slices((features.astype(np.float32), labels.astype(np.float32)))
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(features))
        dataset = dataset.batch(batch_size)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

def train_model(model, train_dataset, val_dataset, class_weights=None):
    """Train the model with callbacks."""
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=HYPERPARAMS['patience'],
            min_delta=HYPERPARAMS['min_delta'],
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True
        ),
        tf.keras.callbacks.TensorBoard(log_dir=TENSORBOARD_LOG_DIR),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=HYPERPARAMS['epochs'],
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return history

def evaluate_model(model, test_dataset, test_labels, test_ids, task_mode):
    """Evaluate model and generate metrics."""
    logger.info("Evaluating model...")

    # Get predictions
    y_pred = model.predict(test_dataset)
    y_true = test_labels

    if task_mode == 'classification':
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_true, axis=1)

        # Calculate metrics
        metrics = calculate_classification_metrics(y_true_classes, y_pred_classes, y_pred)

        # Save risk scores and class probabilities
        risk_scores_df = pd.DataFrame({
            'patient_id': test_ids,
            'true_label': [RISK_CLASSES[label] for label in y_true_classes],
            'predicted_label': [RISK_CLASSES[label] for label in y_pred_classes],
        })
        for idx, class_name in enumerate(RISK_CLASSES):
            risk_scores_df[f'prob_{class_name}'] = y_pred[:, idx]
        risk_scores_df['predicted_high_risk_score'] = y_pred[:, RISK_CLASSES.index('high')]
        risk_scores_df['predicted_risk_score'] = np.max(y_pred, axis=1)
        risk_scores_df.to_csv(RESULTS_DIR / 'risk_scores.csv', index=False)
    else:
        y_pred_scores = y_pred.squeeze()
        y_true_scores = y_true.squeeze()

        # Calculate metrics
        metrics = calculate_regression_metrics(y_true_scores, y_pred_scores)

        # Save risk scores for regression predictions
        risk_scores_df = pd.DataFrame({
            'patient_id': test_ids,
            'true_risk_score': y_true_scores,
            'predicted_risk_score': y_pred_scores,
        })
        risk_scores_df.to_csv(RESULTS_DIR / 'risk_scores.csv', index=False)
        logger.info(f"Saved risk scores to {RESULTS_DIR / 'risk_scores.csv'}")

        # Regression plot
        plot_regression_results(y_true_scores, y_pred_scores, REGRESSION_PLOT)
        logger.info(f"Saved regression plot to {REGRESSION_PLOT}")
        logger.info(f"Sample risk score predictions:\n{risk_scores_df.head().to_string(index=False)}")

    # Save metrics
    save_metrics_to_csv(metrics, RESULTS_DIR / "evaluation_metrics.csv")

    logger.info(f"Evaluation metrics: {metrics}")
    return metrics

def save_training_history(history, save_path):
    """Save training history to CSV."""
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(save_path, index=False)
    logger.info(f"Saved training history to {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Train histopathology risk scoring model")
    parser.add_argument('--model-type', choices=['mlp', 'attention_mil', 'attention_regression', 'transformer', 'regression', 'gbdt', 'rf'],
                       default='attention_regression', help='Model architecture')
    parser.add_argument('--data-source', choices=DATA_SOURCES,
                       default='histology', help='Data source to train on')
    parser.add_argument('--task-mode', choices=['classification', 'regression'],
                       default=TASK_MODE, help='Task mode')
    parser.add_argument('--aggregation', choices=AGGREGATION_METHODS,
                       default='attention', help='Patient aggregation method')
    parser.add_argument('--top-k', type=int, default=ATTENTION_CONFIG['max_patches'],
                       help='Top-K patches to select per patient')
    parser.add_argument('--batch-size', type=int, default=HYPERPARAMS['batch_size'],
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=HYPERPARAMS['epochs'],
                       help='Maximum epochs')

    args = parser.parse_args()

    # Update config
    import config
    config.TASK_MODE = args.task_mode
    config.HYPERPARAMS['batch_size'] = args.batch_size
    config.HYPERPARAMS['epochs'] = args.epochs

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    if args.model_type == 'transformer' and args.batch_size > 1:
        logger.warning("Reducing batch size for transformer models to 1 to conserve GPU memory.")
        args.batch_size = 1
    elif args.model_type in ['attention_mil', 'attention_regression'] and args.batch_size > 2:
        logger.warning("Reducing batch size for attention MIL models to 2 to conserve GPU memory.")
        args.batch_size = 2

    logger.info(f"Starting training with model: {args.model_type}, task: {args.task_mode}")

    # Setup GPU
    setup_gpu()

    # Prepare data
    data_splits = prepare_data(args.task_mode, args.aggregation, args.model_type, args.data_source, args.top_k)
    train_features, train_labels, train_ids, val_features, val_labels, val_ids, test_features, test_labels, test_ids = data_splits

    if args.model_type in ['gbdt', 'rf']:
        sklearn_model = create_sklearn_model(args.model_type, args.task_mode)
        logger.info("Starting sklearn baseline training...")
        sklearn_model = train_sklearn_model(sklearn_model, train_features, train_labels)

        model_save_path = MODELS_DIR / f"{args.model_type}_model.joblib"
        joblib.dump(sklearn_model, model_save_path)
        logger.info(f"Saved sklearn baseline model to {model_save_path}")

        metrics, y_pred = evaluate_sklearn_model(sklearn_model, test_features, test_labels, args.task_mode)
        plot_risk_distribution(
            test_labels,
            y_pred,
            RISK_CLASSES if args.task_mode == 'classification' else None,
            args.task_mode,
            RESULTS_DIR / "risk_distribution.png"
        )

        logger.info("Training completed successfully!")
        logger.info(f"Final metrics: {metrics}")
        return

    # Create data pipelines
    train_dataset = create_data_pipeline(train_features, train_labels, args.batch_size, model_type=args.model_type)
    val_dataset = create_data_pipeline(val_features, val_labels, args.batch_size, shuffle=False, model_type=args.model_type)
    test_dataset = create_data_pipeline(test_features, test_labels, args.batch_size, shuffle=False, model_type=args.model_type)

    # Compute class weights
    class_weights = compute_class_weights(train_labels, args.task_mode)

    # Create model
    num_classes = NUM_CLASSES if args.task_mode == 'classification' else 1
    if isinstance(train_features, list):
        feature_dim = train_features[0].shape[1]
    else:
        feature_dim = train_features.shape[1]
    model = create_model(args.model_type, args.task_mode, num_classes, embedding_dim=feature_dim)

    # Train model
    logger.info("Starting training...")
    history = train_model(model, train_dataset, val_dataset, class_weights)

    # Save model
    model.save(MODEL_SAVE_PATH)
    logger.info(f"Saved model to {MODEL_SAVE_PATH}")

    # Save training history
    save_training_history(history, TRAINING_HISTORY)

    # Evaluate model
    metrics = evaluate_model(model, test_dataset, test_labels, test_ids, args.task_mode)

    # Generate visualizations
    plot_training_history(history.history, RESULTS_DIR / "training_history.png")
    plot_risk_distribution(
        np.argmax(test_labels, axis=1) if args.task_mode == 'classification' else test_labels.squeeze(),
        np.argmax(model.predict(test_dataset), axis=1) if args.task_mode == 'classification' else model.predict(test_dataset).squeeze(),
        RISK_CLASSES if args.task_mode == 'classification' else None,
        args.task_mode,
        RESULTS_DIR / "risk_distribution.png"
    )

    logger.info("Training completed successfully!")
    logger.info(f"Final metrics: {metrics}")

if __name__ == "__main__":
    main()