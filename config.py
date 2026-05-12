"""
Configuration file for Histopathology Risk Scoring Pipeline
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("K:/Mini_project")
FEATURES_DIR = PROJECT_ROOT / "features"
METADATA_DIR = PROJECT_ROOT / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data files
HISTOLOGY_METADATA = METADATA_DIR / "histology_metadata.csv"
PATIENT_LABELS = METADATA_DIR / "patient_labels.csv"

# Model configuration
MODEL_TYPES = {
    'mlp': 'MLP Risk Classifier',
    'attention_mil': 'Attention-based MIL',
    'attention_regression': 'Attention MIL Regression',
    'transformer': 'Transformer Risk Model',
    'regression': 'Risk Regression Model'
}

# Task mode
TASK_MODE = 'classification'  # 'classification' or 'regression'

# Classification labels
RISK_CLASSES = ['low', 'medium', 'high']
NUM_CLASSES = len(RISK_CLASSES)

# Risk score mapping for regression
RISK_SCORE_MAP = {
    'low': 0.0,
    'medium': 0.5,
    'high': 1.0
}

# Regression range
RISK_RANGE = (0.0, 1.0)

# Model hyperparameters
HYPERPARAMS = {
    'embedding_dim': 2048,  # ResNet50 output
    'hidden_dims': [1024, 512, 256],
    'dropout_rate': 0.3,
    'learning_rate': 1e-4,
    'batch_size': 16,  # Patient-level batching
    'epochs': 100,
    'patience': 10,
    'min_delta': 1e-4
}

# Attention MIL specific
ATTENTION_CONFIG = {
    'attention_dim': 64,
    'hidden_dims': [512, 256],
    'num_heads': 8,
    'num_layers': 2,
    'max_patches': 32
}

# Transformer specific
TRANSFORMER_CONFIG = {
    'num_layers': 4,
    'num_heads': 8,
    'ff_dim': 512,
    'dropout_rate': 0.1
}

# Aggregation methods
AGGREGATION_METHODS = ['mean', 'max', 'attention']

# Data sources
DATA_SOURCES = ['histology', 'genomic']
GENOMIC_FEATURES = PROJECT_ROOT / "genomic_features_tcga.csv"

# Loss functions
LOSS_FUNCTIONS = {
    'classification': 'categorical_crossentropy',
    'regression': 'mse'
}

# Metrics
CLASSIFICATION_METRICS = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
REGRESSION_METRICS = ['mae', 'mse', 'rmse', 'r2_score']

# GPU configuration
GPU_CONFIG = {
    'memory_growth': True,
    'mixed_precision': True,
    'allow_growth': True
}

# Data splitting
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed
RANDOM_SEED = 42

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Output files
MODEL_SAVE_PATH = MODELS_DIR / "best_model.h5"
CHECKPOINT_PATH = MODELS_DIR / "checkpoint-{epoch:02d}-{val_loss:.4f}.h5"
TENSORBOARD_LOG_DIR = LOGS_DIR / "tensorboard"

# Results files
TRAINING_HISTORY = RESULTS_DIR / "training_history.csv"
CONFUSION_MATRIX_PLOT = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PLOT = RESULTS_DIR / "roc_curve.png"
REGRESSION_PLOT = RESULTS_DIR / "regression_plot.png"
CLASSIFICATION_REPORT = RESULTS_DIR / "classification_report.txt"
ATTENTION_SCORES = RESULTS_DIR / "attention_scores.csv"

# Log files
TRAINING_LOG = LOGS_DIR / "risk_training.log"
FAILED_SAMPLES_LOG = LOGS_DIR / "failed_samples.log"