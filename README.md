# Thyroid Histopathology Risk Scoring Pipeline

This repository contains a complete GPU-accelerated histopathology risk scoring pipeline for thyroid cancer. The system predicts histology-based risk scores using deep learning on whole-slide image patches, supporting both classification (low/medium/high aggressiveness) and regression (continuous risk scores).

## Features

- **Multi-Model Architectures**: MLP, Attention-based MIL, Transformer MIL, Regression models
- **Patient-Level Learning**: Aggregates patch embeddings to patient representations
- **GPU Acceleration**: RTX 3050 support with memory growth and mixed precision
- **Comprehensive Evaluation**: Accuracy, F1, AUC, MAE, RMSE, R² metrics
- **Visualization**: Confusion matrices, ROC curves, attention heatmaps, embedding t-SNE/UMAP
- **Production-Ready**: Error handling, logging, resume training, early stopping

## Project Layout

```
K:\Mini_project
├── train_risk_model.py          # Main training script
├── attention_mil.py             # Attention MIL models
├── patient_aggregation.py       # Patient-level aggregation
├── metrics_utils.py             # Evaluation metrics
├── visualization_utils.py       # Plotting utilities
├── config.py                    # Configuration settings
├── requirements.txt
├── README.md
├── patches/                     # Extracted patches
├── features/                    # Patch embeddings (.npy)
├── metadata/
│   ├── histology_metadata.csv   # Patch metadata
│   ├── patient_labels.csv       # Risk labels
│   ├── feature_metadata.csv     # Feature metadata
│   └── processed_features.csv
├── models/                      # Saved models
├── logs/                        # Training logs
│   ├── risk_training.log
│   └── failed_samples.log
└── results/                     # Evaluation results
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── training_history.png
    └── evaluation_metrics.csv
```

## Installation

1. Create and activate virtual environment:
```powershell
cd K:\Mini_project
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:
```powershell
pip install -r requirements.txt
```

3. Ensure GPU drivers are installed for TensorFlow 2.10.0

## Data Preparation

### 1. Patch Extraction
Run patch extraction from whole-slide images:
```powershell
python extract_patches.py --cancer-source "G:\My Drive\thyroid_project\raw_svs" --normal-source "G:\normal_svs" --patch-root patches --metadata-root metadata --logs-root logs
```

### 2. Feature Extraction
Extract ResNet50 features from patches:
```powershell
python feature_extraction.py --patch-root patches --features-root features --metadata-root metadata --logs-root logs --batch-size 32 --resume
```

### 3. Prepare Labels
Create `metadata/patient_labels.csv` with columns:
- `patient_id`: Patient identifier
- `risk_label`: For classification ('low', 'medium', 'high') OR
- `risk_score`: For regression (0.0-1.0)

## Training

### Classification Mode (Default)
Train Attention MIL model for risk classification:
```powershell
python train_risk_model.py --model-type attention_mil --task-mode classification --aggregation attention
```

### Regression Mode
Train regression model for continuous risk scoring:
```powershell
python train_risk_model.py --model-type regression --task-mode regression --aggregation mean
```

### Other Models
```powershell
# MLP Classifier
python train_risk_model.py --model-type mlp --task-mode classification

# Transformer MIL
python train_risk_model.py --model-type transformer --task-mode classification
```

## Configuration

Modify `config.py` to adjust:
- Model hyperparameters
- GPU settings
- Data splits
- Output paths
- Evaluation metrics

## Output Files

Training generates:
- `models/best_model.h5`: Best model weights
- `results/training_history.csv`: Training metrics per epoch
- `results/evaluation_metrics.csv`: Test set metrics
- `results/confusion_matrix.png`: Classification confusion matrix
- `results/roc_curve.png`: ROC curves
- `results/training_history.png`: Loss/accuracy curves
- `logs/risk_training.log`: Detailed training logs

## Model Architectures

### 1. MLP Risk Classifier
- Dense layers with BatchNorm and Dropout
- Categorical crossentropy loss
- Adam optimizer

### 2. Attention MIL
- Patient-level patch aggregation
- Learnable attention weights
- Important region identification
- Pathology attention visualization

### 3. Transformer MIL
- Multi-head self-attention
- Positional encoding
- Feed-forward networks
- Advanced feature learning

### 4. Risk Regression
- Continuous score prediction
- MSE/MAE loss
- Sigmoid output (0-1 range)

## Evaluation Metrics

### Classification
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC (multi-class)
- Confusion Matrix

### Regression
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Visualization

- **Training Curves**: Loss and accuracy over epochs
- **Confusion Matrix**: Classification performance
- **ROC Curves**: Multi-class ROC analysis
- **Attention Heatmaps**: Important patch regions
- **Embedding Visualization**: t-SNE/UMAP of patient embeddings
- **Risk Distribution**: True vs predicted distributions

## GPU Optimization

- Automatic RTX 3050 detection
- Memory growth configuration
- Mixed precision training (FP16)
- Batch prefetching
- AUTOTUNE optimization

## Usage Examples

### Quick Start
```bash
# Extract patches
python extract_patches.py --cancer-source /path/to/cancer/slides --normal-source /path/to/normal/slides

# Extract features
python feature_extraction.py --patch-root patches --features-root features

# Train model
python train_risk_model.py --model-type attention_mil --task-mode classification
```

### Advanced Usage
```bash
# Custom hyperparameters
python train_risk_model.py --model-type transformer --batch-size 8 --epochs 200

# Regression task
python train_risk_model.py --task-mode regression --aggregation max

# Resume training
# (Checkpoints automatically saved and loaded)
```

## Future Extensions

The architecture supports multimodal fusion:
- **Histopathology Risk Embeddings** (current)
- **Genomic Embeddings** (future)
- **Clinical Features** (future)

Fusion methods ready to implement:
- Late fusion
- Concatenation
- Cross-modal attention
- Multimodal transformers

## Troubleshooting

### Common Issues
1. **GPU Memory**: Reduce batch size or enable memory growth
2. **Missing Embeddings**: Check `logs/failed_samples.log`
3. **Convergence Issues**: Adjust learning rate or add regularization
4. **Class Imbalance**: Enable class weights in config

### Logs
- `logs/risk_training.log`: Training progress and errors
- `logs/failed_samples.log`: Failed sample processing

## Citation

If using this pipeline, please cite the thyroid histopathology risk scoring methodology.

## Usage

Run the patch extractor with source directories for cancer and normal slides:

```powershell
python extract_patches.py \
  --cancer-source "G:\My Drive\thyroid_project\raw_svs" \
  --normal-source "G:\My Drive\thyroid_project\normal_svs" \
  --patch-root "K:\Mini_project\patches" \
  --metadata-root "K:\Mini_project\metadata" \
  --logs-root "K:\Mini_project\logs" \
  --patch-size 224 \
  --stride 224 \
  --tissue-threshold 0.35 \
  --max-patches-per-slide 0 \
  --mask-level 6 \
  --save-mask-preview
```

### Command-line Options

- `--cancer-source`: Directory containing `raw_svs` cancer `.svs` files.
- `--normal-source`: Directory containing `normal_svs` normal `.svs` files.
- `--patch-root`: Output root for patch PNG files.
- `--metadata-root`: Output root for metadata CSV files.
- `--logs-root`: Output directory for logs and visualizations.
- `--patch-size`: Patch width and height in pixels (default `224`).
- `--stride`: Sliding window stride in pixels (default `224`).
- `--tissue-threshold`: Minimum tissue ratio required to save a patch (default `0.35`).
- `--max-patches-per-slide`: Maximum patches to extract per slide. Use `0` for no limit.
- `--mask-level`: OpenSlide level used for tissue mask generation (default `6`).
- `--save-mask-preview`: Save a low-resolution mask preview image for each slide.
- `--resume`: Skip slides already marked as completed in `processed_slides.csv`.

## Metadata Output

### `metadata/patch_metadata.csv`

Columns:

- `patch_filename`
- `slide_name`
- `x_coordinate`
- `y_coordinate`
- `tissue_percentage`
- `patch_hash`
- `class_label`
- `extraction_timestamp`

Example row:

```
patch_filename,slide_name,x_coordinate,y_coordinate,tissue_percentage,patch_hash,class_label,extraction_timestamp
TCGA_001_x1024_y2048.png,TCGA_001,1024,2048,0.76,65f9de1030d4e1594c58f5645218b28a,cancer,2026-05-09T14:32:10Z
```

### `metadata/processed_slides.csv`

Columns:

- `slide_name`
- `source_path`
- `label`
- `extraction_timestamp`
- `total_patches`
- `status`
- `notes`

Example row:

```
slide_name,source_path,label,extraction_timestamp,total_patches,status,notes
TCGA_001,G:\My Drive\thyroid_project\raw_svs\TCGA_001.svs,cancer,2026-05-09T14:32:10Z,173,completed,Extraction successful
```

## Visualizations

When `--save-mask-preview` is enabled, the script saves low-resolution tissue mask previews in `logs/visualizations`. These images help verify that tissue-rich areas are being selected correctly and show the patch coordinate distribution.

## Resume Behavior

- Existing slide processing state is stored in `metadata/processed_slides.csv`.
- Completed slides are skipped when `--resume` is used.
- Patch hashes are tracked in `metadata/patch_metadata.csv` to prevent duplicate extraction across reruns.

## ResNet50 Feature Extraction Pipeline

This repository now includes `feature_extraction.py`, which loads histopathology patch images from `K:\Mini_project\patches` and generates 2048-dimensional ResNet50 embeddings on GPU.

### Example usage

```powershell
python feature_extraction.py \
  --patch-root "K:\Mini_project\patches" \
  --features-root "K:\Mini_project\features" \
  --metadata-root "K:\Mini_project\metadata" \
  --logs-root "K:\Mini_project\logs" \
  --batch-size 32 \
  --resume
```

### Command-line options

- `--patch-root`: Root folder containing `cancer/` and `normal/` patch folders.
- `--features-root`: Output root for `.npy` feature files.
- `--metadata-root`: Root for `feature_metadata.csv` and `processed_features.csv`.
- `--logs-root`: Output folder for logs and optional visualizations.
- `--batch-size`: Batch size for ResNet50 inference (default `32`).
- `--resume`: Skip already processed patches using `processed_features.csv`.
- `--visualize-random`: Save a random patch montage to `logs/feature_preview.png`.

### Metadata output for features

#### `metadata/feature_metadata.csv`

Columns:

- `patch_name`
- `patient_id`
- `label`
- `feature_path`
- `extraction_timestamp`

Example row:

```
patch_name,patient_id,label,feature_path,extraction_timestamp
TCGA_001_x1024_y2048.png,TCGA_001,cancer,K:\Mini_project\features\cancer\TCGA_001\TCGA_001_x1024_y2048.npy,2026-05-09T18:22:10Z
```

#### `metadata/processed_features.csv`

Columns:

- `patch_name`
- `feature_path`
- `status`
- `extraction_timestamp`

Example row:

```
patch_name,feature_path,status,extraction_timestamp
TCGA_001_x1024_y2048.png,K:\Mini_project\features\cancer\TCGA_001\TCGA_001_x1024_y2048.npy,completed,2026-05-09T18:22:10Z
```

## Notes for Future ResNet50 Integration

The patch extraction pipeline is now directly linked to a GPU-ready ResNet50 feature extraction pipeline. The output `.npy` feature files and `feature_metadata.csv` make it easy to build patient-level aggregation, multimodal fusion, and aggressiveness prediction models.

## Troubleshooting

- If a slide fails to open, the script logs the failure to `logs/failed_slides.log`.
- Confirm that the Windows path to Google Drive is accessible and that `.svs` files exist in the source directories.
- For large slides, choose a coarser `--mask-level` or smaller `--stride` to reduce runtime.
