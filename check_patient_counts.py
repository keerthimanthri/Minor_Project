import pandas as pd

# Load datasets
genomic = pd.read_csv('genomic_features_tcga.csv')
histology = pd.read_csv('histology_features_clean.csv')
clinical = pd.read_csv('clinical_labels.csv')

print('Original dataset sizes:')
print(f'Genomic: {len(genomic)} patients')
print(f'Histology: {len(histology)} patients')
print(f'Clinical: {len(clinical)} patients')

print('\nAfter removing missing tcga_id:')
genomic_clean = genomic.dropna(subset=['tcga_id'])
histology_clean = histology.dropna(subset=['tcga_id'])
clinical_clean = clinical.dropna(subset=['tcga_id'])

print(f'Genomic: {len(genomic_clean)} patients')
print(f'Histology: {len(histology_clean)} patients')
print(f'Clinical: {len(clinical_clean)} patients')

print('\nUnique patients in each dataset:')
print(f'Genomic unique IDs: {genomic_clean["tcga_id"].nunique()}')
print(f'Histology unique IDs: {histology_clean["tcga_id"].nunique()}')
print(f'Clinical unique IDs: {clinical_clean["tcga_id"].nunique()}')

# Check overlaps
genomic_ids = set(genomic_clean['tcga_id'])
histology_ids = set(histology_clean['tcga_id'])
clinical_ids = set(clinical_clean['tcga_id'])

print('\nPatient overlaps:')
print(f'In all three datasets: {len(genomic_ids & histology_ids & clinical_ids)}')
print(f'Genomic ∩ Histology: {len(genomic_ids & histology_ids)}')
print(f'Genomic ∩ Clinical: {len(genomic_ids & clinical_ids)}')
print(f'Histology ∩ Clinical: {len(histology_ids & clinical_ids)}')

# Check why histology has only 48
print('\nHistology dataset details:')
print(f'Columns: {len(histology.columns)}')
print(f'Unique tcga_ids: {histology_clean["tcga_id"].nunique()}')
print(f'Duplicates in histology: {len(histology_clean) - histology_clean["tcga_id"].nunique()}')