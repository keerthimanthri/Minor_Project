import pandas as pd

# Check both histology files
tcga = pd.read_csv('histology_features_tcga.csv')
clean = pd.read_csv('histology_features_clean.csv')

print('histology_features_tcga.csv:')
print(f'  Rows: {len(tcga)}, Unique IDs: {tcga["tcga_id"].nunique()}')

print('histology_features_clean.csv:')
print(f'  Rows: {len(clean)}, Unique IDs: {clean["tcga_id"].nunique()}')

# Check overlap
tcga_ids = set(tcga['tcga_id'])
clean_ids = set(clean['tcga_id'])

print(f'IDs in tcga but not in clean: {len(tcga_ids - clean_ids)}')
print(f'IDs in clean but not in tcga: {len(clean_ids - tcga_ids)}')
print(f'Common IDs: {len(tcga_ids & clean_ids)}')

# Check what the difference is
only_in_tcga = tcga_ids - clean_ids
only_in_clean = clean_ids - tcga_ids

print('\nSample IDs only in tcga:', list(only_in_tcga)[:3] if only_in_tcga else 'None')
print('Sample IDs only in clean:', list(only_in_clean)[:3] if only_in_clean else 'None')