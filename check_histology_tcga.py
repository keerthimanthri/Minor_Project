import pandas as pd

df = pd.read_csv('histology_features_tcga.csv')
print(f'Total rows: {len(df)}')
print(f'Unique tcga_ids: {df["tcga_id"].nunique()}')
print(f'Columns: {len(df.columns)}')
print('Sample tcga_ids:', df['tcga_id'].head().tolist())

# Check if there are duplicates
duplicates = len(df) - df['tcga_id'].nunique()
print(f'Duplicate entries: {duplicates}')

# Check the structure
print('\nColumn names (first 10):', df.columns[:10].tolist())
print('Column names (last 10):', df.columns[-10:].tolist())