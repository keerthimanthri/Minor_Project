import pandas as pd

genomic_df = pd.read_csv('genomic_features_histology_fusion.csv')
histology_df = pd.read_csv('histology_features_clean.csv')

print("Genomic shape:", genomic_df.shape)
print("Histology shape:", histology_df.shape)

merged_df = pd.merge(
    genomic_df,
    histology_df,
    on='tcga_id',
    how='inner',
    suffixes=('_genomic', '_histology')
)

print("\nMerged shape:", merged_df.shape)
print("\nMerged columns (first 20):", merged_df.columns.tolist()[:20])
print("\nMerged columns (last 20):", merged_df.columns.tolist()[-20:])

# Check feature extraction logic
genomic_cols = [col for col in merged_df.columns if col.endswith('_genomic') and col != 'tcga_id_genomic']
histology_cols = [col for col in merged_df.columns if col.endswith('_histology') and col != 'tcga_id_histology']

print(f"\nGenomic cols found: {len(genomic_cols)}")
print(f"Histology cols found: {len(histology_cols)}")
print(f"Total merged columns: {len(merged_df.columns)}")
