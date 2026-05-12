import os
import pandas as pd

base_dir = 'features/cancer'
feature_meta = 'metadata/feature_metadata.csv'
processed_meta = 'metadata/processed_features.csv'

print(f'Total patient folders: {len(os.listdir(base_dir))}')

empty_dirs = []
for d in os.listdir(base_dir):
    p = os.path.join(base_dir, d)
    if os.path.isdir(p):
        npys = [f for f in os.listdir(p) if f.lower().endswith('.npy')]
        if not npys:
            empty_dirs.append(d)

print(f'Empty patient folders: {len(empty_dirs)}')
print('Sample empty dirs:')
for d in empty_dirs[:10]:
    print('  -', d)

if os.path.exists(feature_meta):
    df = pd.read_csv(feature_meta, dtype=str)
    print('\nfeature_metadata rows:', len(df))
    print('Unique patient_ids in feature_metadata:', df['patient_id'].nunique())
    print('Empty dirs present in feature_metadata:', sum(1 for d in empty_dirs if d in set(df['patient_id'])))
    print('Sample empty dirs in feature_metadata:')
    print([d for d in empty_dirs if d in set(df['patient_id'])][:10])

if os.path.exists(processed_meta):
    df2 = pd.read_csv(processed_meta, dtype=str)
    print('\nprocessed_features rows:', len(df2))
    print('Unique patient_ids in processed_features:', df2['patient_id'].nunique())
    print('Empty dirs present in processed_features:', sum(1 for d in empty_dirs if d in set(df2['patient_id'])))
    print('Sample empty dirs in processed_features:')
    print([d for d in empty_dirs if d in set(df2['patient_id'])][:10])
