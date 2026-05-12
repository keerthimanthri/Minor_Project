import pandas as pd
import numpy as np

g = pd.read_csv('genomic_features_histology_fusion.csv')
patient_ids = g['tcga_id'].values
print('First 5 IDs:', patient_ids[:5])
print('Logic test:')
for p in patient_ids[:5]:
    normal_in_p = 'normal' in p.lower()
    label = 0 if normal_in_p else 1
    print(f'{p}: normal={normal_in_p}, label={label}')
