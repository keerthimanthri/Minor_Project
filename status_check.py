import pandas as pd
from pathlib import Path
root = Path(r'k:\Mini_project')
features_root = root / 'features' / 'cancer'
meta_path = root / 'metadata' / 'processed_features.csv'
print('meta_exists', meta_path.exists())
if meta_path.exists():
    df = pd.read_csv(meta_path)
    print('total_rows', len(df))
    print('unique_patients', df['patient_id'].nunique() if 'patient_id' in df.columns else 'no_patient_id')
else:
    df = None
    print('meta missing')
if features_root.exists():
    dirs = [p for p in features_root.iterdir() if p.is_dir()]
    empty_dirs = [p for p in dirs if not any(p.glob('*.npy'))]
    print('patient_dirs', len(dirs))
    print('empty_patient_dirs', len(empty_dirs))
    print('sample_empty_dirs', [p.name for p in empty_dirs[:10]])
    patch_root = root / 'patches' / 'cancer2' / 'cancer'
    if patch_root.exists():
        empty_with_source = [p.name for p in empty_dirs if (patch_root / p.name).exists() and any((patch_root / p.name).glob('*.png'))]
        print('empty_dirs_with_source', len(empty_with_source), '/', len(empty_dirs))
        print('sample_empty_dirs_with_source', empty_with_source[:10])
else:
    print('features_root_missing')
