import os

dirs = os.listdir('features/cancer')
print(f'Total patient folders: {len(dirs)}')

with_files = []
empty_dirs = []

for d in dirs:
    path = f'features/cancer/{d}'
    files = [f for f in os.listdir(path) if f.endswith('.npy')]
    if files:
        with_files.append(d)
    else:
        empty_dirs.append(d)

print(f'Folders with .npy files: {len(with_files)}')
print(f'Empty folders: {len(empty_dirs)}')

if empty_dirs:
    print(f'\nSample empty folders:')
    for d in empty_dirs[:5]:
        print(f'  - {d}')
