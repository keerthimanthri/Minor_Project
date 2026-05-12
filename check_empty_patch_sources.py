import os

base = 'features/cancer'
patch_base = 'patches/cancer2/cancer'
empty_dirs = []
for d in os.listdir(base):
    p = os.path.join(base, d)
    if os.path.isdir(p) and not any(f.lower().endswith('.npy') for f in os.listdir(p)):
        empty_dirs.append(d)

print('Empty folder count:', len(empty_dirs))
for d in empty_dirs[:20]:
    patch_dir = os.path.join(patch_base, d)
    if os.path.isdir(patch_dir):
        patches = [f for f in os.listdir(patch_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(d, 'patches in source:', len(patches), 'sample first:', patches[:3])
    else:
        print(d, 'no patch source dir')
