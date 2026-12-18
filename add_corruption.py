import os
import random
import shutil
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm


CORRUPTIONS = {
    'blur': [(6.49, 6.51), (7.49, 7.51), (8.49, 8.51)],
    'noise': [(0.059, 0.061), (0.119, 0.121), (0.239, 0.241)],
    'brightness': [(0.79, 0.81), (0.99, 1.00), (1.39, 1.41)],
}

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

GENERATED_PREFIXES = tuple(f"{c}_{l}_" for c in CORRUPTIONS
                           for l in range(1, 4))

# Fixed order of (corruption type, level).
SETTINGS = [(ct, lv) for ct in CORRUPTIONS
            for lv in range(1, len(CORRUPTIONS[ct]) + 1)]


def build_corrupt_transform(corrupt_type, level):
    strength = CORRUPTIONS[corrupt_type][level - 1]
    if corrupt_type == 'blur':
        op = A.GaussianBlur(sigma_limit=strength, p=1.0)
    elif corrupt_type == 'noise':
        op = A.ShotNoise(scale_range=strength, p=1.0)
    elif corrupt_type == 'brightness':
        op = A.RandomBrightnessContrast(
            brightness_limit=strength,
            contrast_limit=0,
            brightness_by_max=False,
            p=1.0
        )
    else:
        raise ValueError(f"Unknown corruption type: {corrupt_type}")
    return A.Compose([op])


# Worker globals.
_RESIZE = None
_TRANSFORMS = None


def _init_worker(image_size, seed_base):
    global _RESIZE, _TRANSFORMS
    cv2.setNumThreads(1)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    seed = (seed_base + os.getpid() * 7919) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)

    if image_size is not None:
        _RESIZE = A.Compose([A.Resize(image_size[0], image_size[1],
                                      interpolation=cv2.INTER_LINEAR_EXACT, p=1.0)])
        if hasattr(_RESIZE, 'set_random_seed'):
            _RESIZE.set_random_seed(seed)
    else:
        _RESIZE = None

    _TRANSFORMS = {}
    for k, (ct, lv) in enumerate(SETTINGS):
        t = build_corrupt_transform(ct, lv)
        if hasattr(t, 'set_random_seed'):
            t.set_random_seed((seed + 1000003 * (k + 1)) % (2 ** 32))
        _TRANSFORMS[(ct, lv)] = t


# Read and resize each source once, then write all corrupted outputs.
def process_source_file(task):
    """task = (src_file, [(dst_file, ct, lv), ...]) -> (completed outputs, errors)."""
    src_file, outputs = task
    src_file = Path(src_file)
    errors = []

    ext = src_file.suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        for dst, _, _ in outputs:
            try:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst)
            except Exception as e:
                errors.append(f"[Error] {dst}: {e}")
        return len(outputs), errors

    img = cv2.imread(str(src_file), cv2.IMREAD_UNCHANGED)
    if img is None:
        for dst, _, _ in outputs:
            try:
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst)
            except Exception as e:
                errors.append(f"[Error] {dst}: {e}")
        errors.append(f"[Skip] Cannot read: {src_file}")
        return len(outputs), errors

    is_gray = (img.ndim == 2)
    has_alpha = (img.ndim == 3 and img.shape[2] == 4)

    alpha = None
    if has_alpha:
        alpha = img[:, :, 3]
        rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
    elif is_gray:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize once and share across all corruptions.
    if _RESIZE is not None:
        rgb = _RESIZE(image=rgb)['image']

    if has_alpha:
        h, w = rgb.shape[:2]
        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    for dst, ct, lv in outputs:
        try:
            result = _TRANSFORMS[(ct, lv)](image=rgb)['image']

            if is_gray:
                out = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
            elif has_alpha:
                bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
                out = cv2.merge([bgr[:, :, 0], bgr[:, :, 1],
                                 bgr[:, :, 2], alpha])
            else:
                out = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

            if not cv2.imwrite(str(dst), out):
                errors.append(f"[Error] Write failed: {dst}")
        except Exception as e:
            errors.append(f"[Error] {dst}: {e}")

    return len(outputs), errors


# Find directories named panorama.
def find_panorama_folders(dataset_root):
    dataset_root = Path(dataset_root)
    folders = []
    for root, dirs, files in os.walk(dataset_root):
        dirs[:] = [d for d in dirs
                   if d != '.ipynb_checkpoints'
                   and not d.startswith(GENERATED_PREFIXES)]
        if Path(root).name == 'panorama':
            folders.append(Path(root))
    return folders


# Create nine corrupted directories next to each source panorama directory.
def collect_tasks(panorama_folders, skip_existing=False):
    tasks = []
    out_dirs = set()
    skipped = 0

    for folder in panorama_folders:
        out_folders = {(ct, lv): folder.parent / f"{ct}_{lv}_{folder.name}"
                       for ct, lv in SETTINGS}

        for root, dirs, filenames in os.walk(folder):
            dirs[:] = [x for x in dirs if x != '.ipynb_checkpoints']
            rel_dir = Path(root).relative_to(folder)

            for of in out_folders.values():
                out_dirs.add(of / rel_dir)

            for fn in filenames:
                src = Path(root) / fn
                outputs = []
                for ct, lv in SETTINGS:
                    dst = out_folders[(ct, lv)] / rel_dir / fn
                    if skip_existing and dst.exists():
                        skipped += 1
                        continue
                    outputs.append((str(dst), ct, lv))
                if outputs:
                    tasks.append((str(src), outputs))

    return tasks, out_dirs, skipped


def process_dataset(dataset_root, image_size=(448, 448), num_workers=None,
                    chunksize=16, skip_existing=False, seed_base=None):
    if num_workers is None:
        num_workers = os.cpu_count() or 8
    if seed_base is None:
        seed_base = random.SystemRandom().randrange(2 ** 31)

    print("Scanning panorama folders...")
    panorama_folders = find_panorama_folders(dataset_root)
    for f in panorama_folders:
        print(f"  - {f}")

    tasks, out_dirs, skipped = collect_tasks(panorama_folders, skip_existing)
    total_outputs = sum(len(o) for _, o in tasks)

    print(f"\nFound {len(panorama_folders)} panorama folders × {len(SETTINGS)} settings, "
          f"{len(tasks)} source files, {total_outputs} outputs to generate"
          + (f" ({skipped} existing files skipped)" if skip_existing else "")
          + f", using {num_workers} workers\n")

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    with Pool(processes=num_workers,
              initializer=_init_worker,
              initargs=(image_size, seed_base)) as pool, \
            tqdm(total=total_outputs, desc="Processing", unit="file") as pbar:
        for n_done, errors in pool.imap_unordered(process_source_file,
                                                  tasks, chunksize=chunksize):
            for msg in errors:
                tqdm.write(msg)
            pbar.update(n_done)

    print("\nDone!")


if __name__ == '__main__':
    dataset_root = '/root/autodl-tmp/cross_view/VIGOR'

    process_dataset(dataset_root,
                    image_size=(448, 448),
                    num_workers=14,
                    chunksize=16,
                    skip_existing=True)
