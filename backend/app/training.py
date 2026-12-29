"""Fine-tune a YOLO detector on QC-approved images.

The dataset is the inspections' approved images and the YOLO label files written beside them on approval
(app/yolo_labels.py). A run copies them into <TRAIN_DIR>/runs/<name>/dataset/{images,labels}/{train,val}, writes
data.yaml and trains from the chosen source model with Ultralytics. The weights (weights/best.pt, last.pt), results.csv
and the plots stay in the run folder (and the bucket, when one is configured). "Use for detection" copies best.pt to
<YOLO_MODELS_DIR>/<tower type>.pt (the existing model is kept as a backup first).

Runs on the GPU side (this process, or the GPU worker): no database access here.
"""
from __future__ import annotations

import csv, json, math, os, random, re, shutil, sys, threading, time
from datetime import datetime
from pathlib import Path

from . import detector, storage

TRAIN_DIR = detector.backend_path(os.getenv('YOLO_TRAIN_DIR')) if os.getenv('YOLO_TRAIN_DIR') else detector.MODELS_DIR.parent / 'training'
storage.register('training', TRAIN_DIR)
PRETRAINED = ('yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt', 'yolo26n.pt', 'yolo26s.pt', 'yolo26m.pt')  # downloaded by Ultralytics on first use
_lock = threading.Lock()  # one training at a time: it takes the whole GPU

# Every Ultralytics training setting the page shows: key, label, group, type, default, limits, help.
# Keys are passed to YOLO.train() as they are, except val_fraction and seed of the split (dataset building).
PARAMS = [
    # dataset
    {'key': 'val_fraction', 'label': 'Validation split', 'group': 'Dataset', 'type': 'float', 'default': 0.2, 'min': 0.05, 'max': 0.5, 'step': 0.05, 'help': 'Share of the approved images held out for validation (mAP is measured on these).'},
    {'key': 'include_negatives', 'label': 'Include images with no boxes', 'group': 'Dataset', 'type': 'bool', 'default': True, 'help': 'Images approved as having no objects train as background (reduces false positives).'},
    {'key': 'split_method', 'label': 'Split method', 'group': 'Dataset', 'type': 'select', 'default': 'stratified', 'options': ['stratified', 'random'], 'help': 'stratified: every class gets its share of validation images (rare classes are never left out of validation). random: plain shuffle.'},
    {'key': 'balance', 'label': 'Balance rare classes', 'group': 'Dataset', 'type': 'select', 'default': 'repeat_factor', 'options': ['repeat_factor', 'none'], 'help': 'repeat_factor: training images with rare classes are repeated each epoch (LVIS repeat-factor sampling), so common classes like bolts do not drown them out. Validation is never balanced.'},
    {'key': 'balance_threshold', 'label': 'Balance threshold', 'group': 'Dataset', 'type': 'float', 'default': 0.3, 'min': 0.01, 'max': 1, 'step': 0.01, 'help': 'A class in fewer than this share of the training images is repeated, by sqrt(threshold / share). Higher = more balancing.'},
    {'key': 'max_repeat', 'label': 'Max repeats per image', 'group': 'Dataset', 'type': 'int', 'default': 5, 'min': 1, 'max': 20, 'help': 'Cap on how often one image is repeated (limits overfitting to a few rare images).'},
    {'key': 'split_seed', 'label': 'Split seed', 'group': 'Dataset', 'type': 'int', 'default': 0, 'min': 0, 'max': 999999, 'help': 'Same seed and images give the same train / validation split.'},
    # core
    {'key': 'epochs', 'label': 'Epochs', 'group': 'Training', 'type': 'int', 'default': 50, 'min': 1, 'max': 1000, 'help': 'Passes over the training images.'},
    {'key': 'imgsz', 'label': 'Image size (px)', 'group': 'Training', 'type': 'int', 'default': detector.IMGSZ, 'min': 320, 'max': 4096, 'step': 32, 'help': 'Images are resized to this (longest side). Use the size the source model was trained at.'},
    {'key': 'batch', 'label': 'Batch size', 'group': 'Training', 'type': 'float', 'default': 4, 'min': -1, 'max': 256, 'help': 'Images per step. -1 = automatic (60% of GPU memory); 0.7 = use 70% of GPU memory. Lower it if the GPU runs out of memory.'},
    {'key': 'patience', 'label': 'Early-stop patience', 'group': 'Training', 'type': 'int', 'default': 20, 'min': 0, 'max': 1000, 'help': 'Stop when validation fitness has not improved for this many epochs (0 = never).'},
    {'key': 'device', 'label': 'Device', 'group': 'Training', 'type': 'text', 'default': '', 'help': "Empty = first GPU if there is one; '0' = GPU 0; '0,1' = two GPUs; 'cpu'."},
    {'key': 'workers', 'label': 'Data loader workers', 'group': 'Training', 'type': 'int', 'default': 2, 'min': 0, 'max': 32, 'help': 'Processes loading images. Use 0 if training fails to start on Windows.'},
    {'key': 'cache', 'label': 'Cache images', 'group': 'Training', 'type': 'select', 'default': 'false', 'options': ['false', 'ram', 'disk'], 'help': 'Keep decoded images in RAM or on disk for faster epochs (needs the memory / space).'},
    {'key': 'amp', 'label': 'Mixed precision (AMP)', 'group': 'Training', 'type': 'bool', 'default': True, 'help': 'Faster, less GPU memory. Turn off only if losses become NaN.'},
    {'key': 'rect', 'label': 'Rectangular batches', 'group': 'Training', 'type': 'bool', 'default': False, 'help': 'Less padding for non-square photos; turns mosaic off.'},
    {'key': 'single_cls', 'label': 'Single class', 'group': 'Training', 'type': 'bool', 'default': False, 'help': 'Train every box as one class (object / no object).'},
    {'key': 'freeze', 'label': 'Freeze first layers', 'group': 'Training', 'type': 'int', 'default': 0, 'min': 0, 'max': 30, 'help': 'Keep the first N layers of the source model fixed (e.g. 10 = backbone). Helps with few images.'},
    {'key': 'save_period', 'label': 'Checkpoint every N epochs', 'group': 'Training', 'type': 'int', 'default': -1, 'min': -1, 'max': 1000, 'help': '-1 = only best.pt and last.pt.'},
    {'key': 'seed', 'label': 'Training seed', 'group': 'Training', 'type': 'int', 'default': 0, 'min': 0, 'max': 999999, 'help': 'Random seed for reproducible training.'},
    {'key': 'deterministic', 'label': 'Deterministic', 'group': 'Training', 'type': 'bool', 'default': True, 'help': 'Reproducible results; can be slightly slower.'},
    # optimiser
    {'key': 'optimizer', 'label': 'Optimizer', 'group': 'Optimizer', 'type': 'select', 'default': 'auto', 'options': ['auto', 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'], 'help': 'auto picks AdamW for short runs and SGD for long ones, and sets its own learning rate.'},
    {'key': 'lr0', 'label': 'Initial learning rate', 'group': 'Optimizer', 'type': 'float', 'default': 0.01, 'min': 0.00001, 'max': 1, 'step': 0.0001, 'help': 'Starting learning rate (ignored when Optimizer is auto). For fine-tuning, 0.001-0.005 is common.'},
    {'key': 'lrf', 'label': 'Final learning rate factor', 'group': 'Optimizer', 'type': 'float', 'default': 0.01, 'min': 0.0001, 'max': 1, 'step': 0.001, 'help': 'Final learning rate = lr0 x lrf.'},
    {'key': 'momentum', 'label': 'Momentum', 'group': 'Optimizer', 'type': 'float', 'default': 0.937, 'min': 0, 'max': 0.999, 'step': 0.001, 'help': 'SGD momentum / Adam beta1.'},
    {'key': 'weight_decay', 'label': 'Weight decay', 'group': 'Optimizer', 'type': 'float', 'default': 0.0005, 'min': 0, 'max': 0.1, 'step': 0.0001, 'help': 'L2 regularisation.'},
    {'key': 'warmup_epochs', 'label': 'Warm-up epochs', 'group': 'Optimizer', 'type': 'float', 'default': 3.0, 'min': 0, 'max': 50, 'step': 0.5, 'help': 'Epochs of gradually rising learning rate at the start.'},
    {'key': 'cos_lr', 'label': 'Cosine LR schedule', 'group': 'Optimizer', 'type': 'bool', 'default': False, 'help': 'Cosine instead of linear learning-rate decay.'},
    {'key': 'dropout', 'label': 'Dropout', 'group': 'Optimizer', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 0.9, 'step': 0.05, 'help': 'Classification-head dropout (regularisation).'},
    # loss weights
    {'key': 'box', 'label': 'Box loss gain', 'group': 'Loss', 'type': 'float', 'default': 7.5, 'min': 0, 'max': 50, 'step': 0.1, 'help': 'Weight of box position accuracy in the loss.'},
    {'key': 'cls', 'label': 'Class loss gain', 'group': 'Loss', 'type': 'float', 'default': 0.5, 'min': 0, 'max': 10, 'step': 0.1, 'help': 'Weight of classification in the loss.'},
    {'key': 'dfl', 'label': 'DFL loss gain', 'group': 'Loss', 'type': 'float', 'default': 1.5, 'min': 0, 'max': 10, 'step': 0.1, 'help': 'Weight of the distribution focal loss (box edges).'},
    # augmentation
    {'key': 'hsv_h', 'label': 'Hue', 'group': 'Augmentation', 'type': 'float', 'default': 0.015, 'min': 0, 'max': 1, 'step': 0.005, 'help': 'Random hue shift (fraction).'},
    {'key': 'hsv_s', 'label': 'Saturation', 'group': 'Augmentation', 'type': 'float', 'default': 0.7, 'min': 0, 'max': 1, 'step': 0.05, 'help': 'Random saturation change (fraction).'},
    {'key': 'hsv_v', 'label': 'Brightness', 'group': 'Augmentation', 'type': 'float', 'default': 0.4, 'min': 0, 'max': 1, 'step': 0.05, 'help': 'Random brightness change (fraction).'},
    {'key': 'degrees', 'label': 'Rotation (deg)', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 180, 'step': 1, 'help': 'Random rotation range.'},
    {'key': 'translate', 'label': 'Translate', 'group': 'Augmentation', 'type': 'float', 'default': 0.1, 'min': 0, 'max': 0.9, 'step': 0.05, 'help': 'Random shift (fraction of image size).'},
    {'key': 'scale', 'label': 'Scale', 'group': 'Augmentation', 'type': 'float', 'default': 0.5, 'min': 0, 'max': 0.95, 'step': 0.05, 'help': 'Random zoom in / out (gain).'},
    {'key': 'shear', 'label': 'Shear (deg)', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 45, 'step': 1, 'help': 'Random shear range.'},
    {'key': 'perspective', 'label': 'Perspective', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 0.001, 'step': 0.0001, 'help': 'Random perspective distortion.'},
    {'key': 'flipud', 'label': 'Flip up-down', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 1, 'step': 0.1, 'help': 'Probability of a vertical flip (towers are upright: usually 0).'},
    {'key': 'fliplr', 'label': 'Flip left-right', 'group': 'Augmentation', 'type': 'float', 'default': 0.5, 'min': 0, 'max': 1, 'step': 0.1, 'help': 'Probability of a horizontal flip.'},
    {'key': 'mosaic', 'label': 'Mosaic', 'group': 'Augmentation', 'type': 'float', 'default': 1.0, 'min': 0, 'max': 1, 'step': 0.1, 'help': 'Probability of combining 4 images into one.'},
    {'key': 'close_mosaic', 'label': 'Mosaic off for last N epochs', 'group': 'Augmentation', 'type': 'int', 'default': 10, 'min': 0, 'max': 1000, 'help': 'Train the final epochs on plain images.'},
    {'key': 'mixup', 'label': 'MixUp', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 1, 'step': 0.05, 'help': 'Probability of blending two images.'},
    {'key': 'copy_paste', 'label': 'Copy-paste', 'group': 'Augmentation', 'type': 'float', 'default': 0.0, 'min': 0, 'max': 1, 'step': 0.05, 'help': 'Probability of pasting objects between images (needs segments; little effect on boxes).'},
]
_BY_KEY = {p['key']: p for p in PARAMS}
DATASET_KEYS = ('val_fraction', 'include_negatives', 'split_seed', 'split_method', 'balance', 'balance_threshold', 'max_repeat')


def defaults() -> dict:
    return {p['key']: p['default'] for p in PARAMS}


def clean_params(given: dict | None) -> dict:
    """Defaults overlaid with the given values, each checked against PARAMS. Raises ValueError with the reason."""
    out = defaults()
    for k, v in (given or {}).items():
        p = _BY_KEY.get(k)
        if p is None: raise ValueError(f'Unknown training setting: {k}')
        t = p['type']
        try:
            if t == 'bool':
                if isinstance(v, str): v = v.strip().lower() in ('1', 'true', 'yes', 'on')
                v = bool(v)
            elif t == 'int': v = int(v)
            elif t == 'float': v = float(v)
            elif t == 'select':
                v = str(v)
                if v not in p['options']: raise ValueError
            else: v = str(v).strip()[:64]
        except (TypeError, ValueError):
            raise ValueError(f"{p['label']}: invalid value {v!r}") from None
        if t in ('int', 'float'):
            if v != v or ('min' in p and v < p['min']) or ('max' in p and v > p['max']):
                raise ValueError(f"{p['label']} must be between {p.get('min')} and {p.get('max')}")
        out[k] = v
    if out['batch'] != -1 and not (0 < out['batch'] < 1 or (out['batch'] >= 1 and float(out['batch']).is_integer())):
        raise ValueError('Batch size must be -1 (auto), a whole number of images, or a GPU-memory fraction between 0 and 1')
    if out['device'] and not re.fullmatch(r'cpu|mps|\d+(,\d+)*', out['device']): raise ValueError("Device must be empty, 'cpu', 'mps' or GPU numbers like 0 or 0,1")
    return out


def train_args(params: dict) -> dict:
    """The Ultralytics YOLO.train() keyword arguments from cleaned params."""
    a = {k: v for k, v in params.items() if k not in DATASET_KEYS}
    a['cache'] = {'false': False, 'ram': 'ram', 'disk': 'disk'}[a['cache']]
    a['batch'] = int(a['batch']) if a['batch'] >= 1 or a['batch'] == -1 else a['batch']
    a['device'] = a['device'] or None
    return a


def safe_name(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '-', name.strip()).strip('.-_')[:60]


# ---------- source models ----------
def source_models() -> list[dict]:
    """The .pt files training can start from on this machine: the detection models, earlier training runs, and the
    Ultralytics pretrained weights (downloaded on first use)."""
    out, seen = [], set()
    def add(path, label, kind):
        key = str(path)
        if key in seen: return
        seen.add(key); out.append({'id': key, 'label': label, 'kind': kind, 'available': kind == 'pretrained' or Path(path).is_file()})
    for t in detector.TOWER_TYPES:
        p = detector.model_path(t)
        if p: add(p, f'{t.title()} detection model ({detector.model_name(t)})', 'detection')
    if detector.MODEL_PATH: add(detector.MODEL_PATH, f'YOLO_MODEL_PATH ({Path(detector.MODEL_PATH).name})', 'detection')
    if detector.MODELS_DIR.is_dir():
        for p in sorted(detector.MODELS_DIR.glob('*.pt')): add(p, f'{p.name} (models folder)', 'detection')
    runs = TRAIN_DIR / 'runs'
    if runs.is_dir():
        for p in sorted(runs.glob('*/weights/best.pt'), key=lambda p: p.stat().st_mtime, reverse=True):
            add(p, f'Fine-tuned: {p.parent.parent.name} (best.pt)', 'trained')
    for name in PRETRAINED: add(name, f'{name} (Ultralytics pretrained, COCO)', 'pretrained')
    return out


def resolve_source(source: str) -> str:
    if source in PRETRAINED: return source
    p = Path(source)
    if p.suffix.lower() != '.pt': raise ValueError('The source model must be a .pt file')
    if not p.is_file(): raise ValueError(f'Source model not found on the training machine: {source}')
    return str(p)


def info() -> dict:
    """What training can use on this machine (reported by the GPU worker to the server)."""
    from importlib.util import find_spec
    gpu = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception: pass
    return {'status': 'ready' if find_spec('ultralytics') else 'dependency_missing', 'gpu': gpu, 'train_dir': str(TRAIN_DIR),
            'models_dir': str(detector.MODELS_DIR), 'sources': source_models(), 'busy': _lock.locked()}


# ---------- dataset ----------
# ---------- train / validation split and class balancing ----------
def split_items(items: list[dict], val_fraction: float, seed: int, method: str = 'stratified') -> dict:
    """{id: 'train' | 'val'} for items [{'id', 'classes': {class_id: boxes}}].
    stratified: iterative multi-label stratification (Sechidis et al. 2011): the rarest classes are placed first, each
    image going to the split that still needs that class most, so every class gets ~val_fraction of its images in val,
    and a class with 2+ images has at least one image on each side. Images without boxes are split at random.
    random: a plain shuffle."""
    rng = random.Random(seed)
    order = sorted(items, key=lambda x: x['id']); rng.shuffle(order)
    if len(order) < 2: return {x['id']: 'train' for x in order}
    n_val = min(len(order) - 1, max(1, round(len(order) * val_fraction)))
    if method != 'stratified':
        return {x['id']: ('val' if i < n_val else 'train') for i, x in enumerate(order)}
    per_class = {}
    for x in order:
        for c in x['classes']: per_class.setdefault(c, []).append(x)
    want = {'val': {}, 'train': {}}
    for c, xs in per_class.items():
        v = round(len(xs) * val_fraction)
        if len(xs) >= 2: v = min(len(xs) - 1, max(1, v))
        want['val'][c] = v; want['train'][c] = len(xs) - v
    room = {'val': n_val, 'train': len(order) - n_val}
    split, left = {}, {c: len(xs) for c, xs in per_class.items()}
    while True:
        open_classes = [c for c in left if left[c] > 0]
        if not open_classes: break
        c = min(open_classes, key=lambda k: (left[k], k))  # the rarest class still to place
        for x in per_class[c]:
            if x['id'] in split: continue
            s = max(('val', 'train'), key=lambda p: (want[p][c], room[p], rng.random()))
            if room[s] <= 0 and room['val' if s == 'train' else 'train'] > 0: s = 'val' if s == 'train' else 'train'
            split[x['id']] = s; room[s] -= 1
            for k in x['classes']: want[s][k] -= 1; left[k] -= 1
    for x in order:  # images without boxes fill what is left of each split
        if x['id'] not in split:
            s = 'val' if room['val'] > 0 else 'train'; split[x['id']] = s; room[s] -= 1
    return split


def repeat_factors(train: list[dict], threshold: float, max_repeat: int, seed: int) -> dict:
    """{id: copies} for the training images: repeat-factor sampling (Gupta et al., LVIS 2019). A class in a fraction f
    of the training images gets r = max(1, sqrt(threshold / f)); an image is repeated by the largest r of its classes,
    capped at max_repeat, rounded at random so the expected count is kept. Images of common classes stay at 1."""
    n = len(train)
    if not n or threshold <= 0 or max_repeat <= 1: return {x['id']: 1 for x in train}
    freq = {}
    for x in train:
        for c in x['classes']: freq[c] = freq.get(c, 0) + 1
    r_class = {c: max(1.0, math.sqrt(threshold / (k / n))) for c, k in freq.items()}
    rng = random.Random(seed + 1); out = {}
    for x in sorted(train, key=lambda x: x['id']):
        r = min(float(max_repeat), max([r_class[c] for c in x['classes']], default=1.0))
        out[x['id']] = int(r) + (1 if rng.random() < r - int(r) else 0)
    return out


def split_report(items: list[dict], split: dict, repeats: dict, names: list[str]) -> dict:
    """Per-class images and boxes in train / val, training images after balancing, and warnings."""
    rows = {i: {'id': i, 'name': n, 'train_images': 0, 'val_images': 0, 'train_boxes': 0, 'val_boxes': 0, 'train_images_balanced': 0} for i, n in enumerate(names)}
    tot = {'train': 0, 'val': 0, 'train_balanced': 0, 'negatives_train': 0, 'negatives_val': 0}
    for x in items:
        s = split.get(x['id'])
        if s is None: continue
        tot[s] += 1
        if s == 'train': tot['train_balanced'] += repeats.get(x['id'], 1)
        if not x['classes']: tot[f'negatives_{s}'] += 1
        for c, b in x['classes'].items():
            r = rows.setdefault(c, {'id': c, 'name': f'class_{c}', 'train_images': 0, 'val_images': 0, 'train_boxes': 0, 'val_boxes': 0, 'train_images_balanced': 0})
            r[f'{s}_images'] += 1; r[f'{s}_boxes'] += b
            if s == 'train': r['train_images_balanced'] += repeats.get(x['id'], 1)
    used = [r for r in rows.values() if r['train_images'] + r['val_images']]
    warnings = []
    for r in used:
        n = r['train_images'] + r['val_images']
        if n == 1: warnings.append(f"{r['name']}: only 1 image, so it cannot be validated; approve more images of it")
        elif n < 10: warnings.append(f"{r['name']}: only {n} images; results for it will be unreliable")
    if used:
        most = max(r['train_boxes'] for r in used); least = min((r for r in used if r['train_boxes']), key=lambda r: r['train_boxes'], default=None)
        if least and most / least['train_boxes'] >= 20:
            warnings.append(f"Imbalance: {max(used, key=lambda r: r['train_boxes'])['name']} has {most} training boxes, {least['name']} {least['train_boxes']}")
    unused = [r['name'] for r in rows.values() if not (r['train_images'] + r['val_images'])]
    return {'totals': tot, 'classes': sorted(rows.values(), key=lambda r: r['id']), 'warnings': warnings, 'classes_without_images': unused}


def label_classes(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        p = line.split()
        if p:
            try: c = int(p[0])
            except ValueError: continue
            out[c] = out.get(c, 0) + 1
    return out


def plan(items: list[dict], params: dict, names: list[str]) -> tuple[dict, dict, dict]:
    """(split, repeats, report) for items [{'id', 'classes'}] with the dataset settings in params."""
    split = split_items(items, params['val_fraction'], params['split_seed'], params.get('split_method', 'stratified'))
    train = [x for x in items if split.get(x['id']) == 'train']
    repeats = repeat_factors(train, params.get('balance_threshold', 0.3), params.get('max_repeat', 5), params['split_seed']) if params.get('balance', 'repeat_factor') == 'repeat_factor' else {x['id']: 1 for x in train}
    return split, repeats, split_report(items, split, repeats, names)


def _place(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try: os.link(src, dst)  # same drive: no copy
    except OSError: shutil.copy2(src, dst)


def build_dataset(work: Path, items: list[dict], names: list[str], params: dict, uploads: Path) -> dict:
    """Copy the approved images and their YOLO label files into work/dataset (stratified train / val split, rare-class
    images repeated in train) and write data.yaml. items: [{'media_id', 'image_key', 'label_key'}] (keys relative to
    the uploads folder)."""
    ds = work / 'dataset'
    if ds.exists(): shutil.rmtree(ds)
    loaded, skipped = [], []
    for x in items:
        try:
            img = storage.fetch(uploads / x['image_key']); lab = storage.fetch(uploads / x['label_key'])
            if not lab.is_file(): raise FileNotFoundError('label file missing')
            text = lab.read_text(encoding='utf-8')
        except Exception as e:
            skipped.append(f"media {x['media_id']}: {e}"[:200]); continue
        loaded.append({'id': x['media_id'], 'img': img, 'text': text, 'classes': label_classes(text)})
    if not loaded: raise ValueError('No usable training images: ' + '; '.join(skipped[:5]))
    split, repeats, report = plan(loaded, params, names)
    for x in loaded:
        part = split[x['id']]; stem = f"m{x['id']:07d}"
        for k in range(repeats.get(x['id'], 1) if part == 'train' else 1):  # repeats: hard links, no extra disk on the same drive
            name = stem if k == 0 else f'{stem}_r{k}'
            _place(x['img'], ds / 'images' / part / f"{name}{x['img'].suffix.lower()}")
            (ds / 'labels' / part).mkdir(parents=True, exist_ok=True)
            (ds / 'labels' / part / f'{name}.txt').write_text(x['text'], encoding='utf-8', newline='\n')
    t = report['totals']
    val = 'images/val' if t['val'] else 'images/train'  # a single image validates on itself
    yaml = [f'path: {ds.as_posix()}', 'train: images/train', f'val: {val}', f'nc: {len(names)}', 'names:']
    yaml += [f'  {i}: {json.dumps(n)}' for i, n in enumerate(names)]
    (ds / 'data.yaml').write_text('\n'.join(yaml) + '\n', encoding='utf-8')
    return {'train': t['train'], 'val': t['val'], 'train_balanced': t['train_balanced'], 'boxes': sum(sum(x['classes'].values()) for x in loaded),
            'negatives': t['negatives_train'] + t['negatives_val'], 'skipped': skipped, 'classes': report['classes'], 'warnings': report['warnings'],
            'split_method': params.get('split_method', 'stratified'), 'balance': params.get('balance', 'repeat_factor')}


# ---------- training ----------
_METRICS = {'precision': 'metrics/precision(B)', 'recall': 'metrics/recall(B)', 'mAP50': 'metrics/mAP50(B)', 'mAP50_95': 'metrics/mAP50-95(B)',
            'val_box_loss': 'val/box_loss', 'val_cls_loss': 'val/cls_loss', 'train_box_loss': 'train/box_loss', 'train_cls_loss': 'train/cls_loss'}


def _round(v):
    try: return round(float(v), 5)
    except (TypeError, ValueError): return None


def read_history(csv_path: Path) -> list[dict]:
    if not csv_path.is_file(): return []
    rows = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v for k, v in r.items() if k}
            rows.append({'epoch': int(float(r.get('epoch', len(rows) + 1))), **{k: _round(r.get(v)) for k, v in _METRICS.items()}})
    return rows


def _ultralytics_train(source: str, data_yaml: Path, project: Path, name: str, args: dict, on_epoch, on_batch):
    """Run Ultralytics training. on_epoch(trainer) / on_batch(trainer) may set trainer.stop = True to stop early."""
    from ultralytics import YOLO
    model = YOLO(source, task='detect')
    model.add_callback('on_fit_epoch_end', on_epoch)
    model.add_callback('on_train_batch_end', on_batch)
    model.train(data=str(data_yaml), project=str(project), name=name, exist_ok=True, plots=True, verbose=False, **args)


def train(payload: dict, progress) -> dict:
    """payload: {'run_id', 'name', 'source', 'params', 'names', 'items': [{media_id, image_key, label_key}]}
    progress(stage, pct, detail_json) returns False when the run was cancelled."""
    from .tasks import ROOT  # uploads folder
    if not _lock.acquire(blocking=False): raise RuntimeError('Another training run is in progress on this machine')
    try:
        t0 = time.time(); params = payload['params']; name = payload['name']
        work = TRAIN_DIR / 'runs' / name; work.mkdir(parents=True, exist_ok=True)
        source = resolve_source(payload['source'])
        progress('dataset', 0, json.dumps({'message': f"Preparing {len(payload['items'])} images"}))
        ds = build_dataset(work, payload['items'], payload['names'], params, ROOT)
        progress('dataset', 2, json.dumps({'message': f"Dataset: {ds['train']} train ({ds['train_balanced']} after balancing) / {ds['val']} validation images, {ds['boxes']} boxes"}))
        state = {'stopped': False, 'last': 0.0, 'epoch': None, 'i': 0}

        def report(trainer, stage, pct, extra):
            if progress(stage, pct, json.dumps(extra)) is False:
                state['stopped'] = True; trainer.stop = True

        def on_epoch(trainer):
            m = trainer.metrics or {}; epoch = trainer.epoch + 1; total = trainer.epochs
            losses = trainer.label_loss_items(trainer.tloss, prefix='train') if getattr(trainer, 'tloss', None) is not None else {}
            row = {'epoch': epoch, **{k: _round({**losses, **m}.get(v)) for k, v in _METRICS.items()}}
            report(trainer, 'epoch', 3 + 96 * epoch / max(total, 1), {'epoch': epoch, 'epochs': total, 'row': row})

        def on_batch(trainer):
            if state.get('epoch') != trainer.epoch: state.update(epoch=trainer.epoch, i=0)
            state['i'] += 1
            if time.time() - state['last'] < 5: return
            state['last'] = time.time()
            nb = max(len(trainer.train_loader), 1); i = min(state['i'], nb)
            epoch, total = trainer.epoch + 1, trainer.epochs
            report(trainer, 'training', 3 + 96 * (trainer.epoch + i / nb) / max(total, 1), {'epoch': epoch, 'epochs': total, 'message': f'Epoch {epoch}/{total}'})

        _ultralytics_train(source, work / 'dataset' / 'data.yaml', TRAIN_DIR / 'runs', name, train_args(params), on_epoch, on_batch)
        weights = work / 'weights'
        if not (weights / 'best.pt').is_file() and not (weights / 'last.pt').is_file(): raise RuntimeError('Training finished without saving weights')
        files = []
        for p in sorted(work.iterdir()):
            if p.is_file() and p.suffix.lower() in ('.csv', '.png', '.jpg', '.yaml'): files.append(p)
        files += [p for p in (weights / 'best.pt', weights / 'last.pt') if p.is_file()]
        for p in files:
            try: storage.push(p)  # the server downloads them from the bucket when it is not this machine
            except Exception: pass
        history = read_history(work / 'results.csv')
        best = max(history, key=lambda r: (r.get('mAP50_95') or 0) * .9 + (r.get('mAP50') or 0) * .1) if history else {}
        return {'name': name, 'dataset': ds, 'history': history, 'best_epoch': best.get('epoch'), 'metrics': best, 'stopped': state['stopped'],
                'files': [p.relative_to(TRAIN_DIR).as_posix() for p in files], 'best': (weights / 'best.pt').relative_to(TRAIN_DIR).as_posix() if (weights / 'best.pt').is_file() else None,
                'last': (weights / 'last.pt').relative_to(TRAIN_DIR).as_posix() if (weights / 'last.pt').is_file() else None,
                'seconds': round(time.time() - t0), 'source': source}
    finally:
        _lock.release()


def activate(payload: dict, progress=None) -> dict:
    """Make a run's best.pt the detection model for a tower type: <YOLO_MODELS_DIR>/<type>.pt (old one backed up)."""
    t = payload['tower_type']
    if t not in detector.TOWER_TYPES: raise ValueError('Unknown tower type')
    src = storage.fetch(TRAIN_DIR / payload['weights'])
    if not src.is_file(): raise FileNotFoundError(f"{payload['weights']} is not on the training machine")
    detector.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst = detector.MODELS_DIR / f'{t}.pt'; backup = None
    if dst.is_file():
        backup = dst.with_name(f"{t}.backup-{datetime.now():%Y%m%d-%H%M%S}.pt"); shutil.copy2(dst, backup)
    tmp = dst.with_suffix('.pt.tmp'); shutil.copy2(src, tmp); tmp.replace(dst)
    with detector._lock: detector._models.clear()  # the next detection loads the new weights
    w = sys.modules.get('app.worker')
    if w is not None: w._caps['at'] = 0.0  # report the new model to the server on the next poll
    return {'tower_type': t, 'path': str(dst), 'backup': str(backup) if backup else None, 'model': detector.model_name(t)}
