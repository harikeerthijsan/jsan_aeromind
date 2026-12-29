"""YOLO training labels for QC-approved images.

When a reviewer approves an image, its approved boxes are written beside the image (same folder, same name, `.txt`)
in the YOLO detection training format, one box per line:

    <class_id> <x_center> <y_center> <width> <height>

with the four coordinates normalised to 0-1 by the image size. An approved image with no boxes gets an empty file
(a reviewed negative, which YOLO trains on as background). The folder also gets `classes.txt` (one class name per
line, line number = class id) so the labels can be read without the database.
"""
from __future__ import annotations

from pathlib import Path

from . import storage


def label_path(image_path: Path) -> Path:
    return image_path.with_suffix('.txt')


def yolo_lines(boxes, width: int, height: int) -> list[str]:
    lines = []
    for b in boxes:
        x1, x2 = sorted((min(max(b.x1, 0), width), min(max(b.x2, 0), width)))
        y1, y2 = sorted((min(max(b.y1, 0), height), min(max(b.y2, 0), height)))
        if x2 - x1 <= 0 or y2 - y1 <= 0: continue
        lines.append(f'{b.class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} '
                     f'{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}')
    return lines


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8', newline='\n')
    tmp.replace(path)
    try:
        storage.push(path)  # keep it with the image in the bucket, when one is configured
    except Exception:
        pass  # the label is still on disk; a bucket hiccup must not undo an approval


def write_label(image_path: Path, boxes, width: int, height: int, classes: dict[str, int]):
    """Write the YOLO label for one approved image and refresh the folder's classes.txt."""
    lines = yolo_lines(boxes, width, height)
    _write(label_path(image_path), '\n'.join(lines) + ('\n' if lines else ''))
    by_id = {i: n for n, i in classes.items()}
    if by_id:
        names = [by_id.get(i, f'class_{i}') for i in range(max(by_id) + 1)]
        _write(image_path.parent / 'classes.txt', '\n'.join(names) + '\n')


def delete_label(image_path: Path):
    p = label_path(image_path)
    p.unlink(missing_ok=True)
    storage.delete(p)
