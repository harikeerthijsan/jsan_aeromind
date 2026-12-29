"""Detection classes: index = YOLO class id.

The list lives in the detection_classes table, seeded with DEFAULT (ids 0..15 in this order). New classes are appended
with the next id (from the Model Training page, or when a reviewer approves a box with a new class name); ids are never
reused or renumbered, so every label file written earlier keeps its meaning.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

DEFAULT = [
    'sector_antenna',
    'microwave_dish',
    'rru',
    'junction_box',
    'mounting_brackets',
    'aviation_light',
    'microwave_dish_antenna',
    'tower_structure',
    'bolts',
    'ladder',
    'cabinets',
    'Foundation',
    'Security Fence',
    'Jumper Cables / RF Cables',
    'Cable Management System',
    'Cable Clamps',
]


def clean(name: str) -> str:
    return ' '.join((name or '').split())[:100]


def seed(db):
    """Fill an empty class table: the default list, then names already used in detections / annotations (their ids
    kept when free)."""
    from .models import DetectionClass, Detection, Annotation
    if db.scalar(select(func.count()).select_from(DetectionClass)): return
    ids = {}
    for i, n in enumerate(DEFAULT): ids[n] = i
    for m in (Detection, Annotation):
        for name, cid in db.execute(select(m.class_name, m.class_id).distinct().order_by(m.class_id)):
            if name and name not in ids: ids[name] = cid if cid not in ids.values() else max(ids.values()) + 1
    db.add_all(DetectionClass(id=i, name=n, created_by='system') for n, i in ids.items())
    db.commit()


def catalog(db) -> dict[str, int]:
    """{name: class id} of every class."""
    from .models import DetectionClass
    seed(db)
    return {n: i for i, n in db.execute(select(DetectionClass.id, DetectionClass.name).order_by(DetectionClass.id))}


def names(db) -> list[str]:
    """Class names by id (a gap, which should not happen, is named class_<id>)."""
    by_id = {i: n for n, i in catalog(db).items()}
    return [by_id.get(i, f'class_{i}') for i in range(max(by_id) + 1)] if by_id else []


def add(db, name: str, by: str | None = None, class_id: int | None = None) -> tuple[int, bool]:
    """(id, created) for a class name: an existing class keeps its id, a new one gets class_id when free, else the next id."""
    from .models import DetectionClass
    name = clean(name)
    if not name: raise ValueError('Class name is empty')
    have = catalog(db)
    if name in have: return have[name], False
    for _ in range(5):  # two reviewers adding at once: retry with the next id
        used = set(db.scalars(select(DetectionClass.id)).all())
        cid = class_id if class_id is not None and class_id >= 0 and class_id not in used else (max(used) + 1 if used else 0)
        try:
            db.add(DetectionClass(id=cid, name=name, created_by=by)); db.commit(); return cid, True
        except IntegrityError:
            db.rollback()
            if (got := catalog(db).get(name)) is not None: return got, False
            class_id = None
    raise RuntimeError('Could not add the class, try again')


def mismatches(fixed: list[str], model: dict[int, str]) -> list[str]:
    """Where a detection model's classes disagree with the class list (its boxes would get other ids)."""
    out = []
    for i, n in sorted(model.items()):
        if i >= len(fixed): out.append(f'{i}: model has {n!r}, not in the class list')
        elif fixed[i] != n: out.append(f'{i}: model has {n!r}, class list has {fixed[i]!r}')
    return out
