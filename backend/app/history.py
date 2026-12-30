"""Who did what: every human action becomes a ReviewEvent row, shown on the Activity page and on the tower or photo itself.

Rows are only ever added. When the thing itself is deleted its rows stay, with a negative target_id: SQLite can give the
same id to a later row, which must not inherit them."""
from collections import Counter
from sqlalchemy import update
from .models import Inspection, ReviewEvent, now

UNKNOWN = 'Not recorded'  # work from before names were recorded
SITE_FIELDS = {'code': 'Tower ID', 'name': 'Name', 'region': 'Region', 'tower_type': 'Structure', 'height_m': 'Height (m)', 'latitude': 'Latitude',
               'longitude': 'Longitude', 'status': 'Status', 'operator': 'Operator', 'address': 'Address', 'notes': 'Notes'}

def who(request):
    """(user id, name) of the signed-in person; (None, None) when sign-in is switched off."""
    u = getattr(getattr(request, 'state', None), 'auth_user', None)
    return (u.id, u.name) if u else (None, None)

def log_event(db, request, kind, target_id, action, detail='', *, inspection_id=None, site_id=None, label=None, changes=None, after=None):
    """Add an event (committed with the caller's work). after: whose earlier work this changes."""
    uid, name = who(request)
    if inspection_id and site_id is None:
        i = db.get(Inspection, inspection_id); site_id = i.site_id if i else None
    e = ReviewEvent(kind=kind, target_id=target_id, action=action, detail=detail or '', inspection_id=inspection_id, site_id=site_id,
                    label=(label or '')[:255] or None, changes=changes or None, after_user=after, user_id=uid, user_name=name)
    db.add(e); return e

def previous(request, row, decided=True):
    """Whose decision on this row is about to be replaced; None when it is the same person's, or there was none."""
    if not decided or row.reviewed_by_id == who(request)[0]: return None
    return row.reviewed_by or UNKNOWN

def sign_review(db, request, kind, row, action, before, detail='', **where):
    """Record who decided on a defect or 3D box: the latest on the row, every decision in the history."""
    after = previous(request, row, row.reviewed_at is not None)
    row.reviewed_by_id, row.reviewed_by = who(request); row.reviewed_at = now()
    log_event(db, request, kind, row.id, action, detail, after=after, changes=[change('Decision', before, action)] if before != action else None, **where)

def forget_target(db, kind, ids):
    db.execute(update(ReviewEvent).where(ReviewEvent.kind == kind, ReviewEvent.target_id.in_(list(ids))).values(target_id=-ReviewEvent.target_id)
               .execution_options(synchronize_session=False))

def forget_inspection(db, inspection_id):
    """The same for everything done in a deleted inspection: its events stay on the Activity page. Defects, assets and
    structures belong to the tower and live on, so those keep their ids."""
    mine = update(ReviewEvent).where(ReviewEvent.inspection_id == inspection_id).execution_options(synchronize_session=False)
    db.execute(mine.where(ReviewEvent.target_id > 0, ReviewEvent.kind.not_in(['defect', 'asset', 'structure', 'tower', 'training'])).values(target_id=-ReviewEvent.target_id))
    db.execute(mine.values(inspection_id=-inspection_id))

def _show(v):
    if v is None or v == '': return 'empty'
    s = f'{v:g}' if isinstance(v, float) and abs(v) >= 1e-4 and v == round(v, 4) else str(v).replace('_', ' ')
    return s if len(s) <= 80 else s[:77] + '...'
def change(label, a, b): return f'{label}: {_show(a)} → {_show(b)}'
def row_changes(row, new, labels):
    """What setting `new` on the row changes, as text."""
    return [change(labels.get(k, k.replace('_', ' ').capitalize()), getattr(row, k), v) for k, v in new.items() if getattr(row, k) != v]

def _iou(a, b):
    w = min(a.x2, b.x2) - max(a.x1, b.x1); h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0: return 0.
    i = w * h
    return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i)

def box_changes(old, new):
    """What one approval of a photo changed in the boxes of the one before. Boxes have no lasting id, so each new box is
    paired with the old one from the same detection, else with the one it overlaps most."""
    pairs = []
    for i, a in enumerate(old):
        for j, b in enumerate(new):
            s = _iou(a, b)
            if a.detection_id is not None and a.detection_id == b.detection_id: s += 2
            elif s < .3: continue
            pairs.append((s + (.1 if a.class_name == b.class_name else 0), i, j))
    left, right, match = set(range(len(old))), set(range(len(new))), []
    for _, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        if i in left and j in right: left.remove(i); right.remove(j); match.append((old[i], new[j]))
    out = []; name = lambda b: b.class_name.replace('_', ' ')
    def listed(boxes, verb):
        if boxes: out.append(f'{len(boxes)} box{"es" if len(boxes) != 1 else ""} {verb}: ' + ', '.join(f'{k}{f" ×{n}" if n > 1 else ""}' for k, n in Counter(map(name, boxes)).most_common()))
    listed([new[j] for j in sorted(right)], 'added'); listed([old[i] for i in sorted(left)], 'removed')
    listed([b for a, b in match if max(abs(a.x1 - b.x1), abs(a.y1 - b.y1), abs(a.x2 - b.x2), abs(a.y2 - b.y2)) >= 1], 'moved or resized')
    for label, key in (('Class', 'class_name'), ('Condition', 'condition_grade'), ('Manufacturer', 'manufacturer'), ('Product model', 'product_model')):
        for (a, b), n in Counter((getattr(a, key), getattr(b, key)) for a, b in match if (getattr(a, key) or None) != (getattr(b, key) or None)).most_common():
            out.append(change(label, a, b) + (f' (×{n})' if n > 1 else ''))
    listed([b for a, b in match if (a.condition_defects or []) != (b.condition_defects or [])], 'with changed defect details')
    return out or ['No changes to the boxes']

def file_list(names, most=100):
    names = sorted(names); return names[:most] + ([f'and {len(names) - most} more'] if len(names) > most else [])
