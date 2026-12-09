"""Generic CAD layer: whatever man-made shapes a point cloud holds round its structures, as tubes, bars, plates and boxes.

Worker side only (numpy + scipy), like the fitters. It does not know what a part is (a pole, a brace, a cabinet): that is
the recognition layer's (app/structure_fit.py, app/lattice_fit.py), whose members it leaves out, so each part is drawn
once. Used as the CAD view of anything no recogniser handles and as the base for editing; not compared between surveys.
generate(points, colors, bases, recognised) -> {'version', 'members', 'stats'}; members in the cloud's local metres.
"""
import numpy as np

from .structure_fit import _foliage, _min_rect as _min_rect_xy

VERSION = 'generic-1'

AREA_M = 15.0                  # shapes within this of a structure (horizontally): the compound, not the whole scan
VOXEL_M = 0.05
GROUND_CELL_M, GROUND_ABOVE_M = 1.0, 0.25   # ground: within this of its 1 m cell's low points
NEIGHBOURS = 16                # local shape: the nearest points round each
VEGETATION_SHARE = 0.3         # a cluster with more of its points volumetric than this is vegetation
SCATTER = 0.3                  # ... volumetric (a bush, a crown) when the smallest spread is this share of the largest
RECOGNISED_M = 0.15            # points this close to a recognised member are that member's
HEAD_REACH = 1.6               # a lattice head without equipment: its frame reaches this far beyond its (median) outline
LINK_M, MIN_POINTS = 0.12, 50  # clusters: points this close, at least this many
LINEAR, PLANAR = 0.05, 0.05    # a cluster is a line when spread 2 / spread 1 < LINEAR, a plate when spread 3 / spread 2 < PLANAR
TUBE_R_M = 0.04                # a line of this radius or more is a tube (a post, a pole), thinner a bar (a brace, a rail)
SPLIT_M = 3.0                  # a cluster longer than this that is no single shape is split into straight bars
LINE_TOL_M, LINE_MIN_POINTS, LINE_MIN_M = 0.05, 30, 0.5
LINE_CONTINUITY = 0.6          # a member is continuous: points along this share of it (10 cm steps); straight bits of a hedge are not
BOX_MIN_M, BOX_MIN_POINTS, PLATE_MIN_M2 = 0.25, 100, 0.25   # smaller is debris (or a leaf cluster), not a part


def generate(points, colors, bases, recognised=()):
    """Shapes round the structures at bases (local xy), leaving out what the recognised members already draw."""
    points = np.asarray(points, float); colors = np.asarray(colors)
    if not len(bases) or not len(points): return {'version': VERSION, 'members': [], 'stats': {}}
    B = np.asarray(bases, float)
    near = np.min(np.linalg.norm(points[:, None, :2] - B[None, :, :], axis=2), axis=1) <= AREA_M
    P = points[near & ~_foliage(colors)]
    P = P[np.unique(np.floor(P / VOXEL_M).astype(np.int64), axis=0, return_index=True)[1]]  # one point per 5 cm voxel
    on_ground, ground_at = _ground(P); P = P[~on_ground]
    if recognised: P = P[~(_on_members(P, recognised) | _inside_towers(P, recognised))]
    S = _scattered(P); members = []
    for k in _clusters(P):  # a cluster mostly volumetric is a tree or a bush: its stray straight bits are no part either
        if S[k].mean() <= VEGETATION_SHARE: members += _shapes(P[k], ground_at)
    members.sort(key=lambda m: tuple(np.round(_where(m), 2)))
    for i, m in enumerate(members): m['id'] = f'g{i}'
    kinds = {}
    for m in members: kinds[m['kind']] = kinds.get(m['kind'], 0) + 1
    return {'version': VERSION, 'members': members, 'stats': {'points': int(len(P)), 'kinds': kinds}}


def _ground(P):
    """Ground points: within GROUND_ABOVE_M of the lowest points (5th percentile) of their 1 m cell, the lowest of it and
    its neighbours (a cabinet filling a cell does not lift it). Returns (mask, ground level under an xy)."""
    from scipy import ndimage
    c = np.floor(P[:, :2] / GROUND_CELL_M).astype(int); c -= c.min(0); n = c.max(0) + 1
    low = np.full(n, np.inf); key = c[:, 0] * n[1] + c[:, 1]; order = np.argsort(key); ks, first = np.unique(key[order], return_index=True)
    for k, a, b in zip(ks, first, list(first[1:]) + [len(order)]): low.flat[k] = np.percentile(P[order[a:b], 2], 5)
    low = ndimage.minimum_filter(low, 3, mode='nearest'); o = np.floor(P[:, :2].min(0) / GROUND_CELL_M).astype(int)
    def ground_at(xy):  # the ground level under a point (for boxes standing on it)
        i = np.clip(np.floor(np.asarray(xy) / GROUND_CELL_M).astype(int) - o, 0, n - 1); return float(low[i[0], i[1]])
    return P[:, 2] - low[c[:, 0], c[:, 1]] < GROUND_ABOVE_M, ground_at


def _scattered(P):
    """Points whose neighbourhood is volumetric (a tree's crown, a bush): its smallest spread SCATTER of its largest."""
    from scipy.spatial import cKDTree
    if len(P) < NEIGHBOURS: return np.zeros(len(P), bool)
    _, idx = cKDTree(P).query(P, NEIGHBOURS); N = P[idx] - P[idx].mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', N, N) / NEIGHBOURS)  # ascending
    return ev[:, 0] > SCATTER * ev[:, 2]


def _seg_dist(P, a, b):
    ab = np.asarray(b, float) - a; t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1); return np.linalg.norm(P - (a + np.outer(t, ab)), axis=1)


def _on_members(P, members):
    """Points on a recognised member (within RECOGNISED_M of its surface): tubes and lines by distance to their axis, rings
    to their circle, boxes inside them (grown by the margin)."""
    on = np.zeros(len(P), bool)
    for m in members:
        t = m['type']
        if t == 'frustum': on |= _seg_dist(P, np.asarray(m['p0'], float), m['p1']) < max(m['r0'], m['r1']) + RECOGNISED_M
        elif t == 'polyline':
            pts = np.asarray(m['points'], float)
            for a, b in zip(pts[:-1], pts[1:]): on |= _seg_dist(P, a, b) < RECOGNISED_M
        elif t == 'ring':
            c = np.asarray(m['c'], float); d = P - c; r = np.hypot(d[:, 0], d[:, 1])
            on |= (np.abs(r - m['r']) < RECOGNISED_M + .3) & (np.abs(d[:, 2]) < m['h'] / 2 + RECOGNISED_M)
        elif t == 'box':
            b = np.radians(m['bearing']); u = np.array([np.sin(b), np.cos(b)]); v = np.array([u[1], -u[0]]); d = P - np.asarray(m['center'], float)
            w, o, h = m['size']
            on |= (np.abs(d[:, :2] @ v) < w / 2 + RECOGNISED_M) & (np.abs(d[:, :2] @ u) < o / 2 + RECOGNISED_M) & (np.abs(d[:, 2]) < h / 2 + RECOGNISED_M)
    return on


def _inside_towers(P, members):
    """Points inside a recognised lattice tower: within the polygon of its legs at their height (+ RECOGNISED_M), or inside
    its head frame. Its braces, cables and head are the recognised layer's (drawn from the measured pattern)."""
    inside = np.zeros(len(P), bool)
    legs = {}
    for m in members:
        if m['type'] == 'frustum' and m['ref'].startswith('leg_lines['): legs.setdefault(m['ref'], []).append((np.asarray(m['p0'], float), np.asarray(m['p1'], float)))
    if len(legs) >= 3:
        pieces = [sorted(v, key=lambda ab: ab[0][2]) for v in legs.values()]
        lo, hi = min(p[0][0][2] for p in pieces), max(p[-1][1][2] for p in pieces)
        k = np.flatnonzero((P[:, 2] >= lo) & (P[:, 2] <= hi)); z = P[k, 2]
        corners = []
        for p in pieces:  # each leg's xy at the points' heights
            zz = np.array([a[2] for a, _ in p] + [p[-1][1][2]]); xs = np.array([a[0] for a, _ in p] + [p[-1][1][0]]); ys = np.array([a[1] for a, _ in p] + [p[-1][1][1]])
            corners.append(np.c_[np.interp(z, zz, xs), np.interp(z, zz, ys)])
        C = np.stack(corners, 1); ctr = C.mean(1); ang = np.arctan2(C[..., 1] - ctr[:, None, 1], C[..., 0] - ctr[:, None, 0]); C = np.take_along_axis(C, np.argsort(ang, 1)[..., None], 1)
        q = P[k, :2]; ok = np.ones(len(k), bool)
        for i in range(C.shape[1]):  # inside every edge of the (convex, counter-clockwise) leg polygon, with a margin
            a, b = C[:, i], C[:, (i + 1) % C.shape[1]]; e = b - a; L = np.linalg.norm(e, axis=1)
            ok &= (e[:, 0] * (q[:, 1] - a[:, 1]) - e[:, 1] * (q[:, 0] - a[:, 0])) / np.maximum(L, 1e-9) > -RECOGNISED_M
        inside[k[ok]] = True
    head = [np.asarray(m['points'], float) for m in members if m['type'] == 'polyline' and m['ref'] == 'head']
    if head:
        H = np.vstack(head); c = np.unique(H[:, :2].round(2), axis=0).mean(0)  # distinct corners: a closed ring repeats its first
        eq = [m for m in members if m['type'] == 'box' and m['ref'].startswith('equipment[')]  # the head reaches out to its equipment;
        r = max([np.hypot(*(np.asarray(m['center'][:2]) - c)) + max(m['size'][:2]) / 2 for m in eq] or [HEAD_REACH * np.hypot(*(H[:, :2] - c).T).max()]) + RECOGNISED_M
        # its drawn outline is a median radius, its corner posts stand further out
        inside |= (np.hypot(*(P[:, :2] - c).T) < r) & (P[:, 2] >= H[:, 2].min() - RECOGNISED_M) & (P[:, 2] <= H[:, 2].max() + RECOGNISED_M)
    return inside


def _clusters(P):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(P) < MIN_POINTS: return []
    pairs = cKDTree(P).query_pairs(LINK_M, output_type='ndarray')
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))), directed=False)
    counts = np.bincount(lab)
    return [np.flatnonzero(lab == k) for k in np.flatnonzero(counts >= MIN_POINTS)]  # point indices per cluster


def _pca(C):
    c = C.mean(0); ev, V = np.linalg.eigh(np.cov((C - c).T)); return c, ev[::-1], V[:, ::-1]  # descending


def _continuous(s, a, b):
    bins = np.arange(a, b + .1, .1); return len(bins) > 1 and np.histogram(s, bins)[0].astype(bool).mean() >= LINE_CONTINUITY


def _line_member(C, c, e1):
    s = (C - c) @ e1; a, b = np.percentile(s, [1, 99]); r = float(np.median(np.linalg.norm((C - c) - np.outer(s, e1), axis=1)))
    if not _continuous(s, a, b): return None
    p0, p1 = c + a * e1, c + b * e1; kind = 'tube' if r >= TUBE_R_M else 'bar'
    return {'type': 'frustum', 'kind': kind, 'p0': [round(float(x), 4) for x in p0], 'p1': [round(float(x), 4) for x in p1], 'r0': round(max(r, .01), 3), 'r1': round(max(r, .01), 3)}


def _shapes(C, ground_at=None):
    """One cluster as shapes: a line (tube / bar), a plate, a box, or - long and none of these - straight bars."""
    c, ev, V = _pca(C)
    if ev[1] < LINEAR * ev[0]: return [m for m in [_line_member(C, c, V[:, 0])] if m]
    if ev[2] < PLANAR * ev[1]:
        e1, e2, n = V[:, 0], V[:, 1], V[:, 2]
        up = e1 if abs(e1[2]) > abs(e2[2]) else e2; across = e2 if up is e1 else e1
        s, t, d = (C - c) @ across, (C - c) @ up, (C - c) @ n
        if np.ptp(np.percentile(s, [1, 99])) * np.ptp(np.percentile(t, [1, 99])) < PLATE_MIN_M2: return []
        return [{'type': 'plate', 'kind': 'plate', 'center': [round(float(x), 4) for x in c],
                 'size': [round(float(np.ptp(np.percentile(s, [1, 99]))), 3), round(float(np.ptp(np.percentile(t, [1, 99]))), 3), round(max(float(np.ptp(np.percentile(d, [2, 98]))), .02), 3)],
                 'normal': [round(float(x), 5) for x in n], 'up': [round(float(x), 5) for x in up]}]
    if np.ptp(C, axis=0).max() > SPLIT_M: return _bars(C)
    b = _box(C, ground_at); return [b] if len(C) >= BOX_MIN_POINTS and max(b['size']) >= BOX_MIN_M else []


def _box(C, ground_at=None):
    ctr, (w, l), yaw = _min_rect_xy(C[:, :2]); z0, z1 = np.percentile(C[:, 2], [1, 99])
    if ground_at:  # standing on the ground: its foot went with the ground points
        g = ground_at(ctr)
        if z0 - g <= GROUND_ABOVE_M + .1: z0 = g
    return {'type': 'box', 'kind': 'box', 'center': [round(float(ctr[0]), 4), round(float(ctr[1]), 4), round(float((z0 + z1) / 2), 4)],
            'bearing': round(yaw, 1), 'size': [round(w, 3), round(l, 3), round(float(z1 - z0), 3)]}


def _bars(C):
    """A tangle of members (a lattice not recognised, a frame): straight lines taken out one by one (RANSAC, fixed draws)
    while they hold LINE_MIN_POINTS over LINE_MIN_M; what is left, if compact enough, a box."""
    rng = np.random.default_rng(3); left = np.ones(len(C), bool); out = []
    while left.sum() >= LINE_MIN_POINTS and len(out) < 200:
        idx = np.flatnonzero(left); X = C[idx]; best = None
        for i, j in rng.integers(0, len(X), (300, 2)):
            d = X[j] - X[i]; L = np.linalg.norm(d)
            if L < LINE_MIN_M: continue
            e = d / L; s = (X - X[i]) @ e; inl = np.linalg.norm((X - X[i]) - np.outer(s, e), axis=1) < LINE_TOL_M
            if best is None or inl.sum() > best.sum(): best = inl
        if best is None or best.sum() < LINE_MIN_POINTS: break
        c, ev, V = _pca(X[best]); m = _line_member(X[best], c, V[:, 0]); left[idx[best]] = False
        if m and np.linalg.norm(np.subtract(m['p1'], m['p0'])) >= LINE_MIN_M: out.append(m)
    rest = C[left]
    if len(rest) >= BOX_MIN_POINTS and BOX_MIN_M <= np.ptp(rest, axis=0).max() <= SPLIT_M: out.append(_box(rest))
    return out


def _where(m):
    return np.asarray(m.get('center') or np.mean([m['p0'], m['p1']], 0), float)
