"""Parametric CAD models of lattice towers fitted to a point cloud (LiDAR or photo-built), for change tracking between surveys.

Worker side only (numpy + scipy, no database), like app/structure_fit.py, whose helpers it shares.
fit(points, colors, seeds, noisy) -> one result per structure, in the cloud's local metres (z up):
    {'xy', 'ground_z', 'kind': 'lattice', 'status', 'note', 'params', 'geometry'}
The legs are found from the whole tower body first (the bearings where its outermost points gather: 3 or 4 of them, a
regular polygon), then followed slice by slice: in each 25 cm slice a leg is the outermost points near its bearing. Robust
straight lines through them, per section (a section ends where the taper changes), give the legs; from them the face
widths, the axis (lean) and the twist. TWR-002's photo cloud showed this works where single slices are too sparse to
show the corners on their own (250-1600 points per slice).
"""
import numpy as np

from .structure_fit import _foliage, _line, _bearing, circle, CIRCLE_TOL_M

FITTER_VERSION = 'lattice-1'   # bump whenever results can change: comparisons only use fits of one version

NEAR_M = 8.0                   # ground level from the points within this distance of the base
SEARCH_M = 5.0                 # the tower's points: within this of its base (horizontally)
SLICE_M = 0.25                 # slices for following the legs
BODY_SLICE_M = 0.5             # slices for finding the legs' bearings
OUTER = 0.75                   # an outer point: at least this share of its slice's radius (98th percentile)
LEG_WINDOW_DEG = 15            # a leg's bearing window when counting outer points
LEG_POPULATED = 0.08           # every leg holds at least this share of the outer points (else not that many legs)
LEG_SECTOR_DEG = 25            # in a slice, a leg's points: within this of its bearing ...
LEG_OUTER = 0.8                # ... and among the outermost there (percentile of the sector's radii)
LEG_MIN_POINTS = 8
LEG_NEAR_M = 0.25              # a leg's own points: this close to its first line (its tube, not the braces beyond)
LEG_GATE_M = {False: 0.3, True: 0.4}   # a slice's leg position within this of the leg's straight line (LiDAR, photos): loose,
                                # a leg bends at a taper break (~0.2 m off one line), clutter round the foot is further
LEG_CORE_M = 0.15              # noisy clouds: a leg's centre from its points this close to their first median
LEG_R_MAX_M = 0.15             # a leg tube's radius at most (a circle fitted to its cross-section)
HEAD_WIDER_M, HEAD_MIN_M = 0.5, 1.0   # the head: the outline 0.5 m wider than the body just below it, for 1 m or more
FACE_TOL_M = 0.15              # a face's points: this close to the plane through its two legs
FACE_EDGE = 0.12               # ... and this share of the face width away from either leg
HORIZ_FILL = 0.6               # a horizontal: a 5 cm row holding points across this share of the face
PATTERN_TOL = 0.1              # a brace: points this close (share of the face) to its line in the panel's frame
PATTERN_MIN = 0.3              # a pattern needs this share of the panel's points on its braces
FACE_MIN_POINTS = 30
BREAK_MIN_DEG = 1.0            # a section ends where the legs' direction changes by more than this
BREAK_GAIN = 0.5               # ... and the break removes at least this share of the face-width misfit
FAILED_BELOW, PARTIAL_BELOW = 0.4, 0.6   # shares of the legs' slices that show them (status)
LEAN_SEEN = 0.7                # share of the body's slices that show every leg (else the lean is uncertain)
FIND_CELL_M, FIND_MIN_M, FIND_MERGE_M = 0.25, 6.0, 6.0   # finding towers without seeds: tall columns, merged per tower


def fit(points, colors, seeds=None, noisy=False):
    """Fit every lattice tower in the cloud. seeds: base positions (local xy), each reported even when it is not a lattice
    tower (status 'failed'); None = find them and keep only what fits."""
    points = np.asarray(points, float); colors = np.asarray(colors)
    P = points[~_foliage(colors)]; found = seeds is None; out = []
    for xy in (_find(P) if found else seeds):
        r = fit_one(points, P, np.asarray(xy, float), noisy)
        if r and not (found and r['status'] == 'failed'): out.append(r)
    return out


def _find(P):
    """Base positions of towers: 0.25 m cells holding points over FIND_MIN_M of height (each leg is such a column),
    merged within FIND_MERGE_M (one tower's legs), centred on their columns."""
    from scipy import ndimage
    if len(P) == 0: return []
    k = np.floor(P / FIND_CELL_M).astype(np.int64); k -= k.min(0); n = k.max(0) + 1
    vox = np.unique((k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2]); cells, counts = np.unique(vox // n[2], return_counts=True)
    tall = cells[counts * FIND_CELL_M >= FIND_MIN_M]
    if not len(tall): return []
    xy = (np.c_[tall // n[1], tall % n[1]] + .5) * FIND_CELL_M + np.floor(P[:, :2].min(0) / FIND_CELL_M) * FIND_CELL_M
    img = np.zeros((n[0], n[1]), bool); img[tall // n[1], tall % n[1]] = True
    lab, m = ndimage.label(ndimage.binary_dilation(img, iterations=int(FIND_MERGE_M / FIND_CELL_M / 2)))
    ids = lab[tall // n[1], tall % n[1]]
    return [xy[ids == i].mean(0) for i in range(1, m + 1) if (ids == i).any()]


def _centre(X):
    """A slice's centre: the centroid of its outline (convex hull), whatever the braces inside it are like. The points'
    median is pulled towards wherever the braces gather (K bracing: towards one leg), and the legs then look uneven."""
    from scipy.spatial import ConvexHull, QhullError
    m = np.median(X, 0); r = np.hypot(*(X - m).T); X = X[r <= 1.5 * np.percentile(r, 75)]  # its core: clutter beside it is further out
    try: h = X[ConvexHull(X).vertices]
    except (QhullError, ValueError): return np.median(X, 0)
    x, y = h[:, 0], h[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; a = cr.sum() / 2
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * a) if abs(a) > 1e-9 else np.median(X, 0)


def _bearings(X, H, z0, z1):
    """The legs' bearings round the body between z0 and z1: per BODY_SLICE_M slice, the bearings of its outer points from
    the slice's centre; their histogram has one peak per leg. 3 or 4 legs, whichever regular pattern holds points in every
    window. Returns (number of legs, bearing of the first leg) or (0, None)."""
    th, keep = [], []
    for s in np.arange(z0, z1, BODY_SLICE_M):
        m = np.flatnonzero((H >= s) & (H < s + BODY_SLICE_M))
        if len(m) < 40: continue
        v = X[m] - _centre(X[m]); r = np.hypot(*v.T); outer = r >= OUTER * np.percentile(r, 98)
        th.append(np.degrees(np.arctan2(v[outer, 0], v[outer, 1])) % 360)
    if not th: return 0, None
    # every slice counts the same: an antenna head holds 10-100 times the points of a slice of the body (TWR-002)
    hist = sum(np.histogram(t, bins=360, range=(0, 360))[0] / max(len(t), 1) for t in th); th = np.concatenate(th)
    best = (0, None, 0.0)
    for n in (3, 4):
        step = 360 // n; win = np.arange(-LEG_WINDOW_DEG, LEG_WINDOW_DEG + 1)
        mass = np.array([[hist[(o + k * step + win) % 360].sum() for k in range(n)] for o in range(step)])
        o = int(np.argmax(mass.sum(1))); got = mass[o]
        if got.min() >= LEG_POPULATED * got.sum() and got.sum() > best[2]: best = (n, o, got.sum())
    n, o, _ = best
    if not n: return 0, None
    sel = np.abs((th - o + 180) % 360 - 180) <= LEG_WINDOW_DEG  # the first leg's bearing: circular mean of its window
    return n, float(np.degrees(np.angle(np.exp(1j * np.radians(th[sel])).mean())) % 360)


def _leg_points(X, H, z0, z1, n, b0):
    """Per SLICE_M slice, each leg's position: the outermost points within LEG_SECTOR_DEG of its bearing from the slice's
    centre. Returns heights (S,) and positions (S, n, 2) with NaN where a leg shows no points."""
    zs = np.arange(z0, z1, SLICE_M); pos = np.full((len(zs), n, 2), np.nan)
    for i, s in enumerate(zs):
        m = np.flatnonzero((H >= s) & (H < s + SLICE_M))
        if len(m) < 3 * n: continue
        c = _centre(X[m]); v = X[m] - c; r = np.hypot(*v.T); th = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
        for k in range(n):
            sec = np.abs((th - b0 - k * 360 / n + 180) % 360 - 180) <= LEG_SECTOR_DEG
            if sec.sum() < LEG_MIN_POINTS: continue
            far = sec & (r >= np.percentile(r[sec], LEG_OUTER * 100))
            if far.sum() >= 3: pos[i, k] = np.median(X[m][far], 0)
    return zs + SLICE_M / 2, pos


def _gate(zs, pos, n, tol):
    """Each leg is straight: the line (z -> x, y) most of its slices agree with, within tol (RANSAC, fixed draws); slices
    off it are not that leg (NaN): clutter round the foot, a brace or platform taken for it."""
    out = pos.copy(); rng = np.random.default_rng(7)
    for k in range(n):
        ok = np.flatnonzero(np.isfinite(pos[:, k, 0]))
        if len(ok) < 4: continue
        Z, Y = zs[ok], pos[ok, k]; best = None
        for i, j in rng.integers(0, len(ok), (300, 2)):
            if abs(Z[j] - Z[i]) < 1.0: continue
            sl = (Y[j] - Y[i]) / (Z[j] - Z[i]); inl = np.linalg.norm(Y - (Y[i] + np.outer(Z - Z[i], sl)), axis=1) < tol
            if best is None or inl.sum() > best.sum(): best = inl
        if best is None: continue
        (sx, ix), (sy, iy) = _line(Z[best], Y[best, 0]), _line(Z[best], Y[best, 1])  # refined on the agreeing slices
        far = np.linalg.norm(Y - np.c_[ix + sx * Z, iy + sy * Z], axis=1) >= tol; out[ok[far], k] = np.nan
    return out


def _head_start(X, H, top):
    """Where the head (antenna frame, platforms) starts: the lowest height above half the tower where the outline (98th
    percentile of the distance from the slice's centre) stands HEAD_WIDER_M wider than anywhere in the 3 m below it, for
    at least HEAD_MIN_M. A tower only narrows going up, whatever its taper breaks; only a head widens it. None without."""
    zs, r = [], []
    for s in np.arange(.5, top, BODY_SLICE_M):
        m = (H >= s) & (H < s + BODY_SLICE_M)
        if m.sum() < 20: continue
        v = X[m] - np.median(X[m], 0); zs.append(s + BODY_SLICE_M / 2); r.append(float(np.percentile(np.hypot(*v.T), 98)))  # all points: a head's spread counts
    zs, r = np.array(zs), np.array(r); run = int(round(HEAD_MIN_M / BODY_SLICE_M))
    below = np.array([r[(zs >= h - 3) & (zs < h - .25)].max() if ((zs >= h - 3) & (zs < h - .25)).any() else np.inf for h in zs])
    wide = (r - below > HEAD_WIDER_M) & (zs >= top / 2)
    for i in range(len(zs) - run + 1):
        if wide[i:i + run].all(): return float(zs[i] - BODY_SLICE_M / 2)
    return None


def _recentre(X, H, zs, pos, n, tol=CIRCLE_TOL_M):
    # tol None: no circle fit (noisy clouds), the median of the leg's points
    """The outermost points sit on a leg's outer face (and on braces beside it): each leg is re-centred on all its points,
    those within LEG_NEAR_M of its first, straight line through the slices."""
    out = pos.copy()
    for k in range(n):
        ok = np.isfinite(pos[:, k, 0])
        if ok.sum() < 4: continue
        (sx, ix), (sy, iy) = _line(zs[ok], pos[ok, k, 0]), _line(zs[ok], pos[ok, k, 1])
        for i, h in enumerate(zs):
            if not ok[i]: continue
            m = np.abs(H - h) < SLICE_M / 2; p = np.array([ix + sx * h, iy + sy * h])
            near = m & (np.linalg.norm(X - p, axis=1) < LEG_NEAR_M)
            if near.sum() < 3: continue
            c = circle(X[near], np.random.default_rng(i * n + k), tol=tol, r_min=.015, r_max=LEG_R_MAX_M) if tol and near.sum() >= 20 else None
            if c and c['frac'] >= .3: out[i, k] = c['c']; continue  # the tube's centre; braces meeting it are not
            q = np.median(X[near], 0); close = np.linalg.norm(X[near] - q, axis=1) < LEG_CORE_M  # no circle (noisy): the median of the tube's
            out[i, k] = np.median(X[near][close], 0) if close.sum() >= 3 else q   # core, not of the braces reaching in
    return out


def _breaks(z, w, n):
    """Where the taper changes: the face width against height as one straight line, or as two lines joined at a break
    (a hinge), whichever fits; a break must turn the legs by BREAK_MIN_DEG and remove BREAK_GAIN of the misfit.
    Returns the break heights."""
    ok = np.isfinite(w); z, w = z[ok], w[ok]
    if len(z) < 12: return []
    def fit(A):  # least squares, then again without the worst tenth (a platform or a brace taken for a leg)
        c = np.linalg.lstsq(A, w, rcond=None)[0]; r = np.abs(w - A @ c); keep = r <= np.percentile(r, 90)
        c = np.linalg.lstsq(A[keep], w[keep], rcond=None)[0]; return c, float(np.abs(w - A @ c)[keep].sum())
    _, base = fit(np.c_[np.ones_like(z), z]); best = None
    for zb in np.arange(z[0] + 1.5, z[-1] - 1.5, SLICE_M):
        c, err = fit(np.c_[np.ones_like(z), z, np.maximum(0, z - zb)])
        if best is None or err < best[0]: best = (err, float(zb), c[1], c[1] + c[2])
    if not best: return []
    err, zb, sa, sb = best
    k = 2 * np.sin(np.pi / n)  # face width -> a leg's distance from the axis
    turn = np.degrees(abs(np.arctan(sa / k) - np.arctan(sb / k)))
    return [round(zb, 3)] if turn > BREAK_MIN_DEG and err < (1 - BREAK_GAIN) * base else []


def fit_one(all_points, P, xy, noisy=False):
    """One lattice tower near xy. all_points (with foliage) give the ground; P (foliage removed) the tower."""
    near = np.linalg.norm(all_points[:, :2] - xy, axis=1) < NEAR_M
    if near.sum() < 100: return None
    zn = all_points[near, 2]; low = float(np.percentile(zn, 2)); ground = float(np.median(zn[zn <= low + .15]))
    Q = P[np.linalg.norm(P[:, :2] - xy, axis=1) < SEARCH_M]; z = Q[:, 2] - ground; Q, z = Q[z > .2], z[z > .2]
    if len(Q) < 200: return None
    top = float(np.percentile(z, 99.95)); X = Q[:, :2]
    def failed(why):
        return {'xy': [round(float(xy[0]), 4), round(float(xy[1]), 4)], 'ground_z': round(ground, 4), 'kind': 'unknown', 'status': 'failed',
                'note': f'not a lattice tower: {why}', 'params': {'height': round(top, 3)}, 'geometry': []}
    head_z0 = _head_start(X, z, top); body = (.5, (head_z0 if head_z0 else top) - .3)
    n, b0 = _bearings(X, z, *body)
    if not n: return failed('no three or four legs round its body')
    zs, pos = _leg_points(X, z, .3, body[1], n, b0)  # the legs below the head (its antennas stand where the legs would)
    pos = _gate(zs, pos, n, LEG_GATE_M[noisy])  # cabinets, fences, a hedge round the foot are no leg (TWR-002: up to 4 m)
    pos = _recentre(X, z, zs, pos, n, tol=None if noisy else CIRCLE_TOL_M)  # a photo cloud's noise (2-4 cm) hides a 6 cm tube's round: its median
    inb = (zs >= body[0]) & (zs <= body[1]); full = np.isfinite(pos[:, :, 0]).all(1)
    seen = float(full[inb].mean()) if inb.any() else 0.0  # every leg in the same slice: what the axis (lean) needs
    legs_seen = float(np.isfinite(pos[inb, :, 0]).mean()) if inb.any() else 0.0  # how much of the legs shows: the status
    if legs_seen < FAILED_BELOW: return failed(f'only {legs_seen:.0%} of its legs show')
    w = np.array([np.mean([np.linalg.norm(p[k] - p[(k + 1) % n]) for k in range(n)]) if np.isfinite(p).all() else np.nan for p in pos])
    legs_top = head_z0 or top  # the legs end where the head starts
    breaks = _breaks(zs[inb], w[inb], n); edges = [0.0, *breaks, legs_top]
    lines = []  # per section, per leg: (slope (2,), intercept (2,)): xy = intercept + slope * z
    for s0, s1 in zip(edges[:-1], edges[1:]):
        sec = (zs >= max(s0, body[0] if s0 == 0 else s0)) & (zs <= min(s1, body[1] if s1 == legs_top else s1))
        L = []
        for k in range(n):
            ok = sec & np.isfinite(pos[:, k, 0])
            if ok.sum() < 4: ok = np.isfinite(pos[:, k, 0]) & inb  # too little in this section: the whole body
            (sx, ix), (sy, iy) = _line(zs[ok], pos[ok, k, 0]), _line(zs[ok], pos[ok, k, 1]); L.append((np.array([sx, sy]), np.array([ix, iy])))
        lines.append(L)
    def leg_at(k, h):
        """Leg k's centre at height h (a number, or an array of heights -> (N, 2)): its line in that height's section."""
        h = np.asarray(h, float); i = np.clip(np.searchsorted(edges, h, side='right') - 1, 0, len(lines) - 1)
        sl = np.array([lines[j][k][0] for j in range(len(lines))]); ic = np.array([lines[j][k][1] for j in range(len(lines))])
        return ic[i] + sl[i] * h[..., None]
    cen = np.array([np.mean([leg_at(k, h) for k in range(n)], 0) for h in zs])  # axis: the legs' centroid
    (ax_s, ax_i), (ay_s, ay_i) = _line(zs[inb], cen[inb, 0]), _line(zs[inb], cen[inb, 1]); slope = np.array([ax_s, ay_s]); c0 = np.array([ax_i, ay_i])
    ang = lambda h: np.degrees(np.arctan2(*(leg_at(0, h) - (c0 + slope * h))))
    twist = float((ang(body[1]) - ang(body[0]) + 180) % 360 - 180) * top / (body[1] - body[0])
    width = lambda h: float(np.mean([np.linalg.norm(leg_at(k, h) - leg_at((k + 1) % n, h)) for k in range(n)]))
    rel = lambda p: [round(float(p[0] - c0[0]), 4), round(float(p[1] - c0[1]), 4)]
    lean = float(np.hypot(*slope)) * 1000
    params = {'kind': 'lattice', 'height': round(top, 3), 'legs': n,
              'lean': {'mm_per_m': round(lean, 2), 'direction_deg': round(_bearing(slope), 1), 'uncertain': bool(seen < LEAN_SEEN)},
              'twist_deg': round(twist, 1),
              'leg_lines': [{'bearing': round(float(np.degrees(np.arctan2(*(leg_at(k, 0.0) - c0))) % 360), 1), 'base': rel(leg_at(k, 0.0)), 'top': rel(leg_at(k, legs_top)), 'assumed_m': 0.0}
                            for k in range(n)],
              'sections': [{'z0': round(s0, 3), 'z1': round(s1, 3), 'face_w0': round(width(s0), 3), 'face_w1': round(width(s1), 3)} for s0, s1 in zip(edges[:-1], edges[1:])],
              'panels': _panels(Q, z, leg_at, n, edges[-1]), 'platforms': [], 'head': None, 'equipment': [],
              'coverage': {'legs_seen_pct': round(100 * legs_seen), 'slices_with_all_legs_pct': round(100 * seen)}}
    notes = []
    if seen < LEAN_SEEN: notes.append('lean uncertain')
    if legs_seen < PARTIAL_BELOW: notes.append(f'only {legs_seen:.0%} of its legs show')
    base = c0
    return {'xy': [round(float(base[0]), 4), round(float(base[1]), 4)], 'ground_z': round(ground, 4), 'kind': 'lattice',
            'status': 'partial' if legs_seen < PARTIAL_BELOW else 'ok', 'note': '; '.join(notes) or None, 'params': params,
            'geometry': _members(params, c0, ground, leg_at, edges, n)}


def _face_points(Q, H, leg_at, n, k):
    """Points on face k (legs k and k+1) away from both legs: (share across the face from leg k, height)."""
    a, b = leg_at(k, H), leg_at((k + 1) % n, H); ab = b - a
    f = ((Q[:, :2] - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9)
    d = np.linalg.norm(Q[:, :2] - (a + f[:, None] * ab), axis=1)
    on = (d < FACE_TOL_M) & (f > FACE_EDGE) & (f < 1 - FACE_EDGE)
    return f[on], H[on]


def _panels(Q, H, leg_at, n, legs_top):
    """Bracing panels. On each face, horizontals are 5 cm rows whose points spread across HORIZ_FILL of the width; the
    horizontals of all faces (within 15 cm) bound the panels. Between two of them the braces are read from where the face's
    points lie in the panel's frame (share across f, share up t): X = both diagonals (f = t and f = 1 - t), diagonal = one,
    K = from mid-height of one leg to the corners of the other (f = |2t - 1|, or mirrored)."""
    body = H < legs_top; faces = [_face_points(Q[body], H[body], leg_at, n, k) for k in range(n)]
    rows = []
    for f, h in faces:
        if len(f) < FACE_MIN_POINTS: continue
        b = (h / .05).astype(int)
        for r in np.unique(b):
            if len(np.unique((f[b == r] * 10).astype(int))) >= HORIZ_FILL * 10 * (1 - 2 * FACE_EDGE): rows.append((r + .5) * .05)
    if not rows: return []
    rows = np.sort(rows); hs, grp = [], [rows[0]]
    for r in rows[1:]:
        if r - grp[-1] <= .15: grp.append(r)
        else: hs.append(float(np.median(grp))); grp = [r]
    hs.append(float(np.median(grp)))
    if legs_top - hs[-1] > .5: hs.append(float(legs_top))  # the last panel ends at the legs' top
    out = []
    for z0, z1 in zip(hs[:-1], hs[1:]):
        if z1 - z0 < .5: continue
        votes, seen = [], 0
        for f, h in faces:
            t = (h - z0) / (z1 - z0); m = (t > .12) & (t < .88)
            if m.sum() < FACE_MIN_POINTS: continue
            seen += 1; ff, tt = f[m], t[m]; near = lambda g: float((np.abs(ff - g) < PATTERN_TOL).mean())
            d1, d2, k1, k2 = near(tt), near(1 - tt), near(np.abs(2 * tt - 1)), near(1 - np.abs(2 * tt - 1))
            score = {'X': d1 + d2 if min(d1, d2) >= PATTERN_MIN / 2 else 0, 'diagonal': max(d1, d2) if min(d1, d2) < PATTERN_MIN / 2 else 0, 'K': max(k1, k2)}
            best = max(score, key=score.get); votes.append(best if score[best] >= PATTERN_MIN else 'unknown')
        if not seen: continue
        out.append({'z0': round(z0, 3), 'z1': round(z1, 3), 'pattern': max(set(votes), key=lambda v: (votes.count(v), v != 'unknown')), 'faces_seen': seen, 'assumed': False})
    return out


def _members(params, c0, ground, leg_at, edges, n):
    """CAD members in the cloud's local metres, each naming the params item it draws ('ref'): legs as tubes per section."""
    G = []
    for k in range(n):
        for s0, s1 in zip(edges[:-1], edges[1:]):
            p0, p1 = leg_at(k, s0), leg_at(k, s1)
            G.append({'type': 'frustum', 'ref': f'leg_lines[{k}]', 'p0': [round(float(p0[0]), 4), round(float(p0[1]), 4), round(ground + s0, 4)],
                      'p1': [round(float(p1[0]), 4), round(float(p1[1]), 4), round(ground + s1, 4)], 'r0': .06, 'r1': .06})
    return G
