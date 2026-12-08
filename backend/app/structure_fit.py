"""Parametric CAD models of monopoles fitted to a LiDAR point cloud, for change tracking between surveys.

Worker side only (numpy + scipy, no database): the Railway server has no scipy, so only app/tasks.py imports this.
fit(points, colors, seeds) -> one result per structure, in the cloud's local metres:
    {'xy', 'ground_z', 'kind', 'status', 'note', 'params', 'geometry'}
params are the tracked values (heights above the ground at the base); geometry the members the viewer draws.
The method slices the pole every 10 cm and fits a circle to each slice (RANSAC), then a line through the circle
centres (lean) and through their radii (taper); a shroud is where the outline widens past SHROUD_R for good.
What stands off the shaft is then sorted: ladders (rungs at a steady pitch), RRUs (radio-unit sized, near the head),
collars, cables / pegs and other boxes; cabinets stand on the ground round the poles (fitter monopole-3).
"""
import numpy as np

FITTER_VERSION = 'monopole-4'   # bump whenever results can change: comparisons only use fits of one version

NEAR_M = 6.0                    # ground level from the points within this distance of the base
SLICE_M = 0.10                  # slice height
SEARCH_M = 1.2                  # points this close to the axis belong to the structure
SLICE_MAX_POINTS = 3000         # RANSAC on a subsample of crowded slices (deterministic)
RANSAC_HYPOTHESES = 200
CIRCLE_TOL_M = 0.015            # inlier band around a fitted circle (the LiDAR's noise is ~7 mm)
R_MIN, R_MAX = 0.04, 0.8
USABLE_FRAC, USABLE_COVER, USABLE_OFFSET_M = 0.3, 0.25, 0.08   # a slice that measures the shaft
WELL_SEEN_COVER = 0.6           # ... seen from at least this share of the way around
TAPER_OUTLIER_M = 0.02
NOISE_REF_M = 0.012              # photo-built clouds (noisy=True): surface noise above this widens the tolerances in proportion (k,
                                # see _noise). LiDAR clouds keep them as they are: their spread round a circle (20-27 mm on TWR-001:
                                # many-sided poles, two scan passes) says little about their noise, so it is not measured there
SHROUD_FROM_M, SHROUD_R, SHROUD_MIN_M = 10.0, 0.5, 0.5   # head enclosure: wider than 0.5 m for at least 0.5 m
GREEN_MARGIN = 8                # foliage: green channel above red and blue by more than this
MIN_D_M, MAX_LEAN_MM_M = 0.15, 30.0   # thinner, or leaning more, is not a monopole (a lattice leg, a branch)
FAILED_BELOW, PARTIAL_BELOW, LEAN_SEEN = 0.3, 0.5, 0.7   # shares of the shaft's heights: measured / seen all round
FIND_CELL_M, FIND_MIN_M, FIND_MERGE_M = 0.25, 6.0, 1.5   # finding poles without seeds: tall narrow columns of points
COLLAR_GAP_M = 0.25             # collars closer than this are one band (an equipment ring, not five collars)
HEAD_VOX_M = 0.10               # antennas: height steps when finding a panel's bottom and top
LOBE_INNER_M, LOBE_REACH_M = 0.15, 1.2   # a head's equipment: outside the mast, within this of the axis
LOBE_MIN_SHARE, LOBE_GAP_DEG = 0.08, 50  # a sector holds this share of the head's points; sectors are further apart than this
LOBE_CONTRAST = 0.5             # sectors leave a gap: somewhere round the head under half a sector's points (a shroud does not)
PANEL_STD_M = (0.45, 0.20)      # drawn width and depth of a panel (not measured; see _antennas)
PANEL_MIN_H_M = 0.5
MAST_MAX_R_M = 0.15              # the mast through an open head is thin; wider circles there are the frame's joints
PANEL_OCCUPIED, PANEL_TOP_OCCUPIED = 0.5, 0.2   # a panel: steps with half a typical step's points; upward, a fifth will do
CELL_DEG, CELL_M = 3.0, 0.03    # unrolled surface cells for attachments
OFF_MIN_M, OFF_MAX_M = 0.035, 0.6   # off the fitted surface: more than the noise, less than a neighbouring tree
RUN_MIN_M = 3.0                 # pegs / cable: one bearing over at least this height
COLLAR_COVER = 0.45             # collar: sticks out round at least this share of the circumference
BOX_MIN_CELLS, BOX_MIN_POINTS, BOX_TOUCH_M, BOX_TOUCH_POINTS = 12, 60, 0.08, 20
LADDER_OFF_M = (0.06, 0.40)     # a ladder stands this far off the surface (nearer is the shaft's own second scan pass, striped by
                                # the scan lines like rungs)
LADDER_HALF_M = 0.35            # looked at face-on this far either side of a bearing
LADDER_STEP_DEG = 3.0           # bearings looked from
LADDER_W_M = (0.22, 0.65)       # rail to rail
LADDER_MIN_M = 2.0              # rungs over at least this height (antennas are as wide, but only up in the head)
LADDER_PITCH_M = (0.22, 0.42)   # rung spacing
LADDER_WIN_M = 2.0              # rungs are judged in windows this tall (a ladder may be seen well only in parts)
LADDER_RUNGS = 0.3              # autocorrelation at the pitch, and its lead over half the pitch: a regular rhythm
LADDER_RAIL_GAP_M = 1.0         # rails followed up and down across gaps up to this
LADDER_FILL = (0.25, 0.6)       # share of the width holding points: in most rows (rails), in the fullest tenth (rungs)
LADDER_PITCH_SPREAD_M = 0.04    # the rung pitch is the same all the way up (clamps and scan stripes drift)
RRU_DEEP_M = 0.15               # an RRU's front stands this far off the shaft (its mounting ring and cables do not)
RRU_DIP_M = 0.03                # units touching in a ring: the outline round the pole dips at least this much between them (TWR-001)
RRU_NEAR_HEAD_M = 3.0           # radios hang near their antennas: on the shaft, only this far below the head
RRU_SIDES_M, RRU_H_M = (0.07, 0.55), (0.3, 0.9)   # footprint sides and height of a radio unit (not a cabinet, not a bracket); mounted
                                # face out or edge on (TWR-001's poles A and B: 0.1-0.17 m across, 0.3-0.45 m out)
RRU_MIN_POINTS = 150
RRU_VOX_M = 0.05                # inside a head: clusters of points this close together
CAB_R_M, CAB_Z_M = 10.0, (0.3, 3.5)   # cabinets: within this of a pole, its points between these heights above the pole's ground
CAB_CELL_M = 0.10
CAB_FLAT_M = 0.08               # a cabinet's roof: neighbouring cells' tops within this of each other
CAB_SIDES_M, CAB_H_M = (0.4, 3.2), (0.6, 3.3)   # footprint sides and height (a tree's crown cut at CAB_Z_M is not one)
CAB_FILL = 0.45                 # share of its footprint the flat roof cells cover (they stop short of the edges)
CAB_FREE = 0.35                 # free standing: share of a band 15-45 cm round it that is empty or 0.4 m lower (a trimmed hedge's
                                # flat top carries on at its height; TWR-001: cabinets 0.41-0.61, hedges and shrubs under 0.26)


def _foliage(colors):
    c = colors.astype(int); return (c[:, 1] > c[:, 0] + GREEN_MARGIN) & (c[:, 1] > c[:, 2] + GREEN_MARGIN)


def _kasa(xy):
    """Algebraic least-squares circle: centre, radius."""
    A = np.c_[2 * xy, np.ones(len(xy))]; b = (xy ** 2).sum(1); c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c[:2], float(np.sqrt(max(c[2] + c[:2] @ c[:2], 0.0)))


def circle(xy, rng, tol=CIRCLE_TOL_M, r_min=R_MIN, r_max=R_MAX):
    """RANSAC circle on 2D points -> {'c', 'r', 'frac', 'rms', 'cover'} or None.
    cover = share of 10-degree sectors that hold inliers (how much of the circle was seen)."""
    n = len(xy)
    if n < 20: return None
    if n > SLICE_MAX_POINTS: xy = xy[rng.choice(n, SLICE_MAX_POINTS, replace=False)]; n = SLICE_MAX_POINTS
    t = xy[rng.integers(0, n, (RANSAC_HYPOTHESES, 3))]; a, b, c = t[:, 0], t[:, 1], t[:, 2]
    d = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(d) > 1e-12; d = np.where(ok, d, 1.0); sa, sb, sc = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (sa * (b[:, 1] - c[:, 1]) + sb * (c[:, 1] - a[:, 1]) + sc * (a[:, 1] - b[:, 1])) / d
    uy = (sa * (c[:, 0] - b[:, 0]) + sb * (a[:, 0] - c[:, 0]) + sc * (b[:, 0] - a[:, 0])) / d
    u = np.c_[ux, uy]; r = np.linalg.norm(a - u, axis=1); ok &= (r > r_min) & (r < r_max)
    if not ok.any(): return None
    u, r = u[ok], r[ok]
    score = (np.abs(np.linalg.norm(xy[None, :, :] - u[:, None, :], axis=2) - r[:, None]) < tol).sum(1)
    k = int(np.argmax(score)); cen, rad = u[k], r[k]
    for _ in range(2):  # refine on the inliers
        inl = np.abs(np.linalg.norm(xy - cen, axis=1) - rad) < tol
        if inl.sum() < 10: return None
        cen, rad = _kasa(xy[inl])
    if not r_min < rad < r_max: return None
    inl = np.abs(np.linalg.norm(xy - cen, axis=1) - rad) < tol; res = np.linalg.norm(xy[inl] - cen, axis=1) - rad
    ang = np.arctan2(xy[inl, 1] - cen[1], xy[inl, 0] - cen[0])
    cover = len(np.unique(((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36)) / 36
    return {'c': cen, 'r': float(rad), 'frac': float(inl.mean()), 'rms': float(np.sqrt((res ** 2).mean())), 'cover': float(cover)}


def _line(x, y):
    """Robust straight line y = slope * x + intercept (Theil-Sen)."""
    from scipy.stats import theilslopes
    r = theilslopes(y, x); return float(r[0]), float(r[1])


def _bearing(v):
    """Compass bearing of a horizontal vector: 0 = grid north (+y), 90 = east (+x)."""
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360)


def fit(points, colors, seeds=None, noisy=False):
    """Fit every structure in the cloud. seeds: base positions (local xy) to fit, each reported even when it is not a
    monopole (status 'failed'); None = find them, and keep only what fits (a tree trunk is not reported)."""
    points = np.asarray(points, float); colors = np.asarray(colors)
    keep = ~_foliage(colors); P = points[keep]
    found = seeds is None; out = []
    for xy in (_find(P) if found else seeds):
        r = fit_one(points, P, np.asarray(xy, float), noisy=noisy)
        if r and not (found and r['status'] == 'failed'): out.append(r)
    out = _dedupe(out) if found else out
    bases = [np.asarray(r['xy']) for r in out]
    for i, r in enumerate(out):  # cabinets on the ground round it (one near two poles is the nearer one's)
        if r['status'] == 'failed': continue
        cabs = _cabinets(points, bases[i], r['ground_z'], bases)
        r['params']['cabinets'] = [c for c in cabs if min(range(len(bases)), key=lambda j: np.linalg.norm(bases[i] + c['center'] - bases[j])) == i]
        r['geometry'] += _cabinet_members(r)
    return out


def _dedupe(results):
    """Two columns of one pole can both converge on it: keep the better fit (ok before partial, then more measured slices)."""
    rank = lambda r: (r['status'] != 'ok', -r['params'].get('coverage', {}).get('usable_slices_pct', 0)); out = []
    for r in sorted(results, key=rank):
        if all(np.hypot(r['xy'][0] - q['xy'][0], r['xy'][1] - q['xy'][1]) > FIND_MERGE_M for q in out): out.append(r)
    return sorted(out, key=results.index)


def _merge_bands(bands):
    """Collars closer than COLLAR_GAP_M are one band, sticking out as far as its widest part."""
    out = []
    for b in sorted(bands, key=lambda b: b['z0']):
        if out and b['z0'] - out[-1]['z1'] < COLLAR_GAP_M:
            out[-1] = {'z0': out[-1]['z0'], 'z1': max(out[-1]['z1'], b['z1']), 'projection': max(out[-1]['projection'], b['projection'])}
        else: out.append(dict(b))
    return out


def _find(P):
    """Base positions of pole-like columns: 0.25 m cells holding points over at least FIND_MIN_M of height."""
    from scipy import ndimage
    if len(P) == 0: return []
    k = np.floor(P / FIND_CELL_M).astype(np.int64); k -= k.min(0); n = k.max(0) + 1
    vox = np.unique((k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2]); cells, counts = np.unique(vox // n[2], return_counts=True)
    tall = counts * FIND_CELL_M >= FIND_MIN_M
    if not tall.any(): return []
    img = np.zeros((n[0], n[1]), float); img[cells[tall] // n[1], cells[tall] % n[1]] = counts[tall]
    lab, m = ndimage.label(img > 0, np.ones((3, 3)))
    origin = np.floor(P[:, :2].min(0) / FIND_CELL_M) * FIND_CELL_M; ids = range(1, m + 1)
    pts = [(np.array(c) + .5) * FIND_CELL_M + origin for c in ndimage.center_of_mass(img, lab, ids)]
    weight = ndimage.sum(img, lab, ids); out = []
    for i in np.argsort(-np.asarray(weight)):  # strongest first; weaker columns close to it are the same structure
        if all(np.hypot(*(pts[i] - q)) > FIND_MERGE_M for q in out): out.append(pts[i])
    return out


def _noise(Q, z, zmax):
    """The cloud's surface noise (m): the spread of the points inside circles fitted to a few slices in the middle of the
    pole (as a standard deviation). Inside only: cables, ladders and brackets stand outside the surface."""
    out = []
    for i, h in enumerate(np.linspace(.35, .6, 6) * zmax):
        m = (z >= h) & (z < h + SLICE_M)
        if m.sum() < 50: continue
        g = circle(Q[m, :2], np.random.default_rng(100 + i), tol=.05)
        if not g: continue
        res = g['r'] - np.linalg.norm(Q[m, :2] - g['c'], axis=1); res = res[(res > 0) & (res < .1)]
        if len(res) >= 15: out.append(1.4826 * float(np.median(res)))
    return float(np.median(out)) if out else 0.0


def fit_one(all_points, P, xy, axis=None, k=1.0, noisy=False):
    """One monopole near xy. all_points (with foliage) give the ground; P (foliage removed) the structure.
    Two passes: the first finds the axis from a guess; the second (axis = (c0, slope) of the first) takes the points and
    slices around that axis, so the result does not depend on where the seed was (another survey's photos are elsewhere)."""
    near = np.linalg.norm(all_points[:, :2] - xy, axis=1) < NEAR_M
    if near.sum() < 100: return None
    zn = all_points[near, 2]; low = float(np.percentile(zn, 2))
    ground = float(np.median(zn[zn <= low + .15]))  # the ground layer itself, not its lowest noise
    Q = P[np.linalg.norm(P[:, :2] - xy, axis=1) < SEARCH_M + 1.0]; z = Q[:, 2] - ground
    if len(Q) < 200: return None
    if axis is None:  # first pass: a vertical axis through the middle of the pole, below any head equipment
        zmax = float(np.percentile(z, 99.9)); band = (z > .35 * zmax) & (z < .6 * zmax)
        k = max(1.0, _noise(Q, z, zmax) / NOISE_REF_M) if noisy else 1.0  # tolerances for a photo-built cloud's noise
        g = circle(Q[band, :2], np.random.default_rng(0), tol=.03) if band.sum() >= 20 else None
        ac0, aslope = (g['c'] if g else np.asarray(xy, float)), np.zeros(2)
    else: ac0, aslope = axis
    on_axis = lambda h: ac0 + np.multiply.outer(np.asarray(h, float), aslope)
    keep = np.linalg.norm(Q[:, :2] - on_axis(z), axis=1) < SEARCH_M; Q, z = Q[keep], z[keep]
    dist = np.linalg.norm(Q[:, :2] - on_axis(z), axis=1); ctr = ac0
    top = float(np.percentile(z[dist < 1.0], 99.95)) - (2 * k * NOISE_REF_M if k > 1 else 0.0)  # a noisy cloud's highest points stand out by its noise
    slices = []
    for i, z0 in enumerate(np.arange(0, top, SLICE_M)):
        m = (z >= z0) & (z < z0 + SLICE_M)  # each slice its own random draws: the same slice gives the same circle
        f = circle(Q[m, :2], np.random.default_rng(i), tol=CIRCLE_TOL_M * k) if m.sum() >= 20 else None
        reach = float(np.percentile(dist[m], 90)) if m.sum() >= 20 else 0.0  # how far it sticks out: a shroud, or antennas
        slices.append({'z': float(z0 + SLICE_M / 2), 'n': int(m.sum()), 'reach': reach, **({k: f[k] for k in ('r', 'frac', 'rms', 'cover')} | {'c': f['c']} if f else {})})
    shroud = _shroud(slices, z, dist)
    shaft_top = shroud['z0'] if shroud else top
    antennas, rails, mast_d = _antennas(Q, z, on_axis, shroud['z0'], top) if shroud else ([], [], None)
    head = None
    if len(antennas) >= 2:  # an open head: panels on a mast, not an enclosure
        z_head = round(min(a['z0'] for a in antennas), 3); shaft_top = z_head  # a neck under the panels is the shaft's (a collar)
        head = {'kind': 'antennas', 'z0': z_head, 'z1': round(max(a['z1'] for a in antennas), 3), 'rails': rails, 'mast_d': mast_d}; shroud = None
    elif shroud: head = {'kind': 'shroud', 'z0': shroud['z0'], 'z1': shroud['z1']}; antennas = []
    else: antennas = []
    usable = [s for s in slices if 'r' in s and s['frac'] >= USABLE_FRAC and s['cover'] >= USABLE_COVER
              and np.hypot(*(s['c'] - on_axis(s['z']))) < USABLE_OFFSET_M and s['z'] < shaft_top - .3 and s['z'] > 1.0 and s['r'] < SHROUD_R]
    shaft_slices = [s for s in slices if 1.0 < s['z'] < shaft_top - .3]
    def failed(why):
        return {'xy': [round(float(ctr[0]), 4), round(float(ctr[1]), 4)], 'ground_z': round(ground, 4), 'kind': 'unknown', 'status': 'failed',
                'note': f'not a monopole (lattice not supported yet): {why}', 'params': {'height': round(top, 3)}, 'geometry': []}
    if len(usable) < 5 or len(usable) < FAILED_BELOW * len(shaft_slices): return failed('no round shaft along its height')
    zs = np.array([s['z'] for s in usable]); rs = np.array([s['r'] for s in usable]); cs = np.array([s['c'] for s in usable])
    # lines through the slices (Theil-Sen: the median of pairwise slopes, so one or two slices more or less -- a hedge
    # at the foot, an occluded side -- do not tilt them; least squares did, by 2 cm of base diameter at TWR-001)
    (sx, ix), (sy, iy) = _line(zs, cs[:, 0]), _line(zs, cs[:, 1]); slope, c0 = np.array([sx, sy]), np.array([ix, iy])  # axis: c0 + slope * z
    if axis is None: return fit_one(all_points, P, c0, axis=(c0, slope), k=k)  # again, around the axis just found
    p = np.array(_line(zs, rs)); res = rs - np.polyval(p, zs); res = res[np.abs(res) < TAPER_OUTLIER_M * k]
    d_base, lean = 2 * float(np.polyval(p, 0)), float(np.hypot(*slope)) * 1000
    if d_base < MIN_D_M: return failed(f'its shaft is only {d_base * 1000:.0f} mm across')
    if lean > MAX_LEAN_MM_M: return failed(f'its axis leans {lean:.0f} mm/m')
    ladders, on_ladder = _ladders(Q, z, c0, slope, p, top if head and head['kind'] == 'antennas' else shaft_top, shaft_top, nk=k)  # not into a shroud
    rrus, on_rru = _rrus(Q, z, c0, slope, p, shaft_top, head, antennas, exclude=on_ladder, nk=k)
    collars, boxes, runs = _attachments(Q, z, c0, slope, p, shaft_top, exclude=on_ladder | on_rru, nk=k)
    well = [s for s in usable if s['cover'] >= WELL_SEEN_COVER]
    seen = len(well) / max(len(shaft_slices), 1); notes = []
    if seen < PARTIAL_BELOW: notes.append(f'only {seen:.0%} of its heights were seen from at least {WELL_SEEN_COVER:.0%} of the way round')
    if seen < LEAN_SEEN: notes.append('lean uncertain')
    if k > 1.5: notes.append(f'cloud noise \u00b1{k * NOISE_REF_M * 1000:.0f} mm (photogrammetry): thin parts may be missing')
    params = {'height': round(top, 3),
              'shaft': {'z0': 0.0, 'z1': round(shaft_top, 3), 'd_base': round(d_base, 4),
                        'd_top': round(2 * float(np.polyval(p, shaft_top)), 4), 'rms_mm': round(float(np.sqrt((res ** 2).mean())) * 1000, 1), 'slices': len(usable)},
              'lean': {'mm_per_m': round(lean, 2), 'direction_deg': round(_bearing(slope), 1), 'uncertain': bool(seen < LEAN_SEEN)},
              'shroud': shroud, 'head': head, 'antennas': antennas, 'ladders': ladders, 'rrus': rrus, 'collars': collars, 'attachments': boxes, 'runs': runs,
              'coverage': {'usable_slices_pct': round(100 * len(usable) / max(len(shaft_slices), 1)), 'seen_around_pct': round(100 * seen)}}
    base = c0  # axis at the ground
    return {'xy': [round(float(base[0]), 4), round(float(base[1]), 4)], 'ground_z': round(ground, 4), 'kind': 'monopole',
            'status': 'partial' if seen < PARTIAL_BELOW else 'ok', 'note': '; '.join(notes) or None, 'params': params,
            'geometry': _members(params, c0, slope, ground, p)}


def _members(params, c0, slope, ground, taper):
    """CAD members to draw, in the cloud's local metres. Each names the params item it draws ('ref'), so the viewer can
    colour a member by its change. frustum: shaft / shroud; ring: collar; box: attachment, antenna, RRU (size = across,
    out, up; bearing = the way it faces); polyline: pegs, cable, lightning rod, ladder rails and rungs. Cabinets are added
    by fit() (_cabinet_members), once every pole is known."""
    at = lambda h: [*(c0 + slope * h).round(4).tolist(), round(ground + h, 4)]  # point on the axis, h above the ground
    out_at = lambda h, brg, d: [round(at(h)[0] + d * np.sin(np.radians(brg)), 4), round(at(h)[1] + d * np.cos(np.radians(brg)), 4), round(ground + h, 4)]
    rad = lambda h: float(np.polyval(taper, h)); sh = params['shaft']
    G = [{'type': 'frustum', 'ref': 'shaft', 'p0': at(0.0), 'p1': at(sh['z1']), 'r0': round(sh['d_base'] / 2, 4), 'r1': round(sh['d_top'] / 2, 4)}]
    S = params['shroud']
    if S and S.get('z1'):
        G.append({'type': 'frustum', 'ref': 'shroud', 'p0': at(S['z0']), 'p1': at(S['z1']), 'r0': S['d'] / 2, 'r1': S['d'] / 2})
        if params['height'] > S['z1'] + .15: G.append({'type': 'polyline', 'ref': 'height', 'points': [at(S['z1']), at(params['height'])]})
    Hd = params.get('head')
    if Hd and Hd['kind'] == 'antennas':
        G.append({'type': 'frustum', 'ref': 'head', 'p0': at(Hd['z0']), 'p1': at(params['height']), 'r0': Hd['mast_d'] / 2, 'r1': Hd['mast_d'] / 2})
        backs = {}
        for i, a in enumerate(params['antennas']):
            h = (a['z0'] + a['z1']) / 2; c = out_at(h, a['bearing'], a['distance'])
            G.append({'type': 'box', 'ref': f'antennas[{i}]', 'center': c, 'bearing': a.get('azimuth', a['bearing']), 'size': [a['width'], a['depth'], round(a['z1'] - a['z0'], 3)]})
            backs[i] = (c, a)
        for zr in Hd['rails']:  # round the head through the panel backs
            f = np.radians(a.get('azimuth', a['bearing']))  # the way it faces
            ring = [[round(c[0] - a['depth'] / 2 * np.sin(f), 4), round(c[1] - a['depth'] / 2 * np.cos(f), 4), round(ground + zr, 4)]
                    for c, a in (backs[i] for i in sorted(backs, key=lambda i: params['antennas'][i]['bearing']))]
            G.append({'type': 'polyline', 'ref': 'head', 'points': ring + ring[:1]})
    for i, c in enumerate(params['collars']):
        G.append({'type': 'ring', 'ref': f'collars[{i}]', 'c': at((c['z0'] + c['z1']) / 2), 'axis': [*slope.round(5).tolist(), 1.0],
                  'r': round(rad((c['z0'] + c['z1']) / 2) + c['projection'], 4), 'h': round(max(c['z1'] - c['z0'], .03), 3)})
    for i, b in enumerate(params['attachments']):
        span = (b['bearing1'] - b['bearing0']) % 360; mid = (b['bearing0'] + span / 2) % 360; h = (b['z0'] + b['z1']) / 2; r = rad(h)
        G.append({'type': 'box', 'ref': f'attachments[{i}]', 'center': out_at(h, mid, r + b['depth'] / 2), 'bearing': round(mid, 1),
                  'size': [round(2 * (r + b['depth']) * np.sin(np.radians(min(span, 180)) / 2), 3), round(b['depth'], 3), round(b['z1'] - b['z0'], 3)]})
    for i, u in enumerate(params['runs']):
        G.append({'type': 'polyline', 'ref': f'runs[{i}]', 'points': [out_at(h, u['bearing'], rad(h) + u['offset']) for h in (u['z0'], u['z1'])]})
    top = sh['z1']
    for i, L in enumerate(params.get('ladders', [])):  # two rails and the rungs between them, in the ladder's plane
        b = np.radians(L['bearing']); u, t = np.array([np.sin(b), np.cos(b)]), np.array([np.cos(b), -np.sin(b)])
        on = lambda h, s: [round(at(h)[0] + (rad(min(h, top)) + L['offset']) * u[0] + s * L['width'] / 2 * t[0], 4),
                           round(at(h)[1] + (rad(min(h, top)) + L['offset']) * u[1] + s * L['width'] / 2 * t[1], 4), round(ground + h, 4)]
        steps = sorted({L['z0'], *(float(x) for x in np.arange(L['z0'], L['z1'], 1.0)), min(L['z1'], top), L['z1']})  # bends where the shaft ends
        for s in (-1, 1): G.append({'type': 'polyline', 'ref': f'ladders[{i}]', 'points': [on(h, s) for h in steps]})
        for h in np.arange(L['z0'] + L['rung_pitch'] / 2, L['z1'], L['rung_pitch']): G.append({'type': 'polyline', 'ref': f'ladders[{i}]', 'points': [on(h, -1), on(h, 1)]})
    for i, R in enumerate(params.get('rrus', [])):
        G.append({'type': 'box', 'ref': f'rrus[{i}]', 'center': out_at((R['z0'] + R['z1']) / 2, R['bearing'], R['distance']), 'bearing': R['bearing'],
                  'size': [R['width'], R['depth'], round(R['z1'] - R['z0'], 3)]})
    return G


def _cabinet_members(r):
    """Cabinets as boxes standing on the ground (size = across, out, up; out along the long side)."""
    return [{'type': 'box', 'ref': f'cabinets[{i}]', 'bearing': c['yaw'], 'size': c['size'],
             'center': [round(r['xy'][0] + c['center'][0], 4), round(r['xy'][1] + c['center'][1], 4), round(r['ground_z'] + c['size'][2] / 2, 4)]}
            for i, c in enumerate(r['params'].get('cabinets', []))]


def _rung_windows(zz, xx, z_lo, z_hi):
    """Heights where rungs repeat, read face-on: per 3 cm row, how many 2 cm steps across hold points (a rung fills the
    width, the rails only its edges). In LADDER_WIN_M windows the profile, less its 0.6 m running mean, must correlate with
    itself at a pitch in LADDER_PITCH_M and clearly more than at half that pitch: regular, not merely lumpy.
    Returns [(z0, z1, pitch)] of the windows that have rungs."""
    from scipy import ndimage
    rows, cols = int((z_hi - z_lo) / CELL_M) + 1, int(2 * LADDER_HALF_M / .02) + 1
    occ = np.zeros((rows, cols), bool); occ[((zz - z_lo) / CELL_M).astype(int).clip(0, rows - 1), ((xx + LADDER_HALF_M) / .02).astype(int).clip(0, cols - 1)] = True
    cov = occ.sum(1).astype(float); W = int(LADDER_WIN_M / CELL_M); out = []
    lags = np.arange(int(LADDER_PITCH_M[0] / CELL_M), int(LADDER_PITCH_M[1] / CELL_M) + 1)
    for s0 in range(0, max(rows - W, 0) + 1, W // 4):
        s = cov[s0:s0 + W]; s = s - ndimage.uniform_filter1d(s, int(.6 / CELL_M), mode='nearest'); den = (s ** 2).sum()
        if len(s) < W or den == 0: continue
        ac = np.array([1.0] + [(s[:-L] * s[L:]).sum() / den for L in range(1, lags[-1] + 2)]); i = int(lags[np.argmax(ac[lags])])
        if ac[i] < LADDER_RUNGS or ac[i] - ac[i // 2] < LADDER_RUNGS: continue
        y0, y1, y2 = ac[i - 1], ac[i], ac[i + 1]; frac = .5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 else 0.0  # between lags
        out.append((z_lo + s0 * CELL_M, z_lo + (s0 + W) * CELL_M, (i + frac) * CELL_M))
    return out


def _ladders(Q, z, c0, slope, taper, head_top, shaft_top, nk=1.0):
    """Climbing ladders, looked at face-on from every bearing (LADDER_STEP_DEG apart) over the shaft: within LADDER_HALF_M
    either side and up to LADDER_OFF_M off the surface, rows that fill the width (rungs) repeating every LADDER_PITCH_M
    over at least LADDER_MIN_M of height (_rung_windows). Rail to rail is the width of the rung rows. A ladder also has
    rails in most rows and the same pitch all the way (LADDER_FILL, LADDER_PITCH_SPREAD_M): on TWR-001 the scanner's own
    stripes and the clamps of a cable bundle repeat too, but sparsely and with a drifting pitch; pegs are narrow; a box
    has no rhythm. From the first and last rung the rails are followed down and up (TWR-001's pole C shows rungs only near
    the top, its rails further) and on up through an open head (head_top) along the ladder's own line.
    Returns (ladders, mask of their points)."""
    a = Q[:, :2] - (c0 + np.outer(z, slope)); r_s = np.polyval(taper, np.minimum(z, shaft_top))
    off = np.linalg.norm(a, axis=1) - r_s; mask = np.zeros(len(z), bool)
    lo_off = LADDER_OFF_M[0] * nk  # nearer than this is the shaft's own surface (its noise, a second scan pass)
    base = np.flatnonzero((z > .3) & (z < shaft_top - .05) & (off > lo_off) & (off < LADDER_OFF_M[1]))
    if len(base) < 100: return [], mask
    A, Z, R = a[base], z[base], r_s[base]; frame = lambda b: (np.array([np.sin(np.radians(b)), np.cos(np.radians(b))]), np.array([np.cos(np.radians(b)), -np.sin(np.radians(b))]))
    # a ladder is flat: in front of the shaft, its points stand LADDER_OFF_M out along the bearing at every point across (the
    # shaft's sides curve away, so a wide window looking for rungs does not take in half the pole)
    slab = lambda yy, xx: (np.abs(xx) < LADDER_HALF_M) & (yy - R > lo_off) & (yy - R < LADDER_OFF_M[1])
    cands = []
    for b in np.arange(0, 360, LADDER_STEP_DEG):
        u, t = frame(b); xx = A @ t; m = slab(A @ u, xx)
        if m.sum() < 100: continue
        win = _rung_windows(Z[m], xx[m], .3, shaft_top)
        if win: cands.append((-sum(w1 - w0 for w0, w1, _ in win), float(b), win))
    out, taken = [], []
    for score, b, win in sorted(cands):  # most rungs first; the bearings next to a ladder see it too
        if any(abs((b - q + 180) % 360 - 180) < 40 for q in taken): continue
        b0 = b
        w0, w1 = min(w[0] for w in win), max(w[1] for w in win)
        if w1 - w0 < LADDER_MIN_M + LADDER_WIN_M / 4: continue  # one window could be chance
        for _ in range(3):  # centred between the rails: the fuller rows (rungs) span rail to rail
            u, t = frame(b); xx, yy = A @ t, A @ u; m = slab(yy, xx) & (Z >= w0) & (Z <= w1)
            row = ((Z[m] - w0) / CELL_M).astype(int); cnt = np.bincount(row, minlength=int((w1 - w0) / CELL_M) + 1)
            rung = np.isin(row, np.flatnonzero(cnt > np.percentile(cnt, 75)))
            if rung.sum() < 20: break
            lo, hi = np.percentile(xx[m][rung], [3, 97]); dist = float(np.median(yy[m][rung]))
            b = (b + np.degrees(np.arctan2((lo + hi) / 2, dist))) % 360
        if rung.sum() < 20: continue
        u, t = frame(b); xx, yy = A @ t, A @ u; width = float(hi - lo) - .03
        if not LADDER_W_M[0] <= width <= LADDER_W_M[1] or any(abs((b - q + 180) % 360 - 180) < 40 for q in taken): continue
        # rails in most rows and rungs filling the width: scan-line stripes and clamps on a cable are sparse between their rows
        m = (np.abs(xx) < width / 2 + .03) & (yy - R > lo_off) & (yy - R < LADDER_OFF_M[1]) & (Z >= w0) & (Z <= w1)
        rows, cols = int((w1 - w0) / CELL_M) + 1, int((width + .06) / .02) + 1; occ = np.zeros((rows, cols), bool)
        occ[((Z[m] - w0) / CELL_M).astype(int).clip(0, rows - 1), ((xx[m] + width / 2 + .03) / .02).astype(int).clip(0, cols - 1)] = True
        fill = occ.mean(1); pitches = [p for *_, p in win]
        if np.percentile(fill, 25) < LADDER_FILL[0] or np.percentile(fill, 90) < LADDER_FILL[1] or np.ptp(pitches) > LADDER_PITCH_SPREAD_M: continue
        full = np.flatnonzero(fill >= LADDER_FILL[1]); z0, z1 = w0 + full[0] * CELL_M, w0 + (full[-1] + 1) * CELL_M  # first and last rung
        rail = (np.minimum(np.abs(xx + width / 2), np.abs(xx - width / 2)) < .04) & (np.abs(yy - dist) < .08)
        zr = np.sort(Z[rail])  # rails followed down and up while never LADDER_RAIL_GAP_M without points
        for zv in zr[zr < z0][::-1]:
            if z0 - zv > LADDER_RAIL_GAP_M: break
            z0 = float(zv)
        for zv in zr[zr > z1]:
            if zv - z1 > LADDER_RAIL_GAP_M: break
            z1 = float(zv)
        rails_at = lambda: (np.minimum(np.abs(a @ t + width / 2), np.abs(a @ t - width / 2)) < .04) & (np.abs(a @ u - dist) < .08)
        up = rails_at() & (z > z1) & (z < head_top)
        if z1 >= shaft_top - .3 and up.sum() >= 20:  # on up through an open head, while never 0.5 m without points
            zu = np.sort(z[up]); gaps = np.flatnonzero(np.diff(np.r_[z1, zu]) > .5); stop = gaps[0] if len(gaps) else len(zu)
            if stop: z1 = float(zu[stop - 1])
        m = (np.abs(a @ t) < width / 2 + .05) & (np.abs(a @ u - dist) < .12) & (z >= z0) & (z <= z1) & (off > OFF_MIN_M * nk)
        mask |= m; taken += [b0, b]
        out.append({'bearing': round(float(b), 1), 'z0': round(float(z0), 3), 'z1': round(float(z1), 3), 'width': round(width, 3),
                    'offset': round(dist - float(np.median(r_s[m])), 3), 'rung_pitch': round(float(np.median(pitches)), 3)})
    return sorted(out, key=lambda x: x['bearing']), mask


def _unit(pts_a, z_, b, r_surface=None):
    """Size of one equipment unit seen from the axis at bearing b: across, up, out (from the surface when given, else its
    own front to back) and its centre's distance from the axis."""
    u = np.array([np.sin(np.radians(b)), np.cos(np.radians(b))]); t = np.array([u[1], -u[0]])
    al, ac = pts_a @ u, pts_a @ t; lo, hi = np.percentile(al, [2, 98])
    out = float(np.percentile(np.linalg.norm(pts_a, axis=1) - r_surface, 97)) if r_surface is not None else float(hi - lo)
    dist = float(np.median(r_surface)) + out / 2 if r_surface is not None else float((lo + hi) / 2)
    return {'width': float(np.ptp(np.percentile(ac, [2, 98]))), 'height': float(np.ptp(np.percentile(z_, [1, 99]))), 'depth': out, 'distance': dist}


def _rrus(Q, z, c0, slope, taper, shaft_top, head, antennas, exclude, nk=1.0):
    """Remote radio units, by size (RRU_SIDES_M, RRU_H_M), wherever they hang:
    - on the shaft (TWR-001's pole A has a ring of them under its antennas, pole B two lower down): in the unrolled surface,
      blobs whose front stands RRU_DEEP_M off it. Units touching in a ring are cut where the outline dips between them
      (split). Bigger blobs (a combiner, a cabinet on the pole) stay boxes; a collar never stands out that far.
    - inside an open head, between the mast and the antennas (pole C has one behind each panel): clusters of points that
      are not on a panel.
    Returns (rrus, mask of their points)."""
    from scipy import ndimage
    a = Q[:, :2] - (c0 + np.outer(z, slope)); r_s = np.polyval(taper, np.minimum(z, shaft_top)); d = np.linalg.norm(a, axis=1)
    off = d - r_s; brg = np.degrees(np.arctan2(a[:, 0], a[:, 1])) % 360; mask = np.zeros(len(z), bool); out = []
    sized = lambda s: RRU_SIDES_M[0] <= min(s['width'], s['depth']) and max(s['width'], s['depth']) <= RRU_SIDES_M[1] and RRU_H_M[0] <= s['height'] <= RRU_H_M[1]
    circ = lambda v: float(np.degrees(np.angle(np.exp(1j * np.radians(v)).mean())) % 360)
    sh = (z > max(.3, shaft_top - RRU_NEAR_HEAD_M)) & (z < shaft_top - .05) & (off > OFF_MIN_M * nk) & (off < OFF_MAX_M) & ~exclude
    NA, NZ = int(360 / CELL_DEG), int(shaft_top / CELL_M) + 1
    ia = (brg / CELL_DEG).astype(int) % NA; iz = np.clip((z / CELL_M).astype(int), 0, NZ - 1)
    deep = sh & (off > RRU_DEEP_M); img = np.zeros((NZ, NA), int); np.add.at(img, (iz[deep], ia[deep]), 1); occ = img >= 2
    shift = int(np.argmin(occ.sum(0))); jr = (ia - shift) % NA  # columns counted from an empty bearing: nothing cut at north
    def split(m):
        """A blob too big for one unit: the height band where most of it stands out, then its outline round the pole (how
        far it stands out at each bearing), cut at the dips between units (TWR-001's pole A: a dozen units touching)."""
        dm = m & deep; rows = np.bincount(iz[dm], minlength=NZ); band = rows >= .3 * rows.max()
        lab, _ = ndimage.label(ndimage.binary_closing(band, np.ones(5)) | band); rr = np.flatnonzero(lab == lab[np.argmax(rows)])
        mm = m & (iz >= rr[0]) & (iz <= rr[-1]); cols = np.unique(jr[mm]); prof = np.zeros(NA)
        for c in cols: prof[c] = np.percentile(off[mm & (jr == c)], 90)
        prof = (np.roll(prof, 1) + 2 * prof + np.roll(prof, -1)) / 4; lo, hi = cols.min(), cols.max(); cut = np.zeros(NA, bool)
        for c in range(lo + 1, hi):
            cut[c] = prof[c] <= prof[c - 1] and prof[c] <= prof[c + 1] and min(prof[lo:c].max(), prof[c + 1:hi + 1].max()) - prof[c] >= RRU_DIP_M
        seg, _ = ndimage.label(~cut[lo:hi + 1]); parts = []
        for k in range(1, seg.max() + 1):
            sub = mm & np.isin(jr, np.flatnonzero(seg == k) + lo)
            if (sub & deep).sum() >= 20: zd = z[sub & deep]; parts.append(sub & (z >= np.percentile(zd, 1) - .03) & (z <= np.percentile(zd, 99) + .03))
        return parts
    lab, n = ndimage.label(ndimage.binary_closing(np.roll(occ, -shift, axis=1), np.ones((5, 1))) | np.roll(occ, -shift, axis=1), np.ones((3, 3)))
    claimed = np.zeros(len(z), bool)
    for k in range(1, n + 1):  # blobs that stand out (holes filled up and down only, so neighbours are not joined)
        cl = np.argwhere(lab == k); m = sh & np.isin(jr, np.unique(cl[:, 1])) & (iz >= cl[:, 0].min()) & (iz <= cl[:, 0].max())
        if m.sum() < RRU_MIN_POINTS: continue
        s = _unit(a[m], z[m], circ(brg[m & deep]), r_s[m])
        for sub in [m] if sized(s) else split(m) if max(s['width'], s['depth']) > RRU_SIDES_M[1] or s['height'] > RRU_H_M[1] else []:
            sub = sub & ~claimed
            if sub.sum() < RRU_MIN_POINTS or not (sub & deep).any(): continue
            b = circ(brg[sub & deep]); s = _unit(a[sub], z[sub], b, r_s[sub])
            if not sized(s): continue
            z0, z1 = float(np.percentile(z[sub], 1)), float(np.percentile(z[sub], 99))
            out.append({'bearing': round(b, 1), 'distance': round(s['distance'], 3), 'z0': round(z0, 3), 'z1': round(z1, 3), 'width': round(s['width'], 3), 'depth': round(s['depth'], 3)})
            u = np.array([np.sin(np.radians(b)), np.cos(np.radians(b))]); t = np.array([u[1], -u[0]])  # and its sides, nearer the surface
            unit = sh & (np.abs(a @ t) <= s['width'] / 2 + .05) & (a @ u > 0) & (off <= s['depth'] + .03) & (z >= z0 - .06) & (z <= z1 + .06)
            mask |= unit; claimed |= unit | sub
    if head and head['kind'] == 'antennas' and antennas:
        on_panel = np.zeros(len(z), bool)
        for x in antennas:
            u = np.array([np.sin(np.radians(x['bearing'])), np.cos(np.radians(x['bearing']))]); t = np.array([u[1], -u[0]])
            on_panel |= (np.abs(a @ t) <= x['width'] / 2 + .05) & (np.abs(a @ u - x['distance']) <= x['depth'] / 2 + .03)
        H = (z >= head['z0'] - .1) & (z <= head['z1'] + .1) & (d > head['mast_d'] / 2 + .05) & (d < max(x['distance'] for x in antennas)) & ~on_panel & ~exclude
        if H.sum() >= RRU_MIN_POINTS:
            idx = np.flatnonzero(H); v = np.floor(np.c_[a[idx], z[idx]] / RRU_VOX_M).astype(int); v -= v.min(0)
            grid = np.zeros(v.max(0) + 1, bool); grid[tuple(v.T)] = True; lab, n = ndimage.label(grid, np.ones((3, 3, 3)))
            pl = lab[tuple(v.T)]
            for k in range(1, n + 1):
                m = np.zeros(len(z), bool); m[idx[pl == k]] = True
                if m.sum() < RRU_MIN_POINTS: continue
                b = circ(brg[m]); s = _unit(a[m], z[m], b)
                if not sized(s): continue
                mask |= m; out.append({'bearing': round(b, 1), 'distance': round(s['distance'], 3), 'z0': round(float(np.percentile(z[m], 1)), 3),
                                       'z1': round(float(np.percentile(z[m], 99)), 3), 'width': round(s['width'], 3), 'depth': round(s['depth'], 3)})
    return sorted(out, key=lambda x: (x['z0'] > shaft_top, x['bearing'])), mask


def _min_rect(xy):
    """Smallest rectangle round 2D points (rotating calipers on the convex hull): centre, (short, long) sides, bearing of
    the long side (0-180, compass)."""
    from scipy.spatial import ConvexHull
    h = xy[ConvexHull(xy).vertices] if len(xy) >= 3 else xy; best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        if not e.any(): continue
        u = e / np.linalg.norm(e); v = np.array([-u[1], u[0]]); a, b = xy @ u, xy @ v
        area = np.ptp(a) * np.ptp(b)
        if best is None or area < best[0]: best = (area, u, v, (a.min() + a.max()) / 2, (b.min() + b.max()) / 2, np.ptp(a), np.ptp(b))
    _, u, v, ca, cb, la, lb = best; long_ = u if la >= lb else v
    return ca * u + cb * v, (float(min(la, lb)), float(max(la, lb))), float(np.degrees(np.arctan2(long_[0], long_[1])) % 180)


def _cabinets(points, base, ground, poles):
    """Equipment cabinets standing on the ground near a pole: flat roofs (10 cm cells whose highest points agree within
    CAB_FLAT_M with their neighbours), cabinet sized (CAB_SIDES_M, CAB_H_M), covering most of their footprint (CAB_FILL) and
    free standing (CAB_FREE). Colour is not used: TWR-001's pole C cabinet is green. Positions in metres east / north of the
    base; yaw = compass bearing of the long side (0-180)."""
    from scipy import ndimage
    d = points[:, :2] - base; h = points[:, 2] - ground
    sel = (np.abs(d).max(1) < CAB_R_M) & (h > CAB_Z_M[0]) & (h < CAB_Z_M[1])
    for q in poles: sel &= np.linalg.norm(points[:, :2] - q, axis=1) > 1.0
    if sel.sum() < 100: return []
    N = int(2 * CAB_R_M / CAB_CELL_M); px = ((d[sel] + CAB_R_M) / CAB_CELL_M).astype(int).clip(0, N - 1)
    top = np.full((N, N), -1.0); np.maximum.at(top, (px[:, 0], px[:, 1]), h[sel]); occ = top > 0
    rough = ndimage.maximum_filter(np.where(occ, top, -9), 3) - ndimage.minimum_filter(np.where(occ, top, 9), 3)
    lab, n = ndimage.label(occ & (rough < CAB_FLAT_M) & (top > CAB_H_M[0]))
    centres = (np.indices((N, N)).reshape(2, -1).T + .5) * CAB_CELL_M - CAB_R_M; tops = top.reshape(-1); out = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < 12: continue
        xy = (cells + .5) * CAB_CELL_M - CAB_R_M; c, (w, l), yaw = _min_rect(xy); z = float(np.percentile(top[lab == k], 95))
        fill = len(cells) * CAB_CELL_M ** 2 / max(w * l, 1e-6)
        L = np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]); W = np.array([L[1], -L[0]]); r = d[sel] - c
        body = (np.abs(r @ W) <= w / 2 + .25) & (np.abs(r @ L) <= l / 2 + .25) & (h[sel] > z / 2) & (h[sel] < z + .1)
        if body.sum() >= 20: c, (w, l), yaw = _min_rect(d[sel][body])  # its walls give the footprint (the flat cells stop short of the edges)
        if not (CAB_SIDES_M[0] <= w and l <= CAB_SIDES_M[1] and CAB_H_M[0] < z < CAB_H_M[1] and fill >= CAB_FILL): continue
        L = np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]); W = np.array([L[1], -L[0]]); r = centres - c
        a, b = np.abs(r @ W), np.abs(r @ L)  # the band round it
        ring = (a <= w / 2 + .45) & (b <= l / 2 + .45) & ~((a <= w / 2 + .15) & (b <= l / 2 + .15))
        if not ring.any() or (tops[ring] < z - .4).mean() < CAB_FREE: continue
        out.append({'center': [round(float(c[0]), 3), round(float(c[1]), 3)], 'size': [round(w, 3), round(l, 3), round(z, 3)], 'yaw': round(yaw, 1)})
    return sorted(out, key=lambda x: np.hypot(*x['center']))


def _attachments(Q, z, c0, slope, taper, shaft_top, exclude=None, nk=1.0):
    """What sticks out of the shaft, read from the unrolled surface (bearing x height cells, foliage already removed):
    vertical runs (climbing pegs: regular gaps; cables: continuous), collars (all the way round) and the rest as boxes
    that touch the surface (a blob floating away from it is a branch, not equipment). exclude: points already explained
    (a ladder's)."""
    from scipy import ndimage
    a = Q[:, :2] - (c0 + np.outer(z, slope)); off = np.linalg.norm(a, axis=1) - np.polyval(taper, z)
    brg = np.degrees(np.arctan2(a[:, 0], a[:, 1])) % 360
    on = (z > .3) & (z < shaft_top - .05) & (off > OFF_MIN_M * nk) & (off < OFF_MAX_M)  # nk: the cloud's noise factor (fit_one's k)
    if exclude is not None: on &= ~exclude
    NA, NZ = int(360 / CELL_DEG), int(shaft_top / CELL_M) + 1
    ia = (brg / CELL_DEG).astype(int) % NA; iz = np.clip((z / CELL_M).astype(int), 0, NZ - 1)
    def cells(mask):
        img = np.zeros((NZ, NA), int); np.add.at(img, (iz[mask], ia[mask]), 1); return img >= 2
    occ = cells(on); taken = np.zeros(len(z), bool)  # points claimed by a run or a collar: their own points, so a cable
    # crossing a box does not cut the box in two
    # collars: heights where the surface sticks out all the way round
    cover = occ.mean(1); lab, n = ndimage.label(ndimage.binary_closing(cover >= COLLAR_COVER, np.ones(3)) & (cover > 0)); collars = []
    for k in range(1, n + 1):
        rows = np.flatnonzero(lab == k); m = on & (iz >= rows[0]) & (iz <= rows[-1]); proj = float(np.percentile(off[m], 90))
        taken |= on & (iz >= rows[0] - 3) & (iz <= rows[-1] + 3) & (off <= proj + .03)  # and its edges
        collars.append({'z0': round(float(np.percentile(z[m], 1)), 3), 'z1': round(float(np.percentile(z[m], 99)), 3), 'projection': round(proj, 3)})
    collars = _merge_bands(collars)
    # vertical runs: one bearing (+-1 cell), spanning >= RUN_MIN_M once gaps up to 0.75 m are bridged
    col = ndimage.maximum_filter1d(cells(on & ~taken).astype(np.uint8), 3, axis=1, mode='wrap').astype(bool); spans = []
    for j in range(NA):
        lab, n = ndimage.label(ndimage.binary_closing(col[:, j], np.ones(int(.75 / CELL_M))) | col[:, j])
        for k in range(1, n + 1):
            rows = np.flatnonzero(lab == k)
            if (rows[-1] - rows[0]) * CELL_M >= RUN_MIN_M: spans.append((j, rows[0], rows[-1]))
    groups = []
    for j, r0, r1 in sorted(spans):
        if groups and j - groups[-1]['j1'] <= 2: g = groups[-1]; g['j1'] = j; g['r0'] = min(g['r0'], r0); g['r1'] = max(g['r1'], r1)
        else: groups.append({'j0': j, 'j1': j, 'r0': r0, 'r1': r1})
    if len(groups) > 1 and groups[0]['j0'] == 0 and groups[-1]['j1'] == NA - 1:  # one run across north
        g = groups.pop(); groups[0].update(j0=g['j0'] - NA, r0=min(g['r0'], groups[0]['r0']), r1=max(g['r1'], groups[0]['r1']))
    runs = []
    for g in groups:
        cols = np.arange(g['j0'] - 1, g['j1'] + 2) % NA; m = on & ~taken & np.isin(ia, cols) & (iz >= g['r0']) & (iz <= g['r1'])
        if m.sum() < 30: continue
        m &= off <= np.percentile(off[m], 90) + .03; taken |= m  # not what sticks out further at its bearing (a box)
        filled = np.bincount(iz[m] - g['r0'], minlength=g['r1'] - g['r0'] + 1) > 0
        starts = np.flatnonzero(np.diff(np.r_[0, filled.astype(int)]) == 1); gaps = np.diff(starts) * CELL_M
        pegs = len(starts) >= 5 and filled.mean() < .6 and gaps.std() < .35 * gaps.mean()
        b = np.degrees(np.angle(np.exp(1j * np.radians(brg[m])).mean())) % 360
        runs.append({'kind': 'pegs' if pegs else 'cable', 'bearing': round(float(b), 1), 'z0': round(float(z[m].min()), 3),
                     'z1': round(float(z[m].max()), 3), 'offset': round(float(np.median(off[m])), 3), **({'spacing': round(float(np.median(gaps)), 3)} if pegs else {})})
    # boxes: the rest, unrolled from the emptiest bearing so nothing is cut in two at north
    left = on & ~taken; rest = cells(left); shift = int(np.argmin(rest.sum(0))); R = np.roll(rest, -shift, axis=1)
    lab, n = ndimage.label(ndimage.binary_closing(R, np.ones((5, 3))) | R)
    boxes = []; cell_of = (iz * NA + (ia - shift) % NA)
    for k in range(1, n + 1):
        cl = np.argwhere(lab == k)
        if len(cl) < BOX_MIN_CELLS: continue
        m = left & np.isin(cell_of, cl[:, 0] * NA + cl[:, 1])
        if m.sum() < BOX_MIN_POINTS or (off[m] < BOX_TOUCH_M * nk).sum() < BOX_TOUCH_POINTS: continue
        j0, j1 = cl[:, 1].min(), cl[:, 1].max() + 1
        boxes.append({'kind': 'box', 'z0': round(float(np.percentile(z[m], 1)), 3), 'z1': round(float(np.percentile(z[m], 99)), 3),
                      'bearing0': round(float(((j0 + shift) * CELL_DEG) % 360), 1), 'bearing1': round(float(((j1 + shift) * CELL_DEG) % 360), 1),
                      'depth': round(float(np.percentile(off[m], 95)), 3), 'points': int(m.sum())})
    return collars, boxes, runs


def _antennas(Q, z, on_axis, z0, top):
    """Sector antennas on an open head, by position: the head's points around the mast form one lobe per sector (peaks of
    their bearings, as app/registration.py boxes them). Each lobe's bearing, distance from the axis and bottom/top are
    measured; which way a real panel faces is not (in the scans its outline, the mounting pipe behind it and two scan
    passes blur together), so a panel is drawn at a standard size facing straight out ('facing': 'assumed_radial').
    A closed shroud spreads its points evenly round the axis: no lobes. Returns (antennas, rail heights, mast diameter)."""
    H = (z >= z0 - .3) & (z <= top + .05); a_all = Q[H, :2] - on_axis(z[H]); zh_all = z[H]; d_all = np.linalg.norm(a_all, axis=1)
    out = (d_all > LOBE_INNER_M) & (d_all < LOBE_REACH_M); a, zh, d = a_all[out], zh_all[out], d_all[out]
    mid = (zh >= z0 + .4) & (zh <= top - .3)
    if mid.sum() < 200: return [], [], None
    brg = np.degrees(np.arctan2(a[:, 0], a[:, 1])) % 360
    h = np.histogram(brg[mid], bins=36, range=(0, 360))[0].astype(float); h = (np.roll(h, 1) + 2 * h + np.roll(h, -1)) / 4
    peaks = []
    for i in np.argsort(-h):
        if h[i] < LOBE_MIN_SHARE * mid.sum() / 3 or h[i] < h[(i - 1) % 36] or h[i] < h[(i + 1) % 36]: continue
        if h.min() > LOBE_CONTRAST * h[i]: continue  # no gap anywhere round the head: an enclosure, not sectors
        if all(min(abs(i - j), 36 - abs(i - j)) * 10 >= LOBE_GAP_DEG for j in peaks): peaks.append(i)
    found = []; on_panel = np.zeros(len(a), bool)
    if peaks:
        centres = np.array(peaks) * 10 + 5.0; gap = np.abs((brg[:, None] - centres[None, :] + 180) % 360 - 180)
        lobe = np.where(gap.min(1) <= LOBE_GAP_DEG / 2 + 15, gap.argmin(1), -1)
        for k in range(len(peaks)):
            m = mid & (lobe == k)
            if m.sum() < 100: continue
            b = float(np.degrees(np.angle(np.exp(1j * np.radians(brg[m])).mean())) % 360); dist = float(np.median(d[m]))
            for _ in range(6):  # re-centred on the panel's own footprint, with room to spare
                u = np.array([np.sin(np.radians(b)), np.cos(np.radians(b))]); along = a @ u
                inside = (along > 0) & (np.abs(a @ np.array([u[1], -u[0]])) <= PANEL_STD_M[0] / 2 + .12) & (np.abs(along - dist) <= PANEL_STD_M[1] / 2 + .08)  # not the lobe window: its peak can sit on one side wall
                if (inside & mid).sum() < 50: break
                b = float(np.degrees(np.angle(np.exp(1j * np.radians(brg[inside & mid])).mean())) % 360)
                dist = float(np.percentile(along[inside & mid], 98)) - PANEL_STD_M[1] / 2  # from its front face (rails and pipes sit behind)
            if inside.sum() < 100: continue
            z_lo, z_hi = _panel_heights(zh[inside])
            if z_hi - z_lo < PANEL_MIN_H_M: continue
            on_panel |= inside
            found.append({'bearing': round(b, 1), 'distance': round(dist, 3), 'z0': round(z_lo, 3), 'z1': round(z_hi, 3),
                          'width': PANEL_STD_M[0], 'depth': PANEL_STD_M[1], 'facing': 'assumed_radial'})
    found.sort(key=lambda x: x['bearing'])
    if found:  # the mast inside the head, measured between the panels' bottom and top (not the shaft top under them)
        lo, hi = min(x['z0'] for x in found), max(x['z1'] for x in found); core = d_all < MAST_MAX_R_M + .05
        fits = [circle(a_all[core & (zh_all >= h_) & (zh_all < h_ + SLICE_M)], np.random.default_rng(int(h_ * 10)), r_max=MAST_MAX_R_M)
                for h_ in np.arange(lo, hi, SLICE_M) if (core & (zh_all >= h_) & (zh_all < h_ + SLICE_M)).sum() >= 20]
        rm = [f['r'] for f in fits if f and f['cover'] >= .5]; r_mast = float(np.median(rm)) if rm else .1
    else: r_mast = .1
    rails = []
    if len(found) >= 2:  # mounting rails: thin horizontal bands of the points between the panels
        from scipy import ndimage
        lo, hi = min(x['z0'] for x in found) + .05, max(x['z1'] for x in found)  # not the top of the shaft below the head
        zr = zh[~on_panel & (d > r_mast + .06)]; bins = np.arange(lo, hi, .05); hist, _ = np.histogram(zr, bins)
        peak = (hist >= 30) & (hist > 3 * np.median(hist))  # against the background at all heights (often nothing but rails)
        lab, n = ndimage.label(peak)
        for i in range(1, n + 1):
            j = np.flatnonzero(lab == i); m_ = bins[j] + .025; rails.append(round(float((m_ * hist[j]).sum() / hist[j].sum()), 3))
    return found, rails, round(2 * r_mast, 3)


def _panel_heights(z):
    """A panel's bottom and top from the points in its footprint: the longest run of 10 cm steps holding at least
    PANEL_OCCUPIED of a typical step's points (a neck or bracket under it holds far fewer), then carried up while the
    steps hold at least PANEL_TOP_OCCUPIED (a scanner below sees the top of a panel more thinly, not less of it)."""
    from scipy import ndimage
    step = ((z - z.min()) / HEAD_VOX_M).astype(int); cnt = np.bincount(step); ref = np.percentile(cnt[cnt > 0], 60)
    close = lambda ok: ndimage.binary_closing(np.r_[False, ok, False], np.ones(3))[1:-1] | ok  # a 10-20 cm gap does not end it
    ok = close(cnt >= PANEL_OCCUPIED * ref); best, run = (0, 0), 0
    for k in range(len(cnt)):
        run = run + 1 if ok[k] else 0
        if run and run > best[1] - best[0]: best = (k - run + 1, k + 1)
    up = close(cnt >= PANEL_TOP_OCCUPIED * ref); top = best[1]
    while top < len(cnt) and up[top]: top += 1
    sel = z[(step >= best[0]) & (step < top)]
    return float(np.percentile(sel, .5)), float(np.percentile(sel, 99.5))


def _shroud(slices, z, dist):
    """Head enclosure: the highest stretch where the outline is wider than SHROUD_R (above SHROUD_FROM_M), at least
    SHROUD_MIN_M tall. A widening lower down with a narrow stretch above it (a neck or flange, like pole A's at
    TWR-001) is not the shroud; a thin lightning rod on top does not hide it."""
    wide = np.array([s['z'] > SHROUD_FROM_M and max(s.get('r', 0), s['reach']) > SHROUD_R for s in slices])
    if len(wide) >= 3:  # one narrow or empty slice inside the head does not break it
        wide = wide | (np.r_[False, wide[:-1]] & np.r_[wide[1:], False])
    hits = np.flatnonzero(wide)
    if not len(hits): return None
    i = hits[-1]
    while i > 0 and wide[i - 1]: i -= 1
    if (hits[-1] - i + 1) * SLICE_M < SHROUD_MIN_M: return None
    z0 = slices[i]['z'] - SLICE_M / 2
    rs = [t['r'] for t in slices[i:] if t.get('r', 0) > SHROUD_R] or [t['reach'] for t in slices[i:] if t['reach'] > SHROUD_R]
    body = (z >= z0) & (dist > .3) & (dist < 1.0)  # dist: from the axis
    return {'z0': round(z0, 3), 'z1': round(float(np.percentile(z[body], 99.5)), 3) if body.sum() > 20 else None,
            'd': round(2 * float(np.median(rs)), 3)}
