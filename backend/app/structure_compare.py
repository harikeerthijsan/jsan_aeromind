"""What changed on a structure between two surveys: compares two fits' params (app/structure_fit.py) of one fitter version.

Pure Python (the Railway server runs it). A difference only counts when it is larger than the measurement itself could
explain (THRESHOLDS); a value either survey marks uncertain is 'not_comparable', never 'changed'. Each change names the
member to colour in the 3D Twin: 'ref' in the current fit, 'previous_ref' in the previous one (a removed part).
"""

THRESHOLDS = {  # TWR-001, same survey, seed moved 40 cm: height +-1 mm, diameter +-11 mm, lean +-0.5 mm/m, direction +-6 deg
    'height': 0.05,            # m
    'diameter': 0.020,         # m, shaft base / top: ~2x the repeatability on TWR-001 (base diameter is extrapolated through vegetation)
    'lean': 1.5,               # mm/m
    'lean_direction': 20.0,    # degrees, only while both leans exceed LEAN_HAS_DIRECTION
    'shroud_z': 0.10,          # m, shroud bottom / top
    'shroud_d': 0.03,          # m
    'collar_z': 0.15,          # m, a collar this close in height is the same collar
    'bearing': 20.0,           # degrees, an attachment / run this close round the pole is the same one
    'antenna_match': 15.0,     # degrees round the pole: an antenna within this of a previous one is the same antenna
    'antenna_bearing': 5.0,    # degrees round the pole: moved (its facing is not measured, see app/structure_fit.py)
    'antenna_z': 0.15,         # m: moved up or down
    'ladder_match': 20.0,      # degrees round the pole: the same ladder
    'ladder_z': 0.30,          # m: its bottom or top moved
    'rru_match': 15.0,         # degrees round the pole, and RRU_MATCH_Z in height: the same RRU
    'rru_match_z': 0.30,       # m
    'rru_bearing': 5.0,        # degrees: moved round the pole
    'rru_z': 0.15,             # m: moved up or down
    'cabinet_match': 0.75,     # m between centres: the same cabinet
    'cabinet_move': 0.30,      # m: moved
    'cabinet_side': 0.15,      # m: a side or its height changed (replaced by another model)
    'face_width': 0.03,        # m: a lattice tower's face, at its base, its taper breaks (matched within FACE_AT_M) and its top
    'platform_z': 0.30,        # m: the same platform
    'equipment_match': 15.0,   # degrees round the axis, and EQUIPMENT_MATCH_Z in height: the same equipment
    'equipment_match_z': 0.30,
    'equipment_bearing': 5.0,  # degrees: moved round the tower
    'equipment_z': 0.15,       # m: moved up or down
    'panel_z': 0.30,           # m: the same bracing panel
}
FACE_AT_M = 0.5
LEAN_HAS_DIRECTION = 2.0       # mm/m: a smaller lean has no meaningful direction


def _angle(a, b):
    """Signed difference b - a in degrees, -180..180."""
    return (b - a + 180) % 360 - 180


def _change(item, kind, ref=None, previous=None, current=None, unit=None, threshold=None, previous_ref=None):
    c = {'item': item, 'kind': kind, 'ref': ref, 'previous': previous, 'current': current, 'delta': None, 'unit': unit, 'threshold': threshold}
    if kind == 'changed': c['delta'] = round(_angle(previous, current), 3) if unit == 'deg' else round(current - previous, 4)
    if previous_ref: c['previous_ref'] = previous_ref
    return c


def _scalar(out, item, ref, prev, cur, limit, unit='m'):
    if prev is not None and cur is not None and abs(_angle(prev, cur) if unit == 'deg' else cur - prev) > limit:
        out.append(_change(item, 'changed', ref, prev, cur, unit, limit))


def _mid(b):
    span = (b['bearing1'] - b['bearing0']) % 360; return (b['bearing0'] + span / 2) % 360


def _pair(prev, cur, same):
    """One-to-one matching (best first) of two lists under a same(p, c) -> score | None rule; returns matched index pairs."""
    pairs = sorted((s, i, j) for i, p in enumerate(prev) for j, c in enumerate(cur) if (s := same(p, c)) is not None)
    used_p, used_c, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_c: used_p.add(i); used_c.add(j); out.append((i, j))
    return out


def _parts(out, item, key, prev, cur, same):
    """Parts listed in both surveys: matched ones are the same part; the rest were added or removed."""
    prev, cur = prev or [], cur or []; matched = _pair(prev, cur, same)
    for j in sorted(set(range(len(cur))) - {j for _, j in matched}):
        out.append(_change(item, 'added', f'{key}[{j}]', None, cur[j]))
    for i in sorted(set(range(len(prev))) - {i for i, _ in matched}):
        out.append(_change(item, 'removed', None, prev[i], None, previous_ref=f'{key}[{i}]'))


def compare(prev, cur):
    """Changes from the previous fit's params to the current one's."""
    T = THRESHOLDS; out = []
    top_ref = 'shroud' if cur.get('shroud') else 'head' if cur.get('head') else 'shaft'
    _scalar(out, 'height', top_ref, prev.get('height'), cur.get('height'), T['height'])
    ps, cs = prev.get('shaft') or {}, cur.get('shaft') or {}
    for k in ('d_base', 'd_top'): _scalar(out, f'shaft.{k}', 'shaft', ps.get(k), cs.get(k), T['diameter'])
    pl, cl = prev.get('lean') or {}, cur.get('lean') or {}
    if pl and cl:
        if pl.get('uncertain') or cl.get('uncertain'): out.append(_change('lean', 'not_comparable', 'shaft'))
        else:
            _scalar(out, 'lean.mm_per_m', 'shaft', pl['mm_per_m'], cl['mm_per_m'], T['lean'], 'mm/m')
            if min(pl['mm_per_m'], cl['mm_per_m']) > LEAN_HAS_DIRECTION:
                _scalar(out, 'lean.direction_deg', 'shaft', pl['direction_deg'], cl['direction_deg'], T['lean_direction'], 'deg')
    pS, cS = prev.get('shroud'), cur.get('shroud')
    if pS and not cS: out.append(_change('shroud', 'removed', None, pS, None, previous_ref='shroud'))
    elif cS and not pS: out.append(_change('shroud', 'added', 'shroud', None, cS))
    elif pS and cS:
        for k in ('z0', 'z1'): _scalar(out, f'shroud.{k}', 'shroud', pS.get(k), cS.get(k), T['shroud_z'])
        _scalar(out, 'shroud.d', 'shroud', pS.get('d'), cS.get('d'), T['shroud_d'])
    _parts(out, 'collar', 'collars', prev.get('collars'), cur.get('collars'),
           lambda p, c: abs(p['z0'] - c['z0']) if abs(p['z0'] - c['z0']) <= T['collar_z'] else None)
    overlap = lambda p, c: min(p['z1'], c['z1']) - max(p['z0'], c['z0'])
    _parts(out, 'attachment', 'attachments', prev.get('attachments'), cur.get('attachments'),
           lambda p, c: abs(_angle(_mid(p), _mid(c))) if overlap(p, c) > 0 and abs(_angle(_mid(p), _mid(c))) <= T['bearing'] else None)
    _parts(out, 'run', 'runs', prev.get('runs'), cur.get('runs'),
           lambda p, c: abs(_angle(p['bearing'], c['bearing'])) if overlap(p, c) > 0 and abs(_angle(p['bearing'], c['bearing'])) <= T['bearing'] else None)
    _antennas(out, prev.get('antennas') or [], cur.get('antennas') or [])
    _ladders_rrus_cabinets(out, prev, cur)
    if cur.get('kind') == 'lattice': _lattice(out, prev, cur)
    return out


def _matched(out, item, key, prev, cur, same, each):
    """Parts matched one-to-one by same(p, c) -> score | None: each(p, c, ref) reports what changed on a matched pair; the rest
    were added or removed."""
    matched = _pair(prev, cur, same)
    for i, j in matched: each(prev[i], cur[j], f'{key}[{j}]')
    for j in sorted(set(range(len(cur))) - {j for _, j in matched}): out.append(_change(item, 'added', f'{key}[{j}]', None, cur[j]))
    for i in sorted(set(range(len(prev))) - {i for i, _ in matched}): out.append(_change(item, 'removed', None, prev[i], None, previous_ref=f'{key}[{i}]'))


def _ladders_rrus_cabinets(out, prev, cur):
    """Ladders by bearing; RRUs by bearing and height; cabinets by position (metres east / north of the pole)."""
    T = THRESHOLDS; brg = lambda p, c: abs(_angle(p['bearing'], c['bearing']))
    def ladder(p, c, ref):
        for k in ('z0', 'z1'): _scalar(out, f'ladder.{k}', ref, p[k], c[k], T['ladder_z'])
    _matched(out, 'ladder', 'ladders', prev.get('ladders') or [], cur.get('ladders') or [], lambda p, c: brg(p, c) if brg(p, c) <= T['ladder_match'] else None, ladder)
    def rru(p, c, ref):
        _scalar(out, 'rru.bearing', ref, p['bearing'], c['bearing'], T['rru_bearing'], 'deg')
        for k in ('z0', 'z1'): _scalar(out, f'rru.{k}', ref, p[k], c[k], T['rru_z'])
    mid = lambda x: (x['z0'] + x['z1']) / 2
    _matched(out, 'rru', 'rrus', prev.get('rrus') or [], cur.get('rrus') or [],
             lambda p, c: brg(p, c) if brg(p, c) <= T['rru_match'] and abs(mid(p) - mid(c)) <= T['rru_match_z'] else None, rru)
    dist = lambda p, c: ((p['center'][0] - c['center'][0]) ** 2 + (p['center'][1] - c['center'][1]) ** 2) ** .5
    def cabinet(p, c, ref):
        if dist(p, c) > T['cabinet_move']:
            ch = _change('cabinet.center', 'moved', ref, p['center'], c['center'], 'm', T['cabinet_move'])  # positions: the delta is the distance
            ch.update(kind='changed', delta=round(dist(p, c), 3)); out.append(ch)
        for k, name in enumerate(('width', 'length', 'height')): _scalar(out, f'cabinet.{name}', ref, p['size'][k], c['size'][k], T['cabinet_side'])
    _matched(out, 'cabinet', 'cabinets', prev.get('cabinets') or [], cur.get('cabinets') or [], lambda p, c: dist(p, c) if dist(p, c) <= T['cabinet_match'] else None, cabinet)


def _antennas(out, prev, cur):
    """Antennas matched by where they sit round the pole (and overlapping heights): moved ones changed, the rest added or removed."""
    T = THRESHOLDS; overlap = lambda p, c: min(p['z1'], c['z1']) - max(p['z0'], c['z0'])
    matched = _pair(prev, cur, lambda p, c: abs(_angle(p['bearing'], c['bearing'])) if overlap(p, c) > 0 and abs(_angle(p['bearing'], c['bearing'])) <= T['antenna_match'] else None)
    for i, j in matched:
        ref = f'antennas[{j}]'
        _scalar(out, 'antenna.bearing', ref, prev[i]['bearing'], cur[j]['bearing'], T['antenna_bearing'], 'deg')
        for k in ('z0', 'z1'): _scalar(out, f'antenna.{k}', ref, prev[i][k], cur[j][k], T['antenna_z'])
    for j in sorted(set(range(len(cur))) - {j for _, j in matched}): out.append(_change('antenna', 'added', f'antennas[{j}]', None, cur[j]))
    for i in sorted(set(range(len(prev))) - {i for i, _ in matched}): out.append(_change('antenna', 'removed', None, prev[i], None, previous_ref=f'antennas[{i}]'))


def _lattice(out, prev, cur):
    """A lattice tower: face widths at its base, taper breaks and top; platforms by height; equipment by bearing and height;
    a bracing pattern measured in both surveys that differs is a 'check' (listed, not counted: patterns are read from
    points, a hidden diagonal can change the reading). Assumed panels are never compared."""
    T = THRESHOLDS
    def widths(p):
        S = p.get('sections') or []
        return [(S[0]['z0'], S[0]['face_w0'])] + [(x['z1'], x['face_w1']) for x in S] if S else []
    pw, cw = widths(prev), widths(cur)
    for z, w in cw:
        m = [v for zz, v in pw if abs(zz - z) <= FACE_AT_M]
        if m and abs(w - m[0]) > T['face_width']: c = _change('face_width', 'changed', 'leg_lines[0]', m[0], w, 'm', T['face_width']); c['at_m'] = z; out.append(c)
    _matched(out, 'platform', 'platforms', prev.get('platforms') or [], cur.get('platforms') or [],
             lambda p, c: abs(p['z'] - c['z']) if abs(p['z'] - c['z']) <= T['platform_z'] else None, lambda p, c, ref: None)
    brg = lambda p, c: abs(_angle(p['bearing'], c['bearing'])); mid = lambda x: (x['z0'] + x['z1']) / 2
    def equip(p, c, ref):
        _scalar(out, 'equipment.bearing', ref, p['bearing'], c['bearing'], T['equipment_bearing'], 'deg')
        for k in ('z0', 'z1'): _scalar(out, f'equipment.{k}', ref, p[k], c[k], T['equipment_z'])
    _matched(out, 'equipment', 'equipment', prev.get('equipment') or [], cur.get('equipment') or [],
             lambda p, c: brg(p, c) if brg(p, c) <= T['equipment_match'] and abs(mid(p) - mid(c)) <= T['equipment_match_z'] else None, equip)
    seen = lambda x: not x.get('assumed') and x.get('pattern') not in (None, 'unknown')
    for j, c in enumerate(cur.get('panels') or []):
        p = next((x for x in prev.get('panels') or [] if abs(x['z0'] - c['z0']) <= T['panel_z']), None)
        if p and seen(p) and seen(c) and p['pattern'] != c['pattern']: out.append(_change('panel.pattern', 'check', f'panels[{j}]', p['pattern'], c['pattern']))
