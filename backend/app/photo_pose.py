"""Camera poses straight from drone photo metadata, used instead of COLMAP when a point cloud is uploaded.

DJI enterprise drones write the camera position (RTK: ~1-2 cm), the gimbal's yaw/pitch/roll and the factory lens
calibration into each photo's XMP. That is everything needed to project the uploaded cloud into a photo (and a
photo's 2D detection boxes onto the cloud), so no photo has to be downloaded or matched: only the first ~64 KB of
each file, where the metadata sits, is read.

Frames: world = the cloud's CRS (metres, local origin subtracted); camera = COLMAP/OpenCV (x right, y down, z forward).
"""
from __future__ import annotations
import io, math, os, re

HEAD_BYTES = 64 * 1024            # DJI XMP ends ~35 KB into the file
VIDEO_FOCAL_35MM = float(os.getenv('VIDEO_FOCAL_35MM', '24'))  # starting guess for video frames (DJI wide cameras), measured per video by measure_lens
_XMP_ATTR = re.compile(rb'drone-dji:(\w+)="([^"]*)"')
_XMP_ELEM = re.compile(rb'<drone-dji:(\w+)>([^<]*)</drone-dji:\1>')

def _num(x, k):
    try: return float(x[k]) if k in x and x[k] not in ('', None) else None
    except ValueError: return None

def _image_size(head: bytes):
    """(width, height) from the JPEG frame header or, if that lies beyond the bytes read, the EXIF pixel dimensions."""
    i, exif_size = 2, None
    while i + 9 < len(head) and head[i] == 0xFF:
        marker, length = head[i + 1], int.from_bytes(head[i + 2:i + 4], 'big')
        if marker in (0xC0, 0xC1, 0xC2): return int.from_bytes(head[i + 7:i + 9], 'big'), int.from_bytes(head[i + 5:i + 7], 'big')
        if marker == 0xE1 and head[i + 4:i + 10] == b'Exif\x00\x00' and exif_size is None:
            try:
                from PIL import Image
                ex = Image.Exif(); ex.load(head[i + 4:i + 2 + length]); ifd = ex.get_ifd(0x8769)
                if ifd.get(0xA002) and ifd.get(0xA003): exif_size = int(ifd[0xA002]), int(ifd[0xA003])
            except Exception: pass
        i += 2 + length
    return exif_size

def read(head: bytes) -> dict | None:
    """Pose and lens of one photo from its first bytes, or None without RTK/GPS position and gimbal angles.
    {'lat','lon','alt' (ellipsoidal m),'rel_alt','rtk','yaw','pitch','roll' (deg),'w','h','fx','fy','cx','cy','k' [k1,k2,p1,p2], 'video'}
    Video frames (video_meta writes their XMP, with drone-dji:VideoTime) record no lens: VIDEO_FOCAL_35MM is assumed
    ('lens': 'assumed') until measure_lens measures it against the photos."""
    x = {k.decode(): v.decode(errors='replace') for k, v in _XMP_ATTR.findall(head)}
    x.update({k.decode(): v.decode(errors='replace') for k, v in _XMP_ELEM.findall(head)})
    lat, lon, alt = _num(x, 'GpsLatitude'), _num(x, 'GpsLongitude') or _num(x, 'GpsLongtitude'), _num(x, 'AbsoluteAltitude')
    yaw, pitch, roll = _num(x, 'GimbalYawDegree'), _num(x, 'GimbalPitchDegree'), _num(x, 'GimbalRollDegree') or 0.0
    size = _image_size(head)
    if None in (lat, lon, alt, yaw, pitch) or not size or (lat, lon) == (0.0, 0.0): return None
    w, h = size; out = {'lat': lat, 'lon': lon, 'alt': alt, 'rel_alt': _num(x, 'RelativeAltitude'), 'rtk': x.get('RtkFlag') == '50',
                        'yaw': yaw, 'pitch': pitch, 'roll': roll, 'w': w, 'h': h, 'video': 'VideoTime' in x}
    dewarp = x.get('DewarpData', '').split(';')[-1].split(',')
    dewarped = x.get('DewarpFlag') == '1'  # the camera already removed the lens distortion
    if len(dewarp) >= 8 and not dewarped:  # fx, fy, cx and cy offsets from the image centre, k1, k2, p1, p2[, k3]
        v = [float(t) for t in dewarp]; out.update(fx=v[0], fy=v[1], cx=w / 2 + v[2], cy=h / 2 + v[3], k=v[4:8])
    else:
        f = _num(x, 'CalibratedFocalLength')
        if f is None and out['video']:  # the sensor's full 4:3 width is used for video: its diagonal is 1.25 x the frame width
            f = video_focal(VIDEO_FOCAL_35MM, w); out['lens'] = 'assumed'
        if f is None:
            f35 = _focal35(head)
            if not f35: return None
            f = f35 / 43.2666 * math.hypot(w, h)  # 35 mm equivalent focal length -> pixels (diagonal)
        out.update(fx=f, fy=f, cx=w / 2, cy=h / 2, k=[0.0] * 4)
    return out

def _focal35(head):
    try:
        from PIL import Image
        i = head.find(b'Exif\x00\x00')
        if i < 0: return None
        ex = Image.Exif(); ex.load(head[i:]); return float(ex.get_ifd(0x8769).get(0xA405) or 0) or None
    except Exception: return None

def grid_transformer(crs):
    """WGS84 (ellipsoidal height, as RTK drones record it) -> the cloud's CRS incl. its vertical datum. Uses the
    national transformation grids (e.g. OS OSTN15 / OSGM15), fetched once from the PROJ CDN and cached."""
    import pyproj
    from pyproj import Transformer
    pyproj.network.set_network_enabled(True)
    return Transformer.from_crs('EPSG:4979', authority_crs(crs), always_xy=True)

def authority_crs(crs):
    """The registered (EPSG) equivalent of a CRS read from a file. A LAS header's WKT1 is often not recognised as the
    EPSG system it is, and PROJ then falls back to a 'ballpark' transformation: metres off horizontally and the geoid
    applied wrongly (seen: 49 m in height, from a WKT1 EXTENSION[PROJ4_GRIDS] geoid bound to the wrong datum).
    Matching it, or its horizontal and vertical parts, to EPSG codes lets PROJ choose the national grids itself."""
    from pyproj import CRS
    def epsg(c):  # matched by PROJ, else the EPSG code the file itself declares for it
        code = c.to_epsg(min_confidence=70)
        if code: return code
        d = c.to_json_dict(); d = d.get('source_crs', d) if d.get('type') == 'BoundCRS' else d  # WKT1 EXTENSION grids make a BoundCRS
        ident = d.get('id') or {}
        return int(ident['code']) if ident.get('authority') == 'EPSG' and str(ident.get('code', '')).isdigit() else None
    try:
        if (code := epsg(crs)): return CRS.from_epsg(code)
        codes = [epsg(s) for s in crs.sub_crs_list or []]
        if codes and all(codes): return CRS.from_user_input('EPSG:' + '+'.join(map(str, codes)))
    except Exception: pass
    return crs

def has_vertical(crs) -> bool:
    return len(crs.sub_crs_list or []) > 1 or (crs.is_vertical if hasattr(crs, 'is_vertical') else False)

def poses(metas, crs, origin):
    """World->camera rotations and centres in the cloud's CRS minus origin. Returns (list of dicts with 'R', 'C'
    (3,), 'meta'), info). Yaw is relative to true north; the projection's grid north differs from it by the meridian
    convergence (up to ~3 degrees), measured here per photo."""
    import numpy as np
    t = grid_transformer(crs)
    lon = np.array([m['lon'] for m in metas]); lat = np.array([m['lat'] for m in metas]); alt = np.array([m['alt'] for m in metas])
    E, N, H = (np.asarray(v, float) for v in t.transform(lon, lat, alt))
    E2, N2, _ = (np.asarray(v, float) for v in t.transform(lon, lat + 1e-4, alt))
    north = np.arctan2(E2 - E, N2 - N)  # grid azimuth of true north at each photo
    op = t.get_last_used_operation() if hasattr(t, 'get_last_used_operation') else None
    out = []
    for i, m in enumerate(metas):
        yaw, pitch, roll = math.radians(m['yaw']) + north[i], math.radians(m['pitch']), math.radians(m['roll'])
        f = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        r = np.array([math.cos(yaw), -math.sin(yaw), 0.0]); d = np.cross(f, r)
        r, d = r * math.cos(roll) + d * math.sin(roll), d * math.cos(roll) - r * math.sin(roll)
        out.append({'R': np.vstack([r, d, f]), 'C': np.array([E[i], N[i], H[i]]) - origin, 'meta': m})
    info = {'transformation': (op.name if op is not None else t.description)[:160], 'convergence_deg': round(float(np.degrees(np.median(north))), 3),
            'crs_used': authority_crs(crs).name, 'grids': [g.short_name for g in getattr(op, 'grids', []) or []]}
    return out, info

def camera_model(m):
    """COLMAP OPENCV camera line parameters (width, height, [fx, fy, cx, cy, k1, k2, p1, p2])."""
    return m['w'], m['h'], [m['fx'], m['fy'], m['cx'], m['cy'], *m['k']]

def quaternion(R):
    """COLMAP qw qx qy qz of a rotation matrix."""
    import numpy as np
    q = np.empty(4); tr = np.trace(R)
    if tr > 0:
        s = 2 * math.sqrt(tr + 1); q[:] = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]); q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    return q if q[0] >= 0 else -q

def write_text_model(folder, cams, names):
    """cameras.txt / images.txt / points3D.txt (COLMAP text layout, no 2D points) so the 3D-box step reads these
    poses exactly like a COLMAP solve."""
    from pathlib import Path
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    ids, lines = {}, []
    with open(folder / 'images.txt', 'w') as o:
        for i, (c, name) in enumerate(zip(cams, names), 1):
            key = camera_model(c['meta']); key = (key[0], key[1], tuple(round(v, 6) for v in key[2]))
            cid = ids.setdefault(key, len(ids) + 1); v = [float(x) for x in (*quaternion(c['R']), *(-c['R'] @ c['C']))]
            o.write(f'{i} ' + ' '.join(repr(x) for x in v) + f' {cid} {name}\n\n')
    with open(folder / 'cameras.txt', 'w') as o:
        for (w, h, params), cid in ids.items(): o.write(f'{cid} OPENCV {w} {h} ' + ' '.join(repr(float(p)) for p in params) + '\n')
    (folder / 'points3D.txt').write_text('')
    return folder

def project(cam, X):
    """Pixels (N,2) and depth (N,) of world points in one photo (OpenCV lens model)."""
    import numpy as np
    m = cam['meta']; Xc = (X - cam['C']) @ cam['R'].T; z = Xc[:, 2]; zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    x, y = Xc[:, 0] / zs, Xc[:, 1] / zs; k1, k2, p1, p2 = m['k']; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x); yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([m['fx'] * xd + m['cx'], m['fy'] * yd + m['cy']], 1), z

REFINE_SPAN_DEG = 3.0     # drone gimbal / compass direction errors are a degree or two; corrections beyond this are not trusted
VIDEO_SPAN_DEG = 6.0      # video frames: plain GPS (metres off) and video gimbal angles; a position error shows as a direction error
REFINE_MIN_GAIN = .85     # accepted only when the structure's outline lies this much closer to the photo's edges
LENS_RANGE_35MM = (14.0, 120.0)  # focal lengths a video lens is searched over (DJI wide, crop modes, medium tele)
MATCH_WIDTH = 1600        # px: frames and photos are matched at this width
GPS_TOL_M = 15.0          # a frame pose solved from the matches must lie this near its GPS position (else the focal length is wrong)

def _small_rotations(angles):
    """(n, 3) yaw, pitch, roll in degrees (about the camera's down, right and view axes) -> (n, 3, 3)."""
    import numpy as np
    y, p, r = np.radians(np.asarray(angles, float)).T; o, z = np.ones_like(y), np.zeros_like(y)
    Ry = np.stack([np.stack([np.cos(y), z, np.sin(y)], -1), np.stack([z, o, z], -1), np.stack([-np.sin(y), z, np.cos(y)], -1)], 1)
    Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, np.cos(p), -np.sin(p)], -1), np.stack([z, np.sin(p), np.cos(p)], -1)], 1)
    Rz = np.stack([np.stack([np.cos(r), -np.sin(r), z], -1), np.stack([np.sin(r), np.cos(r), z], -1), np.stack([z, z, o], -1)], 1)
    return Rz @ Rx @ Ry

def _edges(jpeg):
    """Grey image and its distance-to-nearest-edge map (capped at 8 px) of a small copy (bytes)."""
    import numpy as np, cv2
    from PIL import Image
    img = np.asarray(Image.open(io.BytesIO(jpeg)).convert('L'))
    return img.shape, np.minimum(cv2.distanceTransform(255 - cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), 50, 150), cv2.DIST_L2, 3), 8.0)

def _outline_fit(cam, structure, shape, dt, span):
    """How well the structure's outline in the cloud lies on the image's edges before and after turning the camera by
    a small yaw / pitch / roll (within +-span degrees): (score before, (yaw, pitch, roll), score after), scores in
    pixels of the small copy; None when the structure is hardly in view."""
    import numpy as np, cv2
    H, W = shape; m = cam['meta']; sc = W / m['w']
    Xc = (structure - cam['C']) @ cam['R'].T
    def pix(X):  # (..., k, 3) camera-frame points -> pixels at the copy's scale, and in-view mask
        z = X[..., 2]; zs = np.where(z > .05, z, 1.0); x, y = X[..., 0] / zs, X[..., 1] / zs; k1, k2, p1, p2 = m['k']; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
        u = (m['fx'] * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + m['cx']) * sc; v = (m['fy'] * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + m['cy']) * sc
        return u, v, (z > .05) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    u, v, ok = pix(Xc)
    if ok.sum() < 2000: return None  # the structure is hardly in this photo
    ui, vi = u[ok].astype(int), v[ok].astype(int); mask = np.zeros((H, W), np.uint8); mask[vi, ui] = 255
    mask = cv2.morphologyEx(cv2.dilate(mask, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    edge = mask ^ cv2.erode(mask, np.ones((3, 3), np.uint8))
    on = cv2.dilate(edge, np.ones((5, 5), np.uint8))[vi, ui] > 0; Q = Xc[ok][on]  # the structure points on (within 2 px of) its outline
    if len(Q) < 300: return None
    if len(Q) > 4000: Q = Q[np.random.default_rng(0).choice(len(Q), 4000, replace=False)]
    def score(angles):
        R = _small_rotations(angles); u, v, ok = pix(np.einsum('nij,kj->nki', R, Q))
        d = dt[np.clip(v, 0, H - 1).astype(int), np.clip(u, 0, W - 1).astype(int)]; return np.where(ok, d, 8.0).mean(1)
    s0 = float(score([[0, 0, 0]])[0])
    step = .25 if span <= REFINE_SPAN_DEG else .5  # coarse grid, then a fine one round its best cell
    g = np.arange(-span, span + 1e-9, step); A = np.array([[a, b, 0] for a in g for b in g]); sc_ = score(A); best = A[sc_.argmin()]
    f = np.arange(-1.2 * step, 1.2 * step + 1e-9, step / 5)
    A = np.array([[best[0] + a, best[1] + b, r] for a in f for b in f for r in np.arange(-.75, .7501, .25)]); sc_ = score(A)
    return s0, A[sc_.argmin()], float(sc_.min())

def refine_direction(cam, structure, jpeg):
    """Correct one photo's direction (small yaw / pitch / roll) so the structure's outline in the cloud lies on the
    photo's edges. Positions (RTK) are kept: the gimbal and compass angles are what is off, by a degree or two, which
    puts a mast a few decimetres beside itself. cam: {'R', 'C', 'meta'[, 'span']} (cloud frame); structure: (N,3) points
    of the masts in the same frame; jpeg: a small copy of the photo (bytes). Returns (yaw, pitch, roll, gain) or None."""
    import numpy as np
    span = cam.get('span', REFINE_SPAN_DEG); shape, dt = _edges(jpeg)
    r = _outline_fit(cam, structure, shape, dt, span)
    if r is None: return None
    s0, best, s1 = r
    if s1 > REFINE_MIN_GAIN * s0 or np.abs(best).max() > span + .3: return None
    return float(best[0]), float(best[1]), float(best[2]), round(s1 / max(s0, 1e-9), 3)

def video_focal(f35, w):
    """Focal length in pixels of a w-pixel-wide video frame for a 35 mm-equivalent focal length (see read)."""
    return f35 / 43.2666 * 1.25 * w

def _grey(jpeg, width=MATCH_WIDTH):
    """Grey image no wider than `width` and its scale against the original."""
    import numpy as np, cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None: return None, 1.0
    k = min(1.0, width / img.shape[1])
    return (cv2.resize(img, (width, round(img.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else img), k

def _surface(cam, P, k, shape, cell=2):
    """Depth (camera z, m) of the nearest cloud point per cell x cell block of a photo shown at scale k."""
    import numpy as np
    H, W = shape; uv, z = project(cam, P); uv = uv * k
    ok = (z > .5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    cols, rows = -(-W // cell), -(-H // cell); d = np.full(rows * cols, np.inf)
    np.minimum.at(d, (uv[ok, 1] // cell).astype(int) * cols + (uv[ok, 0] // cell).astype(int), z[ok])
    return d.reshape(rows, cols)

def _matches_3d(frame_img, photo, photo_img, P, sift):
    """Frame pixels (small-copy scale) and the 3D cloud points they show, from SIFT matches with a calibrated photo
    whose pixels get their 3D point from the cloud (nearest surface along the pixel's ray)."""
    import numpy as np, cv2
    (fi, _), (pi, kp) = frame_img, photo_img
    k1, d1 = sift.detectAndCompute(fi, None); k2, d2 = sift.detectAndCompute(pi, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20: return np.zeros((0, 2)), np.zeros((0, 3))
    good = [m for m, n in (x for x in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(x) == 2) if m.distance < .75 * n.distance]
    if len(good) < 15: return np.zeros((0, 2)), np.zeros((0, 3))
    uf = np.array([k1[m.queryIdx].pt for m in good]); up = np.array([k2[m.trainIdx].pt for m in good])
    cell = 2; D = _surface(photo, P, kp, pi.shape, cell); r, c = (up[:, 1] // cell).astype(int), (up[:, 0] // cell).astype(int)
    rr, cc = np.clip(r[:, None] + [-1, 0, 1], 0, D.shape[0] - 1), np.clip(c[:, None] + [-1, 0, 1], 0, D.shape[1] - 1)
    nb = D[rr[:, :, None], cc[:, None, :]].reshape(len(r), -1); z = D[np.clip(r, 0, D.shape[0] - 1), np.clip(c, 0, D.shape[1] - 1)]
    ok = np.isfinite(z) & (np.nanmax(np.where(np.isfinite(nb), nb, np.nan), 1) - z < .05 * z)  # not on a depth edge (mast vs what is behind it)
    if ok.sum() < 10: return np.zeros((0, 2)), np.zeros((0, 3))
    m = photo['meta']; K = np.array([[m['fx'], 0, m['cx']], [0, m['fy'], m['cy']], [0, 0, 1.0]])
    xy = cv2.undistortPoints((up[ok] / kp).reshape(-1, 1, 2), K, np.array(m['k'], float)).reshape(-1, 2)
    X = photo['C'] + (np.c_[xy, np.ones(len(xy))] * z[ok][:, None]) @ photo['R']
    return uf[ok], X

def measure_lens(frames, photos, P, frame_jpeg, photo_jpeg, sample=8, progress=None):
    """One video's lens, and its GPS offset, from the photos: up to `sample` of its frames are matched to the
    nearest photo looking the same way (calibrated lens, direction corrected on the cloud), the matched points get
    their 3D position from the cloud, and the frame's camera is solved from them (PnP, RANSAC) for each focal length:
    the right one fits the most matches with the camera where its GPS says (a wrong one moves it nearer or further).
    frames / photos: cams {'R', 'C', 'meta'}; P: cloud points; frame_jpeg(i) / photo_jpeg(j) -> bytes or None.
    Sets fx/fy of every frame (and 'lens'), shifts them by the median GPS offset when the solved frames agree on it,
    and returns {'focal_35mm', 'measured', 'frames_matched', 'matches', 'reprojection_px', 'gps_offset_m'}."""
    import numpy as np, cv2
    w = frames[0]['meta']['w']; out = {'focal_35mm': VIDEO_FOCAL_35MM, 'measured': False, 'frames_matched': 0, 'matches': 0}
    if photos:
        P = np.asarray(P, float)
        if len(P) > 3_000_000: P = P[np.random.default_rng(0).choice(len(P), 3_000_000, replace=False)]
        PC = np.array([c['C'] for c in photos]); PD = np.array([c['R'][2] for c in photos]); sift = cv2.SIFT_create(4000)
        pairs = []
        for n, i in enumerate(sorted({round(k * (len(frames) - 1) / max(1, sample - 1)) for k in range(min(sample, len(frames)))})):
            if progress: progress(f'Matching video frames to the photos: {n + 1}/{min(sample, len(frames))}')
            f = frames[i]; cos = PD @ f['R'][2]; cost = np.linalg.norm(PC - f['C'], axis=1) + 20 * (1 - cos); cost[cos < math.cos(math.radians(35))] = np.inf
            try: fimg = _grey(frame_jpeg(i))
            except Exception: continue
            if fimg[0] is None: continue
            uv, X = [], []
            for j in np.argsort(cost)[:2]:  # the two nearest photos looking the same way
                if not np.isfinite(cost[j]): break
                try: b = photo_jpeg(int(j))
                except Exception: b = None
                if not b: continue
                pimg = _grey(b)
                if pimg[0] is None: continue
                a_, b_ = _matches_3d(fimg, photos[j], pimg, P, sift); uv.append(a_); X.append(b_)
            if uv and sum(len(a) for a in uv) >= 12: pairs.append((i, np.vstack(uv), np.vstack(X), fimg[1], fimg[0].shape))
        def solve(f35):  # [(frame, inliers, reprojection px, centre)] of the frames whose pose lands near their GPS position
            res = []
            for i, uv, X, k, (H, W) in pairs:
                fx = video_focal(f35, w) * k; K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]]); c0 = frames[i]['C']
                try: ok, rv, tv, inl = cv2.solvePnPRansac((X - c0).astype(np.float64), uv.astype(np.float64), K, None, iterationsCount=500, reprojectionError=3.0, flags=cv2.SOLVEPNP_EPNP)
                except cv2.error: continue
                if not ok or inl is None or len(inl) < 8: continue
                R = cv2.Rodrigues(rv)[0]; C = -R.T @ tv.ravel()
                if np.linalg.norm(C) > GPS_TOL_M: continue
                e = np.linalg.norm(cv2.projectPoints((X[inl.ravel()] - c0), rv, tv, K, None)[0].reshape(-1, 2) - uv[inl.ravel()], axis=1)
                res.append((i, len(inl), float(np.median(e)), C))
            return res
        def score(r): return sum(n for _, n, _, _ in r) - .1 * sum(e for _, _, e, _ in r)
        lo, hi = LENS_RANGE_35MM; grid = np.exp(np.arange(math.log(lo), math.log(hi), math.log(1.04)))
        fits = {float(f): solve(f) for f in grid} if pairs else {}
        if fits:
            best = max(fits, key=lambda f: score(fits[f]))
            for f in best * np.array([.98, .99, 1.01, 1.02]): fits[float(f)] = solve(f)
            best = max(fits, key=lambda f: score(fits[f])); r = fits[best]
            if len(r) >= 2 and sum(n for _, n, _, _ in r) >= 30:
                off = np.array([C for *_, C in r]); med = np.median(off, 0); spread = float(np.median(np.linalg.norm(off - med, axis=1)))
                out.update(focal_35mm=round(best, 1), measured=True, frames_matched=len(r), matches=int(sum(n for _, n, _, _ in r)),
                           reprojection_px=round(float(np.median([e for _, _, e, _ in r])), 2), frames_sampled=len(pairs))
                if len(r) >= 3 and spread < 2.0:  # plain GPS is off by a similar amount for the whole (short) video
                    for c in frames: c['C'] = c['C'] + med
                    out['gps_offset_m'] = [round(float(v), 2) for v in med]
    for c in frames:
        c['meta']['fx'] = c['meta']['fy'] = video_focal(out['focal_35mm'], c['meta']['w']); c['meta']['lens'] = 'measured' if out['measured'] else 'assumed'
    return out

def refine_directions(cams, structure, photo, progress=None):
    """refine_direction for every photo (photo(i) -> small copy bytes or None), applied to cams in place.
    Returns {'refined', 'looked_at', 'median_deg'}."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    P = np.asarray(structure, float)
    if len(P) > 200_000: P = P[np.random.default_rng(0).choice(len(P), 200_000, replace=False)]
    done, seen, size = 0, 0, []
    def one(i):
        try:
            b = photo(i)
            return refine_direction(cams[i], P, b) if b else None
        except Exception: return None
    with ThreadPoolExecutor(8) as pool:
        for i, r in enumerate(pool.map(one, range(len(cams)))):
            if progress and i % 100 == 0: progress(f'Correcting photo directions against the point cloud: {i}/{len(cams)}')
            if r is None: continue
            seen += 1; cams[i]['R'] = _small_rotations([r[:3]])[0] @ cams[i]['R']; done += 1; size.append(float(np.linalg.norm(r[:3])))
    return {'refined': done, 'photos': len(cams), 'median_deg': round(float(np.median(size)), 2) if size else 0.0}

def targets(cams, min_share=.08, most=4, miss_m=4.0):
    """Every structure the photos were taken around: a site often has several masts, each flown around in turn. The
    vertical lines that the cameras' viewing directions pass within miss_m metres of, each seen by at least min_share
    of the photos, most-photographed first: [{'T': (x, y, z), 'photos': n}]. Photos looking straight down say nothing
    about this; with fewer than 10 photos looking sideways the single meeting point (target) is returned."""
    import numpy as np
    C = np.array([c['C'] for c in cams], float); D = np.array([c['R'][2] for c in cams], float)
    h = D[:, :2]; n = np.linalg.norm(h, axis=1); side = np.flatnonzero(n > .25)
    if len(side) < 10: return [{'T': target(cams), 'photos': len(cams)}]
    u = h / np.maximum(n, 1e-9)[:, None]; c2 = C[:, :2]; rng = np.random.default_rng(0)
    def miss(T, idx):  # horizontal distance at which each view line passes the vertical line through T (behind: never)
        d = T - c2[idx]; t = (d * u[idx]).sum(1); off = np.linalg.norm(d - t[:, None] * u[idx], axis=1)
        return np.where(t > 0, off, np.inf)
    def solve(idx):
        A = np.zeros((2, 2)); b = np.zeros(2)
        for i in idx: Pm = np.eye(2) - np.outer(u[i], u[i]); A += Pm; b += Pm @ c2[i]
        return np.linalg.solve(A, b) if np.linalg.cond(A) < 1e8 else None
    left, out, need = side.copy(), [], max(min_share * len(side), 10)
    while len(out) < most and len(left) >= need:
        best, inl = None, np.zeros(0, int)
        for _ in range(400):  # candidates where two view lines cross; the one most lines pass close to wins
            i, j = rng.choice(left, 2, replace=False); M = np.c_[u[i], -u[j]]
            if abs(np.linalg.det(M)) < .1: continue
            t = np.linalg.solve(M, c2[j] - c2[i])
            if (t <= 0).any(): continue
            T = c2[i] + t[0] * u[i]; k = left[miss(T, left) <= miss_m]
            if len(k) > len(inl): best, inl = T, k
        if best is None or len(inl) < need: break
        for _ in range(3):  # refine on its own photos
            T = solve(inl)
            if T is None: break
            best = T; inl = left[miss(best, left) <= miss_m]
        if any(np.linalg.norm(best - o['T'][:2]) < miss_m for o in out): left = np.setdiff1d(left, inl); continue
        s = ((best - c2[inl]) * u[inl]).sum(1) / n[inl]  # along each view line to where it passes the structure
        z = float(np.median(C[inl, 2] + s * D[inl, 2]))
        out.append({'T': np.r_[best, z], 'photos': int(len(inl))}); left = np.setdiff1d(left, inl)
    return out or [{'T': target(cams), 'photos': len(cams)}]

def target(cams):
    """The point the cameras look at (least squares meeting point of their viewing rays; rays far off it, e.g. photos
    of the horizon, are dropped and it is solved again). Inspection orbits converge on the structure."""
    import numpy as np
    C = np.array([c['C'] for c in cams]); D = np.array([c['R'][2] for c in cams]); use = np.ones(len(C), bool); T = C.mean(0)
    for _ in range(3):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for c, d in zip(C[use], D[use]): Pm = np.eye(3) - np.outer(d, d); A += Pm; b += Pm @ c
        if np.linalg.cond(A) > 1e8: return C.mean(0)  # parallel rays (a mapping flight looking straight down)
        T = np.linalg.solve(A, b)
        off = np.linalg.norm(np.cross(T - C, D), axis=1)  # distance of T from each ray
        use = off <= max(3 * np.median(off), 2.0)
    return T

def check(cams, points, max_range=150.0, tol=0.5):
    """Share of photos whose centre ray meets the cloud (within tol m): a camera pose that is badly off looks past it."""
    import numpy as np
    from scipy.spatial import cKDTree
    if not len(points) or not cams: return 0.0
    P = points if len(points) <= 2_000_000 else points[np.random.default_rng(0).choice(len(points), 2_000_000, replace=False)]
    tree = cKDTree(P); steps = np.arange(1.0, max_range, tol)
    hits = [bool((tree.query(c['C'] + steps[:, None] * c['R'][2], distance_upper_bound=tol)[0] < tol).any()) for c in cams]
    return round(100.0 * sum(hits) / len(hits), 1)
