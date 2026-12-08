# Generate CAD from any point cloud — implementation plan

Spec: `docs/superpowers/specs/2026-12-08-generate-cad-any-cloud-design.md` (approved 2026-12-08).

## Ground rules

As in the earlier structure plans: test first for backend work (`pytest tests.py -k ...` from `backend/` with
`.venv\Scripts\python.exe`), commit each task's files only, `git status` before the shared twin files, compact style.
`app/structure_fit.py` and pyproj are worker-only; `app/scale.py` must stay importable on the server (numpy only,
pyproj imported inside the CRS function).

Frames used below:
- **viewer**: what a model's `quality.transform` produces (Y up; COLMAP models: arbitrary units; `web/cameras.json`).
- **metric**: z up, metres. Photos: `metric = S · viewer`, `S = m_per_unit · [[1,0,0],[0,0,-1],[0,1,0]]` (viewer
  (x, y, z) → (x, -z, y)), then minus an origin when georeferenced (CRS metres).
- `frame.to_viewer` = inverse of viewer → fit frame (4×4).

---

## Part 1 — Scale and map placement (`app/scale.py`, `app/tasks.py`)

### Task 1 · `estimate()` keeps the whole similarity
- Test `test_scale_estimate_keeps_rotation_and_translation`: synthetic cameras `C` (viewer units) and positions made from
  a known `s, R, t` (local ENU) converted to lat/lon/alt around a reference, 2 cm noise → `estimate()` returns
  `m_per_unit` ±0.2 %, `rotation` (3×3) and `translation` reproducing the ENU of every camera within 5 cm, plus `ref`
  `{lat, lon, alt}`. Existing scale tests unchanged.
- Implement: add `rotation`, `translation`, `ref` (and `residual_rms_m`) to the returned dict (`R = U D Vt`,
  `t = mean(E) - s R mean(C)`).

### Task 2 · Map placement in the site's CRS
- `scale.georef(est, crs=None)` → `{'crs', 'matrix' (viewer → CRS metres, 4×4), 'residual_m', 'rtk', 'cameras',
  'usable', 'note'}`; ENU → CRS with pyproj (local tangent plane at `ref`; the CRS conversion of the reference point
  and of points 100 m east / north gives the plane's rotation and grid scale). Without `crs`: UTM zone of `ref`.
  `usable = residual_m <= 0.5`.
- Tests (pyproj via `importorskip`): a known `est` near TWR-001 in BNG → the reference maps to the expected
  easting/northing (±0.5 m against pyproj directly), a camera 10 m east lands 10 m east (±0.05 m);
  `residual_m 3.0` → `usable False` with the note.
- Worker task `model_georef(payload)` in `tasks.py`: `{'work', 'photos', 'crs'}` → `{'scale': ..., 'georef': ...}`
  (reuses `scale_of`'s camera/position reading); add to `COMPUTE`. Test with a fake work folder.
- Commit "Scale: keep the camera fit's rotation and position; place photo models on the map".

## Part 2 — Server flow (`app/main.py`, `app/models.py`)

### Task 3 · `GET /api/v1/inspections/{id}/cad-sources`
- Tests: inspection with a LiDAR model and a dense photo model (and an older photo model, and a sparse-only one) →
  two rows (newest of each source), fields as spec §2; sparse-only newest → `ready: false` with the note.
- Implement next to the structures endpoints (viewer role).

### Task 4 · Columns and the fit endpoint for photo models
- `StructureFit.source`, `StructureFit.frame`, `Structure.scope` (nullable; null = lidar / site).
- Tests (fake worker, `gpu.REMOTE=False` patched as in the existing fit tests):
  - photo model, sparse only → 400 "Build the dense photo model first";
  - photo model without scale → `structures_fit.state == 'preparing'`, a `model_georef` task queued with
    `then_fit`; its apply sets `quality.scale` (if none) and `quality.georef` and queues `fit_structures`;
  - georef task failure → `needs_scale` with the reason; then `PUT /models/{id}/scale` → `fit_structures` queued;
  - LiDAR model: unchanged.
- Implement `gpu.register('model_georef', prepare, apply, fail)` (quick lane; site CRS from the site's LiDAR models);
  the endpoint branches; `_set_scale` continues a `needs_scale` model.

### Task 5 · Fitting a photo cloud and applying it
- Worker `fit_structures`: payload `{'cloud', 'seeds', 'frame': {'to_metric': 4x4}}` for photos → points ×
  `to_metric` before fitting; result adds `frame` (`to_viewer`) and `source`.
- `_fit_prepare` for photo models builds `to_metric` (S, then georef matrix and origin when usable).
- `_fit_apply`: positions in CRS from the georef origin (photo) or the point-cloud origin (LiDAR); CRS from georef;
  unusable georef → new structures with `scope='model'`, labelled "Pole A (this model)", never matched; fits store
  `source` and `frame`.
- Tests: fake worker result on a georeferenced photo model matches an existing LiDAR structure within 1.5 m (same id),
  stores `source='photos'` and `frame`; unusable georef → model-scope structures; the worker transform on a synthetic
  cloud (viewer units → metric) gives the right height.

### Task 6 · Same-source comparison and the frame in the API
- `_previous_fit` filters by source (null = lidar); reason "the earlier survey was measured with LiDAR / photos: not
  compared". `fit.frame` and `fit.source` in `_fit_view`.
- Tests: LiDAR survey then photo survey of the same structure → `previous` null with that reason; photo then photo →
  compared.
- Commit after Tasks 3–6 pass ("Generate CAD: sources, photo models scaled and placed first, same-source changes").

## Part 3 — Fitter (`app/structure_fit.py`, `monopole-4`)

### Task 7 · Noise-aware tolerances
- Tests: `_pole_cloud(noise=.03)` (photogrammetry-like) → height ±0.05 m, diameters ±20 mm, lean ±1.5 mm/m, status
  ok; the whole existing LiDAR suite unchanged; `FITTER_VERSION == 'monopole-4'`.
- Implement: first-pass noise = median RMS of usable slices; `k = max(1, noise / 0.007)`; tolerances that assume
  LiDAR noise multiplied by `k` (passed down, not module globals); note "photogrammetry noise ±x mm: thin parts may be
  missing" when `k > 1.5`.
- TWR-001 check (scratchpad): values identical to `monopole-3` on the LiDAR cloud.
- Commit "Structure fitter: tolerances follow the cloud's noise (monopole-4)".

## Part 4 — 3D Twin

### Task 8 · Types and frames
- `api.ts`: `CadSource`, `cadSources(inspectionId)`, `fit.frame`, `fit.source`, states `preparing` / `needs_scale`.
- `StructureLayer`: per structure, `fit.frame?.to_viewer` else the model transform.

### Task 9 · Generate CAD button and source dialog
- `StructurePanel.tsx`: **Generate CAD** replaces **Refit structures**: loads `cad-sources`; one ready source → fit;
  two → dialog; none → message. New state lines (`preparing`, `needs_scale`).
- `DigitalTwin.tsx` (minimal, `git status` first): switch the twin's model to the chosen one.
- tsc + build. Commit "3D Twin: Generate CAD from the LAS or the photo point cloud".

## Part 5 — End to end and rollout

### Task 10 · Local end to end
- Local photo model #2 (inspection 4, dense, manually scaled, no GPS georef expected): Generate CAD via the API →
  fits in metres, model-scope structures; values sane against the photos. If it has GPS photos, georef too.
- The user checks the dialog and the CAD in the browser.

### Task 11 · Deploy (asks first), restart the GPU worker, Generate CAD on production.
