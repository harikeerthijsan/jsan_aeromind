# Structure CAD models and change tracking — implementation plan

Spec: `docs/superpowers/specs/2026-12-07-structure-cad-change-tracking-design.md` (approved 2026-12-07).
Spike code for reference (throwaway, not in the repo): the session scratchpad `twr001/fit.py`,
`model.py`, `attach.py`, `draw.py`.

## Ground rules

- **Test first** for every backend task: write the failing test, run it and see it fail, implement,
  run it and see it pass, then commit. Tests go in `backend/tests.py` (the suite is run as
  `pytest tests.py`; `conftest.py` gives every run a throwaway database).
- Run backend commands from `backend/` with `.venv\Scripts\python.exe` (yolo-gpu + requirements-ml:
  has numpy, scipy, pytest).
- **The Railway server has no scipy** (`requirements.txt`). Only `app/tasks.py` (worker) may import
  `app/structure_fit.py`, and only inside the task function. `app/structure_compare.py` is pure Python.
- Commit after each task, only the task's files. Before touching `frontend/src/DigitalTwin.tsx` or
  `Reconstruction.tsx`, check `git status`; another agent edits those files — stop and ask if they
  have uncommitted changes.
- Match the surrounding style: compact one-line statements, short comments that explain *why*.

## Prerequisites

- **P1 · Production login** (needed in Task 14 and 16): `backend/railway-login.txt` is stale (401).
  The user updates it, or gives an admin login for production another way.

---

## Part 1 — Fitter (`app/structure_fit.py`, worker only)

### Task 1 · Synthetic test clouds + shaft, axis, height

Files: `backend/app/structure_fit.py` (new), `backend/tests.py`.

1. Test helper in `tests.py`:
   ```python
   def _pole_cloud(rng, *, height=15.0, d_base=0.64, d_top=0.41, lean=(0.004, 0.0), shroud=(12.1, 15.2, 1.18),
                   neck=None, collar=None, box=None, pegs_at=None, cable_at=None, scanned_deg=360, bush=False,
                   centre=(0.0, 0.0), noise=0.007, n_per_m2=4000):
       """LiDAR-like monopole: points on a leaning tapered cylinder (+ optional parts), returns (points Nx3, colors Nx3 uint8)."""
   ```
   Points on the surface of each part, Gaussian noise `noise`, grey colours; `scanned_deg<360` keeps
   only that arc; `bush` adds a green blob at 0.5–3 m; ground disc at z=0 within 6 m.
2. Tests (fail first):
   - `test_structure_fit_measures_a_monopole`: `fit(P, C, seeds=[(0,0)])` → one result,
     `params.height` within 0.03 m of the generated top, `shaft.d_base`/`d_top` within 10 mm,
     `lean.mm_per_m` within 1 mm/m of 4.0 and `direction_deg` within 10° of 0 (east), `status == 'ok'`.
   - `test_structure_fit_is_deterministic`: two runs → identical `params` (`==`).
3. Implement in `structure_fit.py`: `FITTER_VERSION = 'monopole-1'`; `fit(points, colors, seeds=None)`;
   internal `_ground`, `_slices` (RANSAC circle with a fixed `np.random.default_rng(0)` per structure),
   `_axis` (least squares through good slice centres), `_taper`, following spike `fit.py`/`model.py`
   and spec §3 steps 2–6. Lean direction = compass bearing of the axis offset (0° = grid north, 90° = east);
   heights relative to ground.
4. `pytest tests.py -k structure_fit -q` → pass. Commit "Structure fitter: monopole shaft, axis, height".

### Task 2 · Shroud with persistence (pole A's neck)

1. Tests: `test_structure_fit_shroud_and_neck`: a cloud with `neck=(11.9, 12.5, 1.0)` (Ø1.0 m for 0.6 m)
   below `shroud=(13.5, 15.6, 1.25)` → `shroud.z0` within 0.15 m of 13.5, `shroud.d` within 0.05 m;
   a cloud without a shroud → `shroud is None` and `height` = shaft top.
2. Implement spec §3 step 7: lowest height above 10 m with fitted radius > 0.5 m **for ≥ 0.5 m
   continuously** (uses all slices with a radius, not only "good" ones); the neck then falls into
   collars (Task 3).
3. Pass, commit "Structure fitter: shroud needs 0.5 m of continuous width".

### Task 3 · Collars, boxes, pegs and cables; vegetation

1. Tests:
   - `test_structure_fit_attachments`: `collar=(11.07, 0.22)`, `box=(6.4, 7.2, 300, 60, 0.36)` (crosses 0°),
     `pegs_at=(260, 0.4, 12.0, 0.30)`, `cable_at=(105, 2.9, 11.8)` → one collar at 11.07±0.1 m; exactly one
     box spanning 6.4–7.2 m (merged across 0°/360°); one run `kind='pegs'` near 260°, one `kind='cable'` near 105°.
   - `test_structure_fit_ignores_vegetation`: `bush=True` → no attachment below 3 m, shaft diameters unchanged.
2. Implement spec §3 steps 3 and 8 (spike `attach.py` + `merge_boxes` from `draw.py`): unrolled
   3°×3 cm occupancy, runs → collars → boxes touching the surface; periodic gaps ⇒ pegs.
3. Pass, commit "Structure fitter: collars, boxes, pegs and cables".

### Task 4 · Status rules and finding structures without seeds

1. Tests:
   - `test_structure_fit_half_scanned_is_partial`: `scanned_deg=150` → `lean.uncertain is True`; status
     `partial` when < 50 % of slices are good.
   - `test_structure_fit_rejects_non_monopole`: a lattice-like cloud (three thin legs 3 m apart) →
     result `status='failed'`, note contains "not a monopole".
   - `test_structure_fit_finds_poles_without_seeds`: two poles 15 m apart, `seeds=None` → two results at
     the right positions (±0.1 m); nothing found for a ground-only cloud → `[]`.
2. Implement spec §3 steps 1 and 9 (0.25 m grid columns spanning ≥ 6 m, clustered; thresholds as named
   constants at the top of the module).
3. Pass, commit "Structure fitter: status rules, finding poles without seeds".

### Task 5 · Geometry members

1. Test `test_structure_fit_geometry_members`: every `params` item has at least one member whose `ref`
   names it; shaft = `frustum` from ground to shroud bottom with `r0/r1` = half the diameters; member
   coordinates are model-local (base centre at the generated `centre`).
2. Implement spec §2 `geometry` (`frustum`, `ring`, `box` with yaw from the angle span, `polyline`).
3. Pass, commit "Structure fitter: CAD members for the viewer".

## Part 2 — Storage, task, comparison, API

### Task 6 · Tables

Files: `backend/app/models.py`.
1. Test `test_structure_tables_exist`: after `TestClient(app)` startup, `inspect(engine).get_table_names()`
   contains `structures` and `structure_fits`.
2. Add `Structure` and `StructureFit` exactly as spec §2 (JSON columns like `Model3D.quality`).
3. Pass, commit "Structures and structure fits tables".

### Task 7 · `fit_structures` task: prepare, worker compute, apply, auto-start

Files: `backend/app/main.py`, `backend/app/tasks.py`.
1. Tests (fake worker result; `monkeypatch` `gpu.REMOTE=False` and the compute function):
   - `test_fit_structures_apply_creates_and_matches`: model A with 3 results → 3 structures labelled
     Pole A/B/C west→east; a later inspection's model with results 0.8 m and 4 m away from Pole A →
     Pole A reused, a new "Pole D" created, Pole B/C **not** retired.
   - `test_fit_structures_refuses_photo_models`: `POST /api/v1/models/{id}/fit-structures` on a model without
     `quality.source == 'pointcloud'` → 400 "needs a LiDAR point-cloud model".
   - `test_fit_structures_state`: queued → done sets `quality.structures_fit.state` and `found`; a raising
     compute → `state='failed'` with the error, model status unchanged.
2. Implement:
   - `main.py`: `_fit_prepare(db, model_id)` (cloud key `<work>/dense/fused.ply`, `origin`, `crs`,
     seeds from `quality.pointcloud.cameras.structures` converted to model-local xy; sets state
     `running`), `_fit_apply` (matching within 1.5 m, one-to-one nearest first, same CRS; labels by
     easting; writes `StructureFit` rows with `FITTER_VERSION` from the result; state `done`),
     `_fit_fail`; `gpu.register('fit_structures', prepare=…, apply=…, fail=…)`;
     `auto_fit(db, model)` called at the end of `_pc_apply` (REMOTE → `gpu.submit`, local → daemon
     thread running `gpu.run_local`); `POST /api/v1/models/{model_id}/fit-structures`.
   - `tasks.py`: `fit_structures(payload, progress)` — `storage.fetch(RECON_DIR / key)`,
     `reconstruct.read_ply`, `from . import structure_fit` inside the function, return
     `{'fitter_version', 'structures': [...]}`; add to `COMPUTE`.
3. Pass, commit "fit_structures task: fit LiDAR models, keep structure identity across surveys".

### Task 8 · Comparison rules (`app/structure_compare.py`, pure Python)

1. Tests, one per rule, value just under and just over the threshold (spec §4 table): height 0.049/0.051,
   diameter 9/11 mm, lean 1.4/1.6 mm/m and the direction rule, shroud, collars matched within 0.15 m
   (added/removed otherwise), attachments by height overlap + 20°, uncertain lean → `not_comparable`.
2. Implement `THRESHOLDS` dict + `compare(prev_params, cur_params) -> list[change]` with
   `{"item", "ref", "kind", "previous", "current", "delta", "unit", "threshold"}`.
3. Pass, commit "Structure change rules".

### Task 9 · Read API, CSV, rename

Files: `backend/app/main.py`.
1. Tests:
   - `test_model_structures_previous_survey`: inspections I1 (older), I2; I2 has two models (rebuilds) →
     for I2's newest model, `previous` comes from I1, never from I2's other model; a fit with another
     `fitter_version` in I1 → `previous=null`, reason mentions refitting.
   - `test_model_structures_previous_geometry_shift`: origins differ by (10, -5, 1) → previous members
     are moved by the origin difference; different CRS → `previous.geometry is None`, changes still listed.
   - `test_structure_changes_csv`: header + one row per change, site/structure/label/inspection columns.
   - `test_structure_rename_and_retire`: PATCH label/retired; GET site structures reflects it.
2. Implement `GET /api/v1/models/{id}/structures`, `GET /api/v1/sites/{id}/structures`,
   `GET /api/v1/sites/{id}/structure-changes.csv`, `PATCH /api/v1/structures/{id}`
   (roles come from the existing `minimum_role`: GET viewer, POST/PATCH inspector).
3. Full suite `pytest tests.py -q` → all pass. Commit "Structures API: per-model view with previous survey, CSV, rename".

## Part 3 — Real data check (backend)

### Task 10 · Acceptance on TWR-001's cloud

Not committed (script in the scratchpad). Run `structure_fit.fit` on model #27's `dense/fused.ply`
(already downloaded) with its seeds. Expect: 3 monopoles; heights 15.63 / 15.02 / 15.64 m (±0.05);
diameters as the spike (±10 mm); pole A's shroud starting above its neck (≈ 13.5 m, checked against the
points with a quick elevation plot); a second run identical. If not, fix the fitter (with a new
synthetic test reproducing the case) before going on.

## Part 4 — 3D Twin

### Task 11 · Types and API helpers

Files: `frontend/src/api.ts`. Types `Structure`, `StructureFit`, `StructureMember`, `StructureChange`,
`ModelStructures`; helpers for the five endpoints. `npx tsc -b --noEmit` clean. Commit.

### Task 12 · `StructureLayer.tsx` and CAD mode in `ModelView`

Files: `frontend/src/StructureLayer.tsx` (new), `frontend/src/Reconstruction.tsx`.
- Members inside `<group matrixAutoUpdate={false} matrix={M}>` (model `transform`, local metres → viewer):
  frustum/ring/box as light grey meshes + `EdgesGeometry` lines; polylines as lines. Props: `structures`,
  `compare`, `selected`, `onPick`. Ghost = previous members, translucent orange; current members coloured by
  their `ref`'s change kind (amber changed, green added); removed = previous member in red.
- `ModelView` gets `structures?` and `cloudOpacity?`; when `structures` is set, skip Potree (`full=false`,
  like measuring) and draw the points with `cloudOpacity`.
- `tsc` clean, `npm run build` passes. Commit "3D Twin: CAD layer for fitted structures".

### Task 13 · `StructurePanel.tsx` and the twin integration

Files: `frontend/src/StructurePanel.tsx` (new), `frontend/src/DigitalTwin.tsx`, small CSS in
`twin-classes.css`. (`git status` first.)
- Toolbar: **CAD** button next to Points/Mesh (only for `source==='pointcloud'` models); in CAD mode a
  **Compare** toggle and the point-cloud opacity slider.
- Left "Structures" section: rows (label, height, status badge, change count), fitting status,
  **Refit structures** (hidden for read-only), **Download change table (CSV)**.
- Right "Structure" inspector when a structure is selected: values (lean with compass direction,
  "uncertain"), fit quality, change table with thresholds, rename (inspector+).
- Poll `GET /models/{id}/structures` every 10 s while `structures_fit.state` is queued/running.
- `tsc` + build. Commit "3D Twin: Structures panel, inspector and compare toggle".

## Part 5 — End-to-end and rollout

### Task 14 · Local end-to-end on TWR-001 (needs P1)

1. Read model #27's `quality` from production (`GET /api/v1/inspections/8/models` with the P1 login,
   pick id 27).
2. Local fixture script (scratchpad, not committed): create a local site/inspection/model with that
   quality, copy the downloaded `reconstructions/8_27/` files to the local `reconstructions/` folder.
3. Run the local backend with `.venv` python on :8001 (frontend `.env` points there), press
   **Refit structures**, check in the browser: CAD mode shows three clean poles on the faded cloud;
   the inspector values match Task 10.
4. Compare check: a second local inspection whose fit is a copy of model #27's with lean +3 mm/m on pole B
   and one box removed → Compare shows the ghost, pole B amber, the box red; the change table lists exactly
   those two changes. Local only.

### Task 15 · Deploy

1. Full backend suite, `tsc`, `npm run build`.
2. Push to GitHub; `railway up <git archive HEAD export> --path-as-root -p <jsan-aeromind> -e production -s aeromind`.
3. Restart the GPU worker (end its `python app.worker` process; the "AeroMind GPU Worker" launcher restarts
   it) so it has `fit_structures`.

### Task 16 · Production check (needs P1)

Press **Refit structures** on TWR-001's model #27 in the production twin; wait for the worker; check the
three poles in CAD mode and the inspector values; `previous` says "no earlier survey". Report the outcome.
