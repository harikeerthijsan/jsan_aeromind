# Structure CAD models and change tracking — design

Date: 2026-12-07 · Status: approved in conversation, awaiting written-spec review

## 1. Purpose

Turn LiDAR point-cloud models into clean, parametric CAD models of each tower structure, so that a
reviewer can see **what changed on a structure between surveys** (lean, height, diameters, shroud,
collars, attachments added or removed).

- Baseline for comparison: the **previous survey** of the same structure (not a design record).
- First version: **monopoles only** (poles with or without a shroud). Lattice towers follow after a
  separate spike on TWR-003's survey.
- Where reviewers see it: the **3D Twin** (clean CAD mode + "Compare with previous survey" ghost)
  and a **change table** (in the twin and as CSV).

### Background (spike, 2026-12-07)

A throwaway spike on TWR-001 (INS-000008, LiDAR `M33-2JU`, model #27) showed that the survey
contains **three monopoles of 15.0–15.6 m** (the site record says "Lattice, 45 m" — demo data).
Slicing every 10 cm and fitting circles gave shaft fits with 5–8 mm RMS (the LiDAR's noise), centre
lines stable to ~2 cm, and correct shroud, collar and large-bracket heights. Weak points found:
the shroud boundary of pole A (a Ø1 m neck under it was counted as shroud), lean where a pole was
only partly scanned, pegs vs cables, small fittings fragmenting, and base cabinets inside hedges.

### Success criteria

- TWR-001's three poles appear as clean CAD models in the production 3D Twin, with values matching
  the spike and pole A's shroud boundary fixed.
- Refitting the same model gives the same values (within a few mm).
- When a site has a second survey, the change table lists the real changes and no false ones caused
  by measurement noise or poor coverage.

### Out of scope (this version)

Lattice towers · measured antenna facing (azimuth) · telling side-by-side panels in one sector apart · design values, tolerances and pass/fail · link to the canonical `assets` table ·
CAD layer in the full-LiDAR Potree view · printed drawing sheets and DXF export · photogrammetry
(COLMAP) models · automatic backfill of models built before this feature.

## 2. Data model

Two new tables (created at startup by `Base.metadata.create_all`; no migration step).

### `structures` — one physical structure at a site

| column | type | notes |
|---|---|---|
| `id` | int PK | |
| `site_id` | FK sites | |
| `label` | str(80) | auto "Pole A", "Pole B"… west→east on first fit; editable |
| `kind` | str(32) | `monopole` (later `lattice`) |
| `easting`, `northing` | float | base centre in the survey CRS |
| `crs` | str(200), nullable | CRS name from the point cloud |
| `ground_z` | float, nullable | ground level at the base, survey heights |
| `created_at` | datetime | |
| `retired_at` | datetime, nullable | set only by a reviewer |

### `structure_fits` — one structure in one fitted model

| column | type | notes |
|---|---|---|
| `id` | int PK | |
| `structure_id` | FK structures | |
| `model_id` | FK models_3d | |
| `inspection_id` | FK inspections | denormalised for "previous survey" queries |
| `fitter_version` | str(16) | e.g. `monopole-1`; comparisons use one version only |
| `status` | str(16) | `ok` · `partial` · `failed` |
| `note` | text, nullable | e.g. "lean uncertain: 41% of heights seen from ≥60% around" |
| `params` | JSON | tracked values (below) |
| `geometry` | JSON | members to draw (below) |
| `created_at` | datetime | |

`params` (all lengths in metres, heights above `ground_z`; directions are compass bearings, 0° = grid north, clockwise):

```json
{"height": 15.63,
 "shaft": {"z0": 0, "z1": 13.4, "d_base": 0.671, "d_top": 0.414, "rms_mm": 5.1, "slices": 66},
 "lean": {"mm_per_m": 7.5, "direction_deg": 212, "uncertain": true},
 "shroud": null,
 "head": {"kind": "antennas", "z0": 13.42, "z1": 15.56, "rails": [14.75], "mast_d": 0.15},
 "antennas": [{"bearing": 123.6, "distance": 0.50, "z0": 13.42, "z1": 15.55, "width": 0.45, "depth": 0.20, "facing": "assumed_radial"}],
 "collars": [{"z0": 11.07, "z1": 11.19, "projection": 0.22}],
 "attachments": [{"kind": "box", "z0": 5.95, "z1": 7.18, "bearing0": 300, "bearing1": 108, "depth": 0.36}],
 "runs": [{"kind": "pegs|cable", "bearing": 260, "z0": 0.4, "z1": 12.1, "offset": 0.11}],
 "coverage": {"good_slices_pct": 64, "seen_around_pct": 58}}
```

`geometry`: a list of members in metres **relative to the model's origin** (the
`quality.pointcloud.origin` of the model), so the viewer places them with the model's `transform`:
`{"type": "frustum", "p0": [x,y,z], "p1": [x,y,z], "r0", "r1"}` (shaft sections, shroud),
`{"type": "ring", "c": [x,y,z], "axis": [..], "r", "h"}` (collars),
`{"type": "box", "center": [..], "size": [across,out,up], "bearing"}` (attachments, bearing = the way it faces),
`{"type": "polyline", "points": [[..],..]}` (pegs, cables). Every member carries the `params` item it
came from (`"ref": "attachments[0]"`) so the viewer can colour it by change.

### Identity across surveys

When an inspection's model is fitted, each structure found is matched to a non-retired
`structure` of the same site within **1.5 m** horizontally (nearest first, one-to-one, same CRS).
Unmatched finds become new structures (label = next letter). Existing structures without a match
are **not** retired; the comparison reports them as "not found in this survey".

### "Previous survey"

- **Current fit** of a structure for an inspection: the newest `ok`/`partial` fit from that
  inspection's latest completed LiDAR model with the current `fitter_version`.
- **Previous**: the current fit from the most recent *earlier* inspection (by `inspections.created_at`)
  that has one. Rebuilds of the same inspection never count as previous.

## 3. Fitting

### `app/structure_fit.py` (new, numpy/scipy only, no database)

`fit(points, colors, seeds=None) -> list[dict]` where each result is
`{"xy": [x, y], "ground_z", "kind", "status", "note", "params", "geometry"}` in model-local metres.

Steps per structure (from the spike):

1. **Find structures**: use `seeds` (photo target positions the point-cloud build stores in
   `quality.pointcloud.cameras.structures`) when present; otherwise search a 0.25 m grid for
   narrow columns with points spanning ≥ 6 m vertically, clustered.
2. **Ground**: 2nd percentile of heights within 6 m.
3. **Vegetation**: drop points whose green channel exceeds red and blue by > 8.
4. **Slices**: every 0.10 m, RANSAC circle fit (tolerance 15 mm, radius 0.04–0.8 m) on points
   within 1.2 m of the axis guess; keep centre, radius, inlier share, RMS, angular coverage.
5. **Axis**: least-squares line through good slice centres → lean (mm/m) and direction.
6. **Shaft**: robust linear taper of radius vs height over good slices below the shroud.
7. **Head** (added 2026-12-07, fitter `monopole-2`): the highest stretch above 10 m where the points reach more than
   0.5 m from the axis (a closed shroud, or antennas on a mast). If the head's points form separate lobes round the mast
   (sectors), it is an **open head**: one antenna per lobe, with its bearing round the pole, distance from the axis and
   bottom/top measured (bottom where its footprint holds half a typical step's points, top carried up while a fifth); the
   thin mast through the head and the horizontal rails between the panels are drawn too. Which way a real panel *faces* is
   not measured: in the scans its outline, the mounting pipe behind it and two scan passes blur together, and five fitting
   methods tried on TWR-001 were off by 10–90°. So panels are drawn at a standard 0.45 × 0.20 m facing straight out
   (`"facing": "assumed_radial"`). Two panels side by side in one sector count as one. On TWR-001 the positions repeat
   within 1° and the heights within 1.5 cm when the seed moves 40 cm. Otherwise the head is a **closed shroud**:
   **Shroud**: lowest height above 10 m where the fitted outline exceeds **0.5 m radius and stays
   above it for ≥ 0.5 m** (fixes pole A's neck); diameter = 90th percentile of distances.
8. **Off-surface classification** in unrolled (angle, height) space (3° × 3 cm cells):
   vertical runs (one angle, ≥ 3 m, ≥ 40 % filled; pegs if periodic gaps, cable if continuous),
   collars (≥ 45 % of the circumference at one height), boxes (remaining blobs touching the
   surface within 8 cm, ≥ 60 points; merged across 0°/360° and overlapping heights).
9. **Status**: `failed` "not a monopole (lattice not supported yet)" when fewer than 30 % of slices
   fit a circle consistently; `partial` when fewer than 50 % of slices are good; lean
   `uncertain` when fewer than 70 % of heights were seen from ≥ 60 % around.

`FITTER_VERSION = "monopole-1"`; bumped whenever results can change.

### Worker task `fit_structures`

Registered with `gpu.register('fit_structures', prepare=…, apply=…, fail=…)` in the normal lane.

- `prepare(model_id)`: the model's `dense/fused.ply` key, origin, CRS, seeds.
- worker (`app/tasks.py: fit_structures`): fetch the cloud (bucket cache), run `structure_fit.fit`,
  return the results. CPU only; target < 5 min for an 18 M-point cloud. No database access.
- `apply`: identity matching (§2), write `structure_fits`, create new `structures`, set
  `model.quality.structures_fit = {"state": "done", "at", "found": n}`.
- `fail`: `structures_fit = {"state": "failed", "error"}`; the model itself is unchanged.

Triggers: automatically at the end of `_pc_apply` (next to `auto_boxes`), and on demand via the
refit endpoint. Only LiDAR point-cloud models (`quality.source == 'pointcloud'`) qualify.

## 4. API

| method & path | role | purpose |
|---|---|---|
| `POST /api/v1/models/{id}/fit-structures` | inspector+ | queue a (re)fit; 400 "needs a LiDAR point-cloud model" otherwise |
| `GET /api/v1/models/{id}/structures` | viewer+ | per structure: `structure`, `fit`, `previous` (or `null` + reason), `changes` |
| `GET /api/v1/sites/{id}/structures` | viewer+ | all structures at a site with latest values and change counts |
| `GET /api/v1/sites/{id}/structure-changes.csv` | viewer+ | one row per change |
| `PATCH /api/v1/structures/{id}` | inspector+ | `label`, `retired` |

`previous.geometry` is returned already moved into the current model's local frame
(via survey coordinates: previous origin − current origin). If the CRS differs, `previous.geometry`
is `null` with a note; `changes` are still computed from `params`.

### Change rules (constants in one place, returned with each change)

| item | counts as a change when |
|---|---|
| height | \|Δ\| > 0.05 m |
| shaft base / top diameter | \|Δ\| > 20 mm (≈2× the repeatability measured on TWR-001) |
| lean | \|Δ\| > 1.5 mm/m, or direction Δ > 20° while lean > 2 mm/m |
| shroud | z0 or z1 moves > 0.10 m, or diameter Δ > 0.03 m |
| antennas | matched by position round the pole within 15° (and overlapping heights): moved > 5° or bottom/top moved > 0.15 m → changed; unmatched → added / removed. Re-pointing on the same mount is not detected (facing not measured) |
| collars | matched by height within 0.15 m; unmatched → added / removed |
| attachments, runs | matched by height overlap and angle within 20°; unmatched → added / removed |
| structure | new in this survey / not found in this survey |

Each change: `{"item", "ref", "kind": "changed|added|removed|not_comparable", "previous",
"current", "delta", "unit", "threshold"}` plus `previous_ref` for a removed part (the previous member to draw red). A value marked uncertain in either survey gives
`not_comparable`, never `changed`.

## 5. 3D Twin

- **CAD mode** (toolbar, next to Points / Mesh): `StructureLayer.tsx` draws the members as light
  grey solids with dark edges inside the existing Three.js `ModelView` (new `structures` prop),
  using the model's `transform`. The point cloud stays visible but faded; a slider hides it.
  CAD mode always uses the Three.js view, not Potree.
- **Compare with previous survey** (in CAD mode): previous members as a translucent orange ghost;
  current members coloured amber (changed), green (added); removed members drawn red from the
  previous geometry.
- **Left panel "Structures"** (`StructurePanel.tsx`): one row per structure (label, height,
  status, change count); click focuses the camera and opens the inspector. Footer: fitting
  status, **Refit structures** (inspector+), **Download change table (CSV)**.
- **Right panel "Structure" inspector**: measured values (lean with compass direction and
  "uncertain" when flagged), fit quality, change table (previous, current, change, threshold;
  `not_comparable` explained), rename (inspector+). Read-only users get no buttons.
- Edits to the shared `DigitalTwin.tsx` / `Reconstruction.tsx` stay minimal; check `git status`
  first because another agent also edits these files.

## 6. Errors

| situation | behaviour |
|---|---|
| GPU worker offline | task queued; panel shows "Waiting for the GPU worker" |
| fitter crash / cloud missing | `structures_fit.state = failed` + error; **Refit** retries |
| nothing found | completes with "no structures found" |
| not a monopole | `failed` fit with note; structure still recorded |
| poor coverage | `partial`; uncertain values excluded from comparisons |
| photogrammetry model | refit hidden; endpoint returns 400 |
| model built before this feature | no fits until **Refit** |

## 7. Testing and rollout

- **Fitter unit tests** (synthetic clouds): tapered cylinder with 7 mm noise + shroud + collar + box +
  peg line + vegetation blob + half-scanned side → height, diameters, lean within a few mm; shroud,
  collar, box found; half-scanned → `partial` + lean uncertain; non-cylinder → `failed`;
  deterministic (fixed RNG seed) so two runs give identical output.
- **Server tests** (`tests.py`, fake worker result): identity matching (reuse within 1.5 m, new
  otherwise, no auto-retire); previous-survey selection ignores same-inspection rebuilds and other
  fitter versions; each change rule just below / above its threshold; CSV; role checks.
- **Frontend**: type check + build; manual browser check of CAD mode, compare and inspector.
- **Compare with real data**: only one survey exists per site, so compare is checked locally with a
  second, deliberately edited fit of TWR-001 (lean +3 mm/m, one box removed); never on production.
- **Acceptance on TWR-001** (manual, file too large for CI): values match the spike; pole A's shroud
  starts above its neck (≈ 13.5 m, checked against the points in the overlay); refit repeatable.
- **Rollout**: backend + fitter with tests → twin UI (separate commits) → local check → Railway
  deploy from a clean export → restart the GPU worker → **Refit** model #27 on production → check in
  the twin.
