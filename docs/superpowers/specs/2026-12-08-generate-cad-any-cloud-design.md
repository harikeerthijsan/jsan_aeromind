# Generate CAD from any point cloud (LAS or photos) — design

Date: 2026-12-08 · Status: approved in conversation, awaiting written-spec review
Builds on: `2026-12-07-structure-cad-change-tracking-design.md` (structure fitter, tables, change tracking) and
`2026-12-08-structure-ladders-rrus-compound-design.md` (ladders, RRUs, cabinets; fitter `monopole-3`).

## 1. Purpose and scope

Today the structure fitter only runs on LiDAR point-cloud models (LAS uploads), and the 3D Twin offers it as
**Refit structures**. The user wants one **Generate CAD** button in the Digital Twin that builds the CAD view from
whatever point cloud the inspection has: an uploaded LAS cloud or the dense cloud COLMAP built from the photos. When
both exist the user chooses.

This is part 1 of four, agreed in conversation:

1. **Generate CAD button + source choice** (this spec).
2. Completing missing parts from the continuity of the cloud, marked "assumed" (later spec).
3. Using the detected classes and the photos when the cloud is not enough (later spec).
4. CAD editing in the twin: move / rotate / resize / delete / replace / add parts (later spec).

Decisions taken in conversation:

- A photo model without a scale: **detect the scale first** (existing GPS/RTK scale job), then fit; if that fails, ask the
  user to calibrate.
- Photo-based CAD is **georeferenced from the photos' GPS/RTK positions**, so its poles are the same structures as the
  LAS survey's and changes are tracked; when the positions are not good enough it stays "this model only".
- Changes are compared **only between fits of the same source** (LiDAR with LiDAR, photos with photos).

### Success criteria

- In the Digital Twin, **Generate CAD** fits the selected inspection's cloud; with a LAS model and a photo model it asks
  which; the CAD layer then shows the result over the chosen model.
- A photo model with RTK photos is scaled and placed on the map automatically, and its poles match the LAS survey's
  poles at the site (same structure ids) when within 1.5 m.
- On a synthetic pole that is scaled, rotated and given 3 cm noise, the photo path gives the same height, diameters and
  lean as the LiDAR path within its tolerances (height ±0.05 m, diameters ±20 mm, lean ±1.5 mm/m).
- Existing LiDAR behaviour and all existing tests are unchanged.

### Out of scope

Lattice towers (unchanged: "not a monopole") · the photo mesh (only points are fitted) · building or rebuilding the
photo model itself (the button uses a completed model) · completing missing parts, detection fallback and editing
(parts 2–4) · comparing photo fits with LiDAR fits.

## 2. Sources

`GET /api/v1/inspections/{id}/cad-sources` (viewer+) lists the inspection's completed models that can be fitted,
newest first:

```json
[{"model_id": 27, "source": "lidar", "label": "LiDAR point cloud (M33-2JU)", "points": 22000000,
  "metric": true, "on_map": true, "ready": true, "note": null, "fit": {"state": "done", "fitter_version": "monopole-3"}},
 {"model_id": 31, "source": "photos", "label": "Photo model (300 photos, dense)", "points": 5400000,
  "metric": false, "on_map": false, "ready": true, "note": "scale and map position will be detected first", "fit": null}]
```

- `lidar`: `quality.source == 'pointcloud'`; always metric and on the map (its import stored origin and CRS).
- `photos`: a COLMAP model (`quality.source` absent or `'photos'`). `ready` only with a dense cloud
  (`quality.files.dense_ply`); a sparse-only model is listed with `ready: false`, note "build the dense model first".
  `metric` = `quality.scale` set; `on_map` = `quality.georef` set and usable (§4).
- Only the newest completed model of each source is listed (older rebuilds are not offered).

## 3. Generate CAD (server)

`POST /api/v1/models/{model_id}/fit-structures` (existing endpoint, inspector+) now accepts photo models:

- LiDAR model: unchanged.
- Photo model without a dense cloud: 400 "Build the dense photo model first".
- Photo model without `quality.scale` or without `quality.georef`: queue the **scale and map placement** task (§4)
  with `then_fit: true`; `quality.structures_fit = {"state": "preparing", "step": "scale"}`. When it succeeds it
  submits `fit_structures` itself. When it fails: `structures_fit = {"state": "needs_scale", "error": "<why>"}`.
- Photo model with scale (and georef, or a georef marked unusable): queue `fit_structures` directly.
- A manual scale (`PUT /models/{id}/scale`) on a model in `needs_scale` queues `fit_structures` (no georef: "this model
  only").

`quality.structures_fit.state` gains `preparing` and `needs_scale`; the panel shows both.

## 4. Scale and map placement of a photo model

`app/scale.py` already fits the reconstructed camera centres to the photos' GPS/RTK positions with a similarity
transform (Umeyama) and keeps only the scale. It is extended to keep the whole transform:

- `estimate()` returns, besides `m_per_unit`, the rotation `R`, translation `t` (model units → local east/north/up
  metres around the first camera) and the residual RMS, and the reference position (lat, lon, height).
- New task `model_georef` (worker, quick lane; replaces `model_scale` for this flow, `model_scale` stays for the
  existing **Detect scale** button): runs `estimate()`, then converts the local frame to the site's CRS with pyproj
  (worker side), giving `quality.georef`:

```json
{"crs": "OSGB36 / British National Grid + ODN height", "matrix": [[...4x4...]], "residual_m": 0.04,
 "rtk": true, "cameras": 286, "usable": true, "note": null}
```

  `matrix` maps the model's **viewer** coordinates (what `quality.transform` produces from COLMAP coordinates) to
  CRS metres (easting, northing, height). `usable` = `residual_m <= 0.5`. When not usable: note
  "GPS positions too uncertain to place on the map (±x m): this model's CAD is not matched to other surveys".
- The site's CRS is taken from the site's LiDAR models (`quality.pointcloud.crs`); with none, the UTM zone of the
  photos' position. The conversion reuses pyproj as `app/photo_pose.py` does (installed on the worker by
  requirements-ml.txt).
- `quality.scale` is set from the same fit (`method: 'gps'`, as today) when the model has none.

## 5. Fitting a photo cloud (worker)

`fit_structures` (app/tasks.py) gets the cloud in a **metric, z-up frame** whatever the source:

- LiDAR: unchanged (model-local metres, origin = `quality.pointcloud.origin`, seeds from the photos).
- Photos: `dense/fused.ply` → `quality.transform` (COLMAP → viewer, levelled, Y up) → swap to z up → × `m_per_unit`.
  When georef is usable, the frame is CRS metres minus an origin (the cloud's median rounded to 1 m), so the result's
  positions are survey positions like a LiDAR fit's. No seeds: the fitter's own pole search (`_find`).
- The result carries `frame`: `{"to_viewer": 4x4}` (fit metres → viewer) and `source: "photos"`.

Fitter changes (`app/structure_fit.py`, fitter version `monopole-4`):

- **Noise-aware tolerances**: the first pass measures the surface noise (median slice RMS); tolerances that assume
  LiDAR noise (`CIRCLE_TOL_M`, `OFF_MIN_M`, `BOX_TOUCH_M`, ladder and RRU offsets) are scaled by
  `max(1, noise / 7 mm)`. On LiDAR clouds (noise ≈ 7 mm) nothing changes.
- Parts it cannot resolve on a noisy cloud are not reported (no guessing; part 2 and 3 will add assumed / detected
  parts). The fit's note says "photogrammetry noise ±x mm: thin parts may be missing".

## 6. Storage and identity

- `structure_fits` gains `source` (`lidar` | `photos`; null = `lidar`) and `frame` (JSON: fit metres → viewer for
  photo models; null for LiDAR fits, which keep using the model's `transform`). Both nullable, so the existing startup
  step (`ALTER TABLE ... ADD COLUMN` for missing nullable columns, app/main.py) adds them.
- Identity across surveys as today (same site, same CRS, within 1.5 m), using CRS positions. A photo fit without a
  usable georef creates **model-only structures**: `structures.scope = 'model'` (new column, default `'site'`), never
  matched to other surveys, labelled "Pole A (this model)". Nullable like the others: null = `'site'`.
- `_previous_fit` only considers fits of the **same source** and the same fitter version; otherwise
  `previous_reason` = "the earlier survey was measured with LiDAR / photos: not compared".

## 7. 3D Twin

- Toolbar: **Generate CAD** (inspector+; replaces **Refit structures** in the Structures panel, which keeps the
  status lines). Read-only users see the CAD but not the button.
- Click → `GET cad-sources` for the selected inspection: one ready source → start; two → a small dialog listing both
  (label, points, "in metres" / "scale will be detected", "on the map" / "this model only") with **Generate** per row;
  none ready → message ("No point cloud yet: upload a LAS file or build the photo model with Dense").
- After choosing, the twin switches its model to the chosen one (so the CAD sits on that cloud) and polls as today.
- `StructureLayer` uses `fit.frame.to_viewer` when present, else the model's `transform`.
- States shown: `preparing` ("Detecting scale and map position from the photos…"), `needs_scale` ("Set the model's
  scale: measure a known length", with the existing measure tool), plus the existing ones.
- Edits stay small in the shared `DigitalTwin.tsx`; `git status` first (another agent edits it).

## 8. Errors

| situation | behaviour |
|---|---|
| no completed model with a cloud | button explains how to get one |
| photo model without dense cloud | listed, not ready; endpoint 400 |
| no GPS in photos / too few cameras | `needs_scale` with the reason; manual scale then fits |
| GPS too noisy for the map (> 0.5 m) | fits in metres, model-only structures, note |
| GPU worker offline | queued, "waiting for the GPU worker" |
| fitter finds no monopole | "no monopoles found", as today |

## 9. Testing and rollout

- **scale/georef** (tests first): synthetic cameras under a known similarity + 2 cm noise → `R`, `t`, scale recovered
  (scale ±0.2 %, positions ±5 cm), `usable`; 3 m noise → `usable: false`. CRS conversion checked on one known point
  (BNG) when pyproj is installed (skipped otherwise).
- **fitter**: `_pole_cloud` rotated/scaled into "viewer" units with 3 cm noise, run through the photo frame → values as
  the LiDAR path within the success-criteria tolerances; the LiDAR test suite unchanged.
- **API**: `cad-sources` listing (lidar + photos, sparse-only not ready); fit endpoint on a photo model without scale
  queues georef then fit (fake worker); `needs_scale` path; manual scale continues to fit; same-source comparison
  rule; `frame` returned.
- **Frontend**: tsc + build; the user checks the dialog and the CAD on a photo model (the Chrome extension cannot reach
  this PC's localhost).
- **Real data**: the local photo model #2 (inspection 4: dense, already scaled) end to end; production TWR-001 if it
  has a photo model.
- **Rollout**: backend + worker tests → twin UI → local check → Railway deploy from a clean export → restart the GPU
  worker (new tasks) → Generate CAD on production.
