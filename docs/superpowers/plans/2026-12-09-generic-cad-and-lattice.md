# Generic CAD layer and lattice tower recognition — implementation plan

Spec: `docs/superpowers/specs/2026-12-09-generic-cad-and-lattice-design.md` (approved 2026-12-09).

## Ground rules

As in the earlier structure plans: test first (`pytest tests.py -k ...` from `backend/` with the `.venv` python),
commit each task's files only, compact style with named constants, `git status` before shared twin files.
`app/lattice_fit.py` and `app/cad_generic.py` are worker-only (numpy + scipy); the server never imports them.
TWR-002's photo cloud in metres (map frame) is in this session's scratchpad (`L.npy`, `LC.npy`); TWR-001's LiDAR is
`Q.npy` / `K.npy`. Real-data checks are scratchpad scripts, not committed.

---

## Part 1 — Lattice fitter (`app/lattice_fit.py`, `lattice-1`)

### Task 1 · Synthetic lattice generator
`_lattice_cloud(rng, legs=3, height=24, base_w=3.4, top_w=1.6, break_z=12, panel_h=2.4, pattern='X', platform=None,
head=None, antennas=(), noise=.007, hide=None, density=…)` in `tests.py`: leg tubes (Ø 0.12 m) on straight lines per
section, horizontals and diagonals (Ø 0.06 m) per panel and face, an optional platform ring, a head frame and antenna
boxes, ground disc; `hide=('leg', i, z0, z1)` or `('face', i, z0, z1)` removes points. Points in metres, z up.

### Task 2 · Legs, height, sections, lean, twist
- Tests: 3- and 4-leg towers → leg count, height ±0.05 m, face width at base / break / top ±0.03 m, one section break
  at `break_z` ±0.3 m, lean of a leaned tower ±0.5 mm/m, twist of a twisted one ±1°; 30 mm noise: face width ±0.06 m,
  height ±0.1 m; deterministic.
- Implement `fit(points, colors, seeds=None, noisy=False)` → results shaped like `structure_fit.fit` (`kind:
  'lattice'`); slices, corner clusters, Theil–Sen leg lines per section, axis / lean / twist; `FITTER_VERSION =
  'lattice-1'`.

### Task 3 · Panels and bracing patterns
- Tests: X, K and single-diagonal towers → panel boundaries ±0.15 m and the pattern; faces_seen.

### Task 4 · Platforms, head frame, equipment
- Tests: platform height ±0.1 m and shape; head frame span; antenna boxes → equipment bearing ±5°, heights ±0.15 m.

### Task 5 · Assumed parts and status
- Tests: hidden leg stretch → the leg line is continuous, `assumed_m` ≈ hidden length; hidden face of a panel →
  panel `assumed: true` with the neighbours' pattern; a monopole cloud (from `_pole_cloud`) → `failed` "not a lattice
  tower".

### Task 6 · Members and acceptance on TWR-002
- Tests: every params item has members with its `ref`; assumed members flagged; refit identical.
- Scratchpad: TWR-002 photo cloud (`L.npy`) with `noisy=True` → 3 legs, height ≈ 28–30 m, face width plausible,
  panels, head frame with antenna tiers ≈ 23 and 26 m; plots of members over the points. Fix with a synthetic test
  reproducing any problem.
- Commit after each of Tasks 2–6.

## Part 2 — Generic layer (`app/cad_generic.py`, `generic-1`)

### Task 7 · Ground, vegetation, clusters
- Scene generator extension: `_scene(...)` = a structure cloud + cabinets, a fence, a post, dome trees (green and
  brown), ground.
- Tests: no shape from ground or trees; clusters at the cabinets, fence and post.

### Task 8 · Shapes
- Tests: cabinet → `box` (size ±0.1 m), fence → `plate`(s), post → `tube`, lattice braces → `bar`s split into straight
  segments; deterministic.

### Task 9 · Precedence and classes
- Tests: no generic shape on a recognised member; `class` from photo detections is added by the API (Task 11).
- TWR-001 scratchpad check: compound cabinets as boxes, no trees.

## Part 3 — Server

### Task 10 · Tower type, one job, `cad_scenes`
- `CadScene` table; `POST /models/{id}/fit-structures` body `{tower_type}` (default from inspection / site);
  `quality.structures_fit.tower_type`; inspection gets the type when it has none (monopole / lattice).
- Worker `fit_structures`: recognition by type (`structure_fit` / `lattice_fit` / none), then the generic layer with
  the structure positions; returns `{fitter_version, structures, scene}`.
- `_fit_apply` stores the scene (replaces the model's) and lattice fits as structures (kind `lattice`).
- Tests (fake worker): type from the request / inspection / site; scene stored and returned by
  `GET /models/{id}/structures` with photo classes; type Other → scene only.

### Task 11 · Lattice change rules
- `structure_compare.compare` dispatches on `kind`; lattice rules per spec §5, `check` kind for patterns, assumed items
  skipped; monopole vs lattice → not compared ("measured as another tower type").
- Tests per rule just under / over.

## Part 4 — 3D Twin

### Task 12 · Dialog, layers, lattice inspector
- `api.ts` types (`scene`, `plate`, lattice params, `check`); fit request body.
- Generate CAD dialog: tower type (preselected) + source; always shown.
- `StructureLayer`: generic scene members (light grey), assumed members dashed / translucent, `plate` geometry; layer
  switches Recognised / Generic / Assumed in the CAD toolbar.
- `StructurePanel`: lattice inspector; "Other shapes" section.
- tsc + build; commit.

## Part 5 — End to end and rollout

### Task 13 · Local end to end
- Local model 2 (TWR-002, photos) with type Lattice; local model 3 (TWR-001, LiDAR) with type Monopole: values,
  scene, inspector via the API; the user checks the twin.

### Task 14 · Deploy (asks first), restart the GPU worker, Generate CAD on production.
