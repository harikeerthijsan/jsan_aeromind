# Ladders, RRUs, cabinets and compound fences — implementation plan

Spec: `docs/superpowers/specs/2026-12-08-structure-ladders-rrus-compound-design.md` (approved 2026-12-08).
Builds on `2026-12-07-structure-cad-change-tracking.md` (Tasks 1–13 done; its Tasks 15–16, deploy and production
refit, are folded into Tasks 12–13 here).
TWR-001 cloud for acceptance (not in the repo): yesterday's scratchpad
`D--tower-vision-starter-tower-vision-backend/e9aaef40-…/scratchpad/twr001/` (`P.npy`, `C.npy`, `fused.ply`);
today's views and `poles.json` (each pole's base and ground) are in this session's scratchpad.

## Ground rules

Same as yesterday's plan:
- **Test first** for backend tasks: write the test, see it fail, implement, see it pass, commit only the task's files.
  Run from `backend/` with `.venv\Scripts\python.exe -m pytest tests.py -k <name> -q`.
- `app/structure_fit.py` is worker-only (scipy); `app/structure_compare.py` and `main.py` stay scipy-free.
- `git status` before touching shared frontend files; another agent may be editing them.
- Compact style, named constants at the top of the module, comments that say why.
- **Bearings in the new test-helper arguments are compass bearings** (0° = north, clockwise), unlike the old `box`
  argument (counter-clockwise from east). Say so in the helper's docstring.

---

## Part 1 — Fitter (`app/structure_fit.py`)

### Task 1 · Test helper: ladder, RRUs, cabinets, fence, wider ground

Files: `backend/tests.py`.
- `_pole_cloud` gains (all optional): `ladder=(bearing, z0, z1, width, offset, pitch)` → two rails (Ø 5 cm) and rungs
  every `pitch`; `rrus=[(bearing, z0, z1, width, depth)]` → closed boxes against the shaft surface;
  `cabinets=[(e, n, w, l, h, yaw)]` → closed boxes on the ground (metres east/north of the base); `fence=(corners,
  height, gaps)` → posts every 2.5 m and mesh panels (points on vertical planes, sparse) along each side, minus gaps
  `[(side, from, to)]`; `ground_r=6` → radius of the ground disc (tests with ground items use 12).
- No new behaviour yet; the existing structure tests still pass (`-k structure`). Commit with Task 2.

### Task 2 · Ladders

1. Tests (fail first):
   - `test_structure_fit_ladder`: `ladder=(190, .3, 12.5, .42, .17, .30)` → one item in `params['ladders']`, bearing
     ±5°, z0/z1 ±0.15 m, width ±0.08 m, `rung_pitch` ±0.03 m; **no** `runs` entry within 20° of 190°.
   - `test_structure_fit_cable_is_not_a_ladder`: `cable_at` only → `ladders == []`, the cable still in `runs`.
   - `test_structure_fit_ladder_into_open_head`: open head (antennas) + ladder up to the top → ladder z1 within 0.2 m
     of the head's top.
2. Implement `_ladders(Q, z, c0, slope, taper, top)` called from `fit_one` before `_attachments`; it returns the
   ladders and a mask of their points, which `_attachments` excludes (new `exclude` argument). Band: 0.05–0.35 m
   off the surface, 0.3–0.6 m wide in metres (angular width × radius), ≥ 2 m tall; rungs: autocorrelation of the
   band's per-3 cm counts with a peak at 0.25–0.40 m. Searches up to `top` (into the head), not `shaft_top`.
3. Pass; full `-k structure` passes. Commit "Structure fitter: ladders".

### Task 3 · RRUs

1. Tests:
   - `test_structure_fit_rru_ring`: 8 RRUs round the pole at 12.0–12.5 m (every 45°, 0.3 × 0.2 m) under an open
     head → 8 `rrus`, bearings ±5°, no collar between 11.9 and 12.6 m.
   - `test_structure_fit_single_rrus_and_boxes`: two RRUs on the shaft at 11 m + the old `box` (0.8 m tall, 0.36 m
     deep, 60° wide) → 2 RRUs, the box stays in `attachments`.
   - `test_structure_fit_collar_is_not_rrus`: the old `collar` → still one collar, no RRUs.
2. Implement in `_attachments`: before deciding collars, split each collar candidate's band by angular gaps
   (≥ 2 empty cells); if it splits into ≥ 2 parts that each pass the RRU size rule, they are RRUs, not a collar.
   Each box that passes the size rule (width 0.2–0.6 m in metres, height 0.3–0.9 m, depth 0.1–0.4 m) is an RRU
   (`{bearing, distance, z0, z1, width, depth}`, distance = surface radius + depth / 2). Inside an open head, blobs
   between the mast and the antennas' distance that pass the rule are RRUs too.
3. Pass, commit "Structure fitter: RRUs".

### Task 4 · Compound fence — DROPPED 2026-12-08 (not found reliably on TWR-001; the user chose to leave it out)

1. Tests:
   - `test_structure_fit_compound_fence`: square fence 6 m side turned 30°, 2.4 m tall, one gap (side 1, 1.0–2.5 m)
     → `fence.corners` ±0.15 m (any starting corner, same order), height ±0.1 m, one gap ±0.2 m.
   - `test_structure_fit_open_fence_is_none`: three sides only → `fence is None`.
   - `test_structure_fit_no_fence`: no fence → `None`.
2. Implement `_fence(points_all_nonfoliage, base, ground)` in `fit()` after the poles are fitted (it needs every
   pole's base): 0.10 m plan cells with ≥ 1 m vertical span between 0.3 and 3 m and no flat top; deterministic
   RANSAC lines (fixed seed, up to 8 lines, each ≥ 2 m of cells); choose four lines whose intersections form a
   convex quadrilateral with sides 2–25 m enclosing the base; height = 95th percentile; gaps = stretches > 1 m
   along a side with no cells. A fence enclosing two poles goes to the nearer.
3. Pass, commit "Structure fitter: compound fence".

### Task 5 · Cabinets

1. Tests:
   - `test_structure_fit_cabinet`: cabinet (−3, 2, 1.5 × 2.0 × 2.5, yaw 33°) → one cabinet, centre ±0.1 m, sizes
     ±0.1 m, yaw ±5° (mod 180).
   - `test_structure_fit_bush_and_fence_are_not_cabinets`: `bush=True` + fence → `cabinets == []`.
   - `test_structure_fit_cabinet_belongs_to_its_compound`: two poles 12 m apart, fence round pole 2, a cabinet inside
     it but closer to pole 1 → on pole 2.
2. Implement `_cabinets(...)` in `fit()`: non-foliage points 0.3–3 m above ground within 10 m, minus within 1.2 m of
   any pole's axis and minus fence cells (+0.15 m); 0.15 m plan-cell clusters; flat top (spread of the 90th–99th
   height percentiles < 0.15 m), footprint 0.4–3 m per side; minimum-area rectangle (convex hull, rotating
   calipers); yaw = bearing of the long side mod 180; ownership by fence then nearest pole.
3. Pass, commit "Structure fitter: cabinets".

### Task 6 · Members, version and determinism

1. Tests:
   - `test_structure_fit_new_members`: every ladder / RRU / cabinet / fence item has members whose `ref` names it;
     ladder: 2 rail polylines + rungs; fence: one `panel` per side segment (gaps left out); cabinet box bottom at the
     ground.
   - `test_structure_fit_is_deterministic` extended to a cloud with all new items.
   - `FITTER_VERSION == 'monopole-3'`.
2. Implement in `_members` (and a `_ground_members` for fence and cabinets); bump `FITTER_VERSION`; update the
   module docstring.
3. Full suite `pytest tests.py -q` passes. Commit "Structure fitter: ladder, RRU, cabinet and fence members (monopole-3)".

### Task 7 · Acceptance on TWR-001 (not committed)

Scratchpad script: `structure_fit.fit` on the TWR-001 cloud with its seeds. Expect the spec §1 table: ladders A
~205–240°, B ~335–360°, C ~165–210° (C into the head); RRUs A ≈ 8, B ≈ 2, C the shaft units (±1); cabinets A 2–3,
B 1; fences A (rectangle) and C (turned square), none at B; second run identical; shaft, lean and antenna values
unchanged from monopole-2 (same within 1 mm). Plot plan + unrolled views with the fitted items over the points.
Anything wrong → a synthetic test reproducing it, fix, re-run (Tasks 2–6 files).

## Part 2 — Server

### Task 8 · Change rules (`app/structure_compare.py`)

1. Tests (one per rule, just under / just over): ladder z0/z1 0.29 / 0.31 m; ladder unmatched → added / removed;
   RRU bearing 4.9 / 5.1°, z 0.14 / 0.16 m, removed; cabinet centre 0.29 / 0.31 m, side 0.14 / 0.16 m, removed;
   fence corner 0.29 / 0.31 m, new gap 0.9 / 1.1 m, fence removed; same params → no changes.
2. Implement in `THRESHOLDS` + `compare()` with `_pair` / `_parts`, like antennas.
3. Pass, commit "Structure change rules: ladders, RRUs, cabinets, fence".

### Task 9 · Photo confirmation (`app/main.py`)

1. Tests:
   - `test_model_structures_photo_confirmation`: model with `transform`, a fit with one RRU and one cabinet, a
     `RegistrationCandidate` `rru` at the RRU's position (in viewer units) → RRU `type.source == 'photos'`,
     `detections == evidence_count`; cabinet `shape`.
   - a `rejected` candidate → `shape`; no transform → all `shape`.
2. Implement in the `GET /api/v1/models/{id}/structures` builder: inverse transform (numpy is on the server), item
   positions from params (+ structure base and ground), class map and distances from the spec §4. Annotate
   `fit.params.{rrus,cabinets,ladders}[i].type` and `fit.params.fence.type` in the response only.
3. Pass, full suite, commit "Structures API: photo detections confirm ladders, RRUs, cabinets and fences".

## Part 3 — 3D Twin

### Task 10 · Types and CAD layer

Files: `frontend/src/api.ts`, `frontend/src/StructureLayer.tsx`. (`git status` first.)
- `StructureMember` gains `{type:'panel';p0:number[];p1:number[];h:number}`; `StructureParams` gains `ladders`,
  `rrus`, `cabinets`, `fence` and the optional `type` badge.
- Layer: panels as translucent planes (double-sided), RRU boxes darker grey (ref starts with `rrus[`), everything else
  as today; compare colouring unchanged.
- `npx tsc -b --noEmit`, `npm run build`. Commit "3D Twin: ladders, RRUs, cabinets and fence in the CAD layer".

### Task 11 · Inspector sections

Files: `frontend/src/StructurePanel.tsx` (+ `twin-classes.css` if needed).
- Sections Ladders / RRUs / Compound with values and **✓ photos (n)** / **shape only**; clicking an item selects its
  `ref` (highlight in the layer).
- tsc + build. Commit "3D Twin: ladders, RRUs and compound in the Structure inspector".

## Part 4 — End-to-end and rollout

### Task 12 · Local end-to-end

1. Refit local model 3 (`api_check.py refit 3` against the backend on :8001).
2. Rebuild the edited second survey from the new fits (`drop_survey2.py`, then `local_survey2.py` updated: one RRU
   removed, one cabinet moved 0.5 m, a fence gap added) → `api_check.py compare 4` lists exactly those three.
3. Browser check of CAD mode, inspector and Compare: the extension's Chrome could not reach this PC's localhost on
   2026-12-08, so the user checks (or reconnects the extension).

### Task 13 · Deploy and production refit (asks first)

Full suite, tsc, build → push → `railway up` from a clean `git archive HEAD` export → restart the GPU worker →
**Refit structures** on production model #27 (needs a valid production login) → check in the twin.
