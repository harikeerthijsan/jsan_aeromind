# Ladders, RRUs, cabinets and compound fences in structure CAD models — design

Date: 2026-12-08 · Status: approved 2026-12-08; **amended the same day: compound fences dropped** (see below)

> **Amendment (2026-12-08): no fences in this version.** On TWR-001 the compound fences are seen from the drone mostly as
> their top rail, and trees hide whole sides of pole A's and pole C's compounds; shrubs in shadow are as grey as the
> metal. Closed four-sided outlines, visible straight runs (option chosen first), a thin-cell line search, a Hough search
> on the occupancy image, the cleared compound interior and projections along the compound's axes all failed on the real
> cloud. The user decided to leave fences out. Everything below about `fence`, its members, its change rule and its
> photo confirmation is out of scope; the work in progress is kept outside the repo. Ladders, RRUs and cabinets stand.
Extends: `2026-12-07-structure-cad-change-tracking-design.md` (referred to below as "the structure spec").

## 1. Purpose

The structure fitter (`monopole-2`) models each monopole's shaft, head, antennas, collars, generic boxes and vertical
runs. A drone photo of TWR-001 shows more that matters for an inspection: **climbing ladders, RRUs, ground cabinets
and the compound fence**. This version finds them in the LiDAR, measures them, draws them in the 3D Twin CAD view and
tracks them between surveys like the other parts.

Approach (chosen in conversation, option 1 of 3): **the LiDAR finds and measures; photo detections confirm the type**.
Geometry and change tracking come only from the scan (repeatable, measured). Where the inspection's photo detections
have been placed in 3D (`registration_candidates`), an item that matches one gets a confirmed type; without photos it
keeps the type its shape and position give.

### Findings on TWR-001 (check, 2026-12-08)

Local copy of production model #27 (model 3), unrolled and sliced views of the cloud. Pole A/B/C are west→east; in
the user's photo they are far / middle / near.

| | Pole A | Pole B | Pole C |
|---|---|---|---|
| ladder (rungs visible) | ~205–240°, ground → ~11 m | ~335–360°, ~3 → 12 m | ~165–210°, ground → ~13 m (into the head) |
| RRUs | ring of ~8 units at 12–13 m under the antennas | 2 units at ~11.6–12.1 m (~65°, ~260°); a larger box at 8.8–10.4 m | units on the shaft at ~10.5–11.5 m (~0–30°, ~330–360°) |
| cabinets | 2–3 inside the compound | 1, ~2 × 1.5 m, ~2.5 m tall, next to the pole | 1 south of the compound, near the scan edge |
| compound fence | rectangle | none (only a field fence) | palisade square, turned ~45° |

Today these come out wrong: ladders as `cable` runs, pole A's RRU ring as one 2 m `collar`, pole A's base cabinet and a
bush as one `box`; fences and free-standing cabinets are not looked for.

### Success criteria

- On TWR-001 the fitter finds the three ladders, the RRUs and cabinets in the table above (counts within ±1 for RRUs),
  pole A's and pole C's fences and no fence at pole B; the user agrees it matches the photo.
- Refitting gives identical results.
- Change tracking reports a removed RRU, a moved cabinet and a new fence gap, and nothing for refits of the same model.
- All existing structure tests still pass.

### Out of scope (this version)

Fences that are not four-sided · gates · fence type (palisade / mesh) · cable trays · microwave dishes · RRU make and
model · which antenna an RRU serves · cabinets further than 10 m from a pole · lattice towers (unchanged).

## 2. Data model

No new tables. The fit's `params` gain four items; `FITTER_VERSION` becomes `monopole-3`. Lengths in metres; heights
above the structure's `ground_z`; bearings are compass degrees round the pole (0° = grid north, clockwise). **Plan
positions of ground items are metres east / north of the pole's base** (not model coordinates), so two surveys with
different origins compare directly.

```json
{"ladders": [{"bearing": 190.0, "z0": 0.3, "z1": 13.0, "width": 0.42, "offset": 0.17, "rung_pitch": 0.30}],
 "rrus": [{"bearing": 64.0, "distance": 0.42, "z0": 11.6, "z1": 12.1, "width": 0.30, "depth": 0.18}],
 "cabinets": [{"center": [-3.1, 2.2], "size": [1.5, 2.0, 2.5], "yaw": 33.0}],
 "fence": {"corners": [[-3.0, -3.1], [3.2, -3.0], [3.1, 3.0], [-3.1, 2.9]], "height": 2.4,
           "gaps": [{"side": 2, "from": 1.2, "to": 2.6}]}}
```

- `ladders[].offset`: distance from the shaft surface to the ladder's plane; `width`: rail to rail.
- `rrus[].distance`: from the axis to the unit's centre (on the shaft, under the head, or between mast and antennas).
- `cabinets[].size`: `[width, length, height]`; `yaw`: compass bearing of the length side.
- `fence`: `null` when the pole has no compound fence. `corners` in order round the compound; `gaps[].side` is the
  index of the side starting at that corner, `from`/`to` metres along it.

Generic `attachments` (boxes), `collars` and `runs` stay for whatever matches none of the new kinds.

### Geometry members

As in the structure spec (model-local metres, `ref` naming the `params` item):

- ladder → two `polyline` rails and one `polyline` per rung (`ref: "ladders[i]"`)
- RRU → `box` (`ref: "rrus[i]"`)
- cabinet → `box` standing on the ground, `bearing` = its `yaw` (`ref: "cabinets[i]"`)
- fence → one `polyline` per post, the top rail as a `polyline`, and per side a new member type
  **`panel`** `{"type": "panel", "p0": [x,y,z], "p1": [x,y,z], "h"}` (a vertical rectangle from p0 to p1, h tall);
  gaps are left out of the panels (`ref: "fence"`).

### Type confirmation (not stored)

Each new item in the API response carries `"type": {"source": "photos" | "shape", "detections": n}` (§4).

## 3. Fitting (`app/structure_fit.py`, worker only)

All thresholds are named constants at the top of the module, like the existing ones.

1. **Ladders**, in the existing unrolled (bearing × height) grid of off-surface points:
   a band **0.05–0.35 m** off the surface whose angular width corresponds to **0.3–0.6 m** at that height's radius,
   occupied over **≥ 2 m** of height. Rungs: the band's point count per 3 cm of height has a dominant period of
   **0.25–0.40 m** (autocorrelation peak). A band with rungs is a ladder; the existing run rules then only look at
   what is left (cables are narrower and have no rungs; pegs are a single line with gaps). The ladder may continue
   into the head (pole C).
2. **RRUs**: the off-surface blobs on the shaft and in the head are split into units: rings (pole A) are cut at
   angular gaps in their occupancy. A unit **0.2–0.6 m** wide, **0.3–0.9 m** tall and **0.1–0.4 m** deep, on the
   shaft, under the head or between the mast and the antennas (inside the antennas' distance) is an RRU. Collars are
   decided after RRUs, so a ring of separate units is no longer a collar.
3. **Cabinets**: points **0.3–3.0 m** above ground within **10 m** of the pole, foliage, the pole (within 1.2 m of the
   axis) and the fence (step 4) removed, clustered at 0.15 m. A cluster with a flat top (90th–99th percentile height
   spread < 0.15 m) and a footprint of **0.4–3 m** per side gets a minimum-area oriented rectangle.
4. **Compound fence**: plan-view cells (0.10 m) whose points span **≥ 1.0 m** vertically between 0.3 and 3.0 m above
   ground and are thin (no flat top). Line segments are found with a deterministic RANSAC; four lines that form a
   quadrilateral **enclosing the pole**, each side 2–25 m, are the fence. Height = 95th percentile of the fence
   points' heights. A gap is a stretch **> 1.0 m** along a side with no fence cells.
5. **Ownership**: a cabinet inside another pole's fence belongs to that pole; otherwise to the nearest pole. A fence
   that encloses two poles is recorded on the nearer one only.
6. Determinism: fixed RNG seeds, sorted outputs (ladders and RRUs by bearing, cabinets by distance from the pole), so
   a refit is identical.

`fit()` already receives the whole cloud, so the 10 m search needs no change to the task's payload.

## 4. Photo confirmation (`app/main.py`, at read time)

In `GET /api/v1/models/{id}/structures`, the model's own `registration_candidates` (if any) are moved from viewer
units to model-local metres with the inverse of `quality.transform`, then matched to the fit's items:

| item | candidate class | within |
|---|---|---|
| RRU | `rru` | 0.5 m of its centre |
| cabinet | `cabinets` | 1.0 m of its centre |
| ladder | `ladder` | 0.5 m of its centre line |
| fence | `Security Fence` | 1.0 m of a side |

Candidates with status `rejected` are ignored. `type.source = "photos"` when at least one matches, with the number of
detections behind them; otherwise `"shape"`. Nothing is stored, so items become confirmed as soon as 3D box placement
for the model finishes, without a refit. Candidates of other models (e.g. a photogrammetry model of the same
inspection) are not used: their frames differ.

## 5. Change rules (`app/structure_compare.py`)

Added to `THRESHOLDS`, applied like the existing ones (just under → no change, just over → change):

| item | matched by | counts as a change when |
|---|---|---|
| ladder | bearing within 20° | bottom or top moves > 0.30 m; unmatched → added / removed |
| RRU | bearing within 15° and height within 0.30 m | moves > 5° round the pole or > 0.15 m up/down; unmatched → added / removed |
| cabinet | centres within 0.75 m | centre moves > 0.30 m or a side changes > 0.15 m; unmatched → added / removed |
| fence | (one per pole) | a corner moves > 0.30 m; a new gap > 1.0 m; fence added / removed |

Comparisons only use fits of one fitter version, so surveys fitted with `monopole-2` need a refit before they compare
with `monopole-3` ones (already explained in the API's `previous` reason).

## 6. 3D Twin

- `StructureLayer.tsx`: draws the new members: ladder rails and rungs as lines; RRUs as boxes in a darker grey than
  other boxes; cabinets as boxes; the fence as post and top-rail lines with translucent panels (gaps open). The new
  `panel` member type is added to `StructureMember` in `api.ts`. Compare colours unchanged (amber changed, green
  added, red removed).
- `StructurePanel.tsx` inspector: sections **Ladders** (bearing, bottom–top, width), **RRUs** (count, then bearing,
  height, size each), **Compound** (fence size, height and gaps; cabinets with size). Each item shows
  **✓ photos (n)** or **shape only**. Clicking an item highlights its members.
- `DigitalTwin.tsx` / `Reconstruction.tsx` are not expected to change; `git status` first if they must.

## 7. Errors

| situation | behaviour |
|---|---|
| no ladder / RRU / cabinet found | empty list; no error |
| no closed four-sided fence round the pole | `fence: null` |
| fence or cabinet cut by the scan's edge | fence not found (not enclosing); cabinet kept only when its footprint rule holds |
| no registration candidates | every item `type.source = "shape"` |
| candidates without `quality.transform` | confirmation skipped |

## 8. Testing and rollout

- **Fitter tests** (synthetic clouds, `tests.py`, test first): the `_pole_cloud` helper gains `ladder=(bearing, z0, z1,
  width, offset, pitch)`, `rrus=[(bearing, z0, z1, w, d)]`, `cabinets=[(cx, cy, w, l, h, yaw)]`,
  `fence=(corners, height, gaps)`:
  ladder found with bearing ±5°, ends ±0.15 m, pitch ±0.03 m, and no `cable` run left in its place; a cable alone is
  not a ladder; a ring of 8 RRUs gives 8 RRUs and no collar; a cabinet gives size ±0.1 m and yaw ±5°; a bush is not a
  cabinet; a four-sided fence with one gap gives corners ±0.15 m and the gap ±0.2 m; an open (three-sided) fence gives
  `null`; two runs identical.
- **Change rule tests**: each new rule just under / just over its threshold; added / removed for each kind.
- **Server test**: a registration candidate `rru` near a fitted RRU gives `type.source = "photos"`; a `rejected` one
  does not.
- **Acceptance on TWR-001** (scratchpad script, not committed): the table in §1; a second run identical.
- **Local end-to-end**: refit local model 3; CAD view shows ladders, RRUs, cabinets and fences on the three poles;
  rebuild the edited second survey (one RRU removed, one cabinet moved 0.5 m, a fence gap added) and check Compare
  and the CSV list exactly those.
- **Rollout**: with the structure spec's pending deploy (Task 15): Railway deploy from a clean export, GPU worker
  restart, **Refit structures** on production model #27 (needs a valid production login).
