# Generic CAD layer and lattice tower recognition — design

Date: 2026-12-09 · Status: approved in conversation, awaiting written-spec review
Builds on: `2026-12-07-structure-cad-change-tracking-design.md` (structures, fits, change tracking),
`2026-12-08-structure-ladders-rrus-compound-design.md` (monopole parts, `monopole-3`) and
`2026-12-08-generate-cad-any-cloud-design.md` (Generate CAD button, LAS or photo clouds, `monopole-4`).

## 1. Purpose and scope

Today **Generate CAD** only produces CAD for monopoles: TWR-002 (a three-legged lattice tower) comes out as "no
monopole found". The user wants CAD for lattice towers too, and asked whether every tower type needs its own script.
Agreed answer: **two layers**, both built from the point cloud (LAS or photos):

1. **Generic layer** — models whatever man-made shapes the cloud contains (tubes, bars, plates, boxes), for any
   structure type. It does not know what a part *is*.
2. **Recognition layer** — per tower family, knows the structure: names the parts, measures them, completes hidden
   parts, tracks changes. Monopole (exists) and **lattice (new)**.

The tower type chosen at upload (or the site's type) tells the recognition layer what to look for; the user can change
it in the Generate CAD dialog. A type without a recogniser (rooftop, camouflaged, other) still gets the generic layer.

Decisions taken in conversation:

- Lattice v1: **structure + equipment** (legs, face width / taper, height, lean, twist, sections, platforms, bracing
  panels with their pattern; antennas, dishes, RRUs typed by photo detections).
- Generic layer: **view + base for editing**; not compared between surveys.
- Generic coverage: **structures + compound** — everything man-made within 15 m of each structure (tower, equipment,
  cabinets, fences, posts); ground, trees and bushes left out (they stay visible as points).
- Lattice gaps: **completed and marked `assumed`** (legs continued, panels repeated, a hidden leg completed); assumed
  parts are drawn differently and never counted as changes.
- Generic shapes are extracted with **numpy / scipy only** (no Open3D).

### Success criteria

- TWR-002 (photo cloud): Generate CAD with type Lattice gives a three-legged lattice tower of the right height
  (±0.3 m against the cloud), face width per section, bracing panels, the head frame and the antenna tiers; hidden
  stretches appear as assumed parts.
- TWR-001 (LiDAR, three monopoles): unchanged monopole results (`monopole-4` values identical), plus a generic layer
  showing the compound's cabinets and other man-made shapes, without the trees.
- Synthetic scenes: lattice values within the tolerances of §6; generic parts found at the right places; nothing from
  trees or ground.
- Refitting gives identical results; all existing tests pass.

### Out of scope

The CAD editor (part 4: generic parts are its base) · guy wires of guyed masts · member-by-member defect detection
(bent / missing single braces) · comparing generic parts between surveys · lattice towers with more than 4 legs ·
rooftop / camouflaged recognisers.

## 2. Flow

- **Generate CAD dialog** (`StructurePanel.tsx`): besides the source (LAS / photos, as today) it always shows
  **Tower type: Monopole · Lattice · Other**, preselected from the inspection's `tower_type` (chosen at upload:
  `lattice` / `monopole`), else the site's `tower_type` (`Lattice`, `Monopole`, `Guyed mast` → Lattice, others →
  Other). The dialog appears even when there is a single source, so the type is always confirmed.
- `POST /api/v1/models/{id}/fit-structures` gains a body `{"tower_type": "monopole" | "lattice" | "other"}` (optional;
  default as above). The chosen type is stored on the model's `quality.structures_fit.tower_type` and, when the
  inspection has none and the type is Monopole or Lattice (the only values an inspection takes), on the inspection, so
  detection uses the same choice.
- One worker job (`fit_structures`, as today, payload gains `tower_type`) runs: the generic layer over the compound,
  then recognition per structure for the type (monopole fitter, lattice fitter, or none). Photo models are scaled and
  placed on the map first, as today.

## 3. Generic layer (`app/cad_generic.py`, worker only)

Input: the cloud in the fit frame (metres, z up), the structure positions found by recognition (or, for type Other,
tall narrow clusters found like `structure_fit._find`), and colours.

1. **Area**: points within 15 m (horizontally) of any structure; 5 cm voxel thinning.
2. **Ground**: per 1 m cell, points within 0.25 m of the cell's 5th height percentile are ground (smoothed over
   neighbours); removed.
3. **Vegetation**: foliage colour (as the fitters), plus *roughness*: in 0.3 m neighbourhoods, points that form no
   line, plane or compact solid (local PCA: all three eigenvalues similar and the neighbourhood sparse) are removed.
4. **Clusters**: connected components at 0.12 m (scipy `cKDTree`), clusters under 50 points dropped.
5. **Shapes** per cluster (local PCA of the whole cluster, then split if needed):
   - *linear* (λ1 ≫ λ2): a **tube** (fitted radius ≥ 4 cm, e.g. a pole or a leg) or a **bar** (thinner: a brace,
     rail, post); long bent clusters are split into straight segments by iterative RANSAC lines (lattice members);
   - *planar* (λ2 ≫ λ3): a **plate** (oriented rectangle; fence panels, platform floors, walls of a shelter);
   - *compact*: a **box** (oriented minimum box; cabinets, equipment).
   Fixed RNG seeds; results sorted by position, so a refit is identical.
6. **Classes from photos**: as `PHOTO_CONFIRMS` today, a 3D-placed photo detection of a known class
   (sector antenna, RRU, dish, cabinets, ladder, security fence) on a shape gives it that class, with the count.
7. **Precedence**: a generic shape lying on a recognised member (within 5 cm of its surface / inside its box) is
   dropped: the recognised part draws it.

Output: `{"version": "generic-1", "members": [...]}`; members use the existing member types (`frustum` for tubes and
bars, `box` for boxes) plus a new **`plate`** `{"type": "plate", "center", "size": [w, h, thickness], "normal",
"up"}`; each member has `id`, `kind` (`tube` | `bar` | `plate` | `box`) and optional `class`.

### Storage

New table `cad_scenes`: `id`, `model_id` (FK, one per model; a refit replaces it), `version`, `source`
(`lidar` | `photos`), `frame` (JSON, fit metres → viewer, as `structure_fits.frame`; null for LiDAR models, which use
the model's transform), `members` (JSON), `stats` (JSON: counts per kind, points used), `created_at`.
`GET /api/v1/models/{id}/structures` returns it as `scene` (classes from photos added on reading, as for fits).

## 4. Lattice recognition (`app/lattice_fit.py`, worker only, fitter `lattice-1`)

Per structure position (from the photo seeds, or found: a tall cluster whose slices show 3–4 corner groups):

1. **Ground and height** as the monopole fitter; height = top of the structure points (including the head frame and
   lightning rod).
2. **Slices** every 0.25 m: points of the slice clustered at 0.15 m; the leg candidates are the 3 or 4 clusters
   furthest from the slice centre that form a near-regular triangle / square (angles within 20°).
3. **Legs**: robust lines (Theil–Sen, as the monopole axis) through each leg's slice centres, per **section** — a
   section ends where a leg's direction changes by more than 1° (the tower's taper break). Leg count = the mode over
   the slices.
4. **Axis, lean, twist**: the centroid of the legs per slice → a line → lean (mm/m and direction, like monopoles,
   `uncertain` when fewer than 70 % of the slices show all legs); twist = rotation of the leg pattern from base to top.
5. **Face width**: per section, distance between neighbouring legs at its bottom and top.
6. **Panels**: on each face (the plane through two neighbouring legs), point density between the legs by height:
   horizontals are density peaks across the full width; between two horizontals the diagonal pattern is read from
   where the points cross the face (X: both diagonals; K: meeting at mid-height of a leg; single diagonal; else
   unknown). Panel = `{z0, z1, pattern, faces_seen}`.
7. **Platforms and head frame**: heights where points spread beyond the leg envelope all round (a ring / grating
   layer), with their outline (circle or polygon) and width; the head frame is the stretch above the last panel where
   the outline widens.
8. **Equipment**: clusters outside the leg envelope on the head or legs (not platforms, not braces): bearing from the
   axis, height range, size; typed by photo detections (sector antenna, RRU, microwave dish), else `unknown`.
9. **Assumed parts**: a leg's line continues through slices where its points are missing; a face / panel without
   points copies the pattern of the panels above and below on that face; a cross-section missing one leg completes it
   from the others (regular polygon). Each such item carries `assumed: true`; its members are drawn dashed / lighter.
10. **Status**: `failed` "not a lattice tower" when fewer than 40 % of slices show 3–4 leg groups; `partial` when
    under 60 %.

`params` (lengths in metres, heights above ground, bearings compass degrees):

```json
{"kind": "lattice", "height": 30.2, "legs": 3, "lean": {"mm_per_m": 2.1, "direction_deg": 140, "uncertain": false},
 "twist_deg": 1.5,
 "leg_lines": [{"bearing": 0.0, "base": [1.40, 0.10], "top": [0.62, 0.05], "assumed_m": 1.2}],
 "sections": [{"z0": 0, "z1": 12.0, "face_w0": 3.4, "face_w1": 2.6}],
 "panels": [{"z0": 0.5, "z1": 2.9, "pattern": "X", "faces_seen": 3, "assumed": false}],
 "platforms": [{"z": 21.4, "shape": "triangle", "width": 3.1}],
 "head": {"z0": 21.0, "z1": 28.5, "width": 3.2},
 "equipment": [{"class": "sector_antenna", "bearing": 30, "z0": 22.4, "z1": 24.0, "size": [0.45, 0.2, 1.6], "distance": 1.6}],
 "coverage": {"slices_with_all_legs_pct": 72}}
```

Geometry: legs as `frustum` members per section (assumed stretches as separate members with `assumed: true`),
horizontals and diagonals as `polyline` members per panel and face, platforms as `ring` or `polyline`, head frame as
`polyline`, equipment as `box`; every member has its `ref` as today.

## 5. Change rules (`app/structure_compare.py`, lattice)

Same structure identity and same-source rule as monopoles. Compared only fits with `kind: lattice` and the same fitter
version:

| item | counts as a change when |
|---|---|
| height | \|Δ\| > 0.05 m |
| lean | \|Δ\| > 1.5 mm/m, or direction Δ > 20° while lean > 2 mm/m; uncertain → not comparable |
| face width (per section, matched by height) | \|Δ\| > 0.03 m |
| platforms | matched by height within 0.3 m; unmatched → added / removed |
| equipment | matched by bearing 15° and height 0.3 m; moved > 5° or > 0.15 m → changed; unmatched → added / removed |
| panel pattern | different pattern on a panel measured in both → `check` (a new kind: shown, not counted as a change) |

Assumed items are never compared. A monopole fit and a lattice fit of the same structure are not compared ("measured
as another tower type").

## 6. 3D Twin

- CAD mode gets layer switches **Recognised · Generic · Assumed** (all on by default): recognised members solid grey,
  generic members light grey with thin edges, assumed members dashed / 40 % opacity. Compare as today.
- Structure inspector for lattice: height, legs, lean, twist, sections (face widths), panels (pattern, assumed),
  platforms, equipment (with photo badges), coverage; change table as today (with `check` rows).
- Generic parts are listed in a collapsed "Other shapes" section (counts per kind and class); clicking a part shows
  its size.
- `git status` before touching `DigitalTwin.tsx` (another agent edits it).

## 7. Errors

| situation | behaviour |
|---|---|
| type Lattice, cloud shows no lattice | the structure is `failed` "not a lattice tower"; the generic layer is still made |
| type Monopole on a lattice tower | monopole fitter fails as today; generic layer still made; the note suggests Lattice |
| type Other | generic layer only; structures list says "no recogniser for this tower type" |
| sparse cloud (few points on members) | generic shapes only where clusters hold enough points; lattice `partial` |
| worker offline | queued, as today |

## 8. Testing and rollout

- **Synthetic scene generator** (`tests.py`): 3- and 4-leg lattice towers (taper break, X and K panels, a platform, a
  head frame with antenna boxes), cabinets, a fence, trees (dome-shaped, green and brown), ground; noise 7 mm or 30 mm;
  options to hide a leg stretch or a face.
- **Generic tests**: shapes found where the cabinets, fence and poles are (±0.1 m), kinds right, nothing from trees or
  ground; precedence (no generic duplicate of a recognised leg); refit identical.
- **Lattice tests**: leg count, face width per section (±0.03 m at 7 mm noise, ±0.06 m at 30 mm), height (±0.05 /
  ±0.1 m), lean (±0.5 mm/m), twist (±1°), panel patterns, platform height (±0.1 m), equipment bearings (±5°); hidden
  stretch → assumed member and completed leg; non-lattice → failed.
- **Change rule tests** per rule, just under / over; `check` for pattern; assumed items not compared.
- **API / UI**: tower type in the request and dialog; `scene` in the response; layer switches (tsc + build; the user
  checks in the browser).
- **Real data**: TWR-002 photo cloud (lattice), TWR-001 LiDAR (monopoles unchanged + generic compound), TWR-003 LiDAR
  on production if present.
- **Rollout**: as the earlier parts — backend tests → UI → local check → deploy from a clean export → restart the GPU
  worker → Generate CAD on production.
