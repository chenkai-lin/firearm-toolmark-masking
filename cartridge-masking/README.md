# cartridge-masking

Automatic masking of the primer region and firing-pin marks on fired cartridge-case
heads, in five layers, in a fixed order:

| Order | Layer | Colour |
|---|---|---|
| 1 | Breech-face impression | red |
| 2 | Aperture shear | green |
| 3 | Firing-pin shear | purple |
| 4 | Firing-pin impression | light blue |
| 5 | Firing-pin drag | blue arrow |

It works on **3D topography scans** (`.x3p`, NIST) and on **2D photographs**
(AFTE photos, NIST BF-S / BF-R photos). It is classical computer vision only, with no
trained model, so it runs on a laptop in about 2 s per sample, and every step
can be inspected.

It was developed on **9mm Luger** and then tested, as a generalisation test, on
**.40 S&W, .45 ACP, .380 ACP and .38 Special** (134 further samples, including a
revolver), see [Generalisation to other calibers](#generalisation-to-other-calibers-m5).

![NIST Fadul 4-2, 3D scan: original, masks, label map](../docs/figures/nist-fadul_ruger-p95_fadul-4-2_x3p_side_by_side.png)

---

## Quick start

The simplest way is one command in the repository root: `python start_here.py` (see the
root `README.md`). It creates a private environment, installs the pinned libraries,
runs the steps below on the sample data and compares the results with the author's
results. The commands below run each step by hand. This repository holds five NIST sample
files; the other files can be downloaded from the links in `docs/DATA_SOURCES.md`, and
`outputs/` is created by the scripts.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt          # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -e ".[dev]"

# 1. normalise every sample into one canonical frame
.venv/Scripts/python scripts/normalize_dataset.py --input ../cartridge-9mm-baseline --out ../cartridge-9mm-normalized --nist-photo-scale ignore
# 2. mask the 3D scans, then the photos
.venv/Scripts/python scripts/run_m2.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline --out outputs/m2
.venv/Scripts/python scripts/run_m3.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline --m2 outputs/m2 --out outputs/m3
# 3. numbered before/after sheets, evaluation against hand labels
.venv/Scripts/python scripts/review_sheet.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline
.venv/Scripts/python scripts/evaluate.py --annotations annotations --out outputs/m4
# tests
.venv/Scripts/python -m pytest -q

# other calibers (M5): same steps on the other pack, numbered sheets keep one numbering
.venv/Scripts/python scripts/normalize_dataset.py --input ../cartridge-images-v2-other --out ../cartridge-other-normalized
.venv/Scripts/python scripts/normalization_sheet.py --normalized ../cartridge-other-normalized --out ../cartridge-other-normalized/review_sheets
.venv/Scripts/python scripts/run_m2.py --normalized ../cartridge-other-normalized --dataset ../cartridge-images-v2-other --out outputs/m5/m2
.venv/Scripts/python scripts/run_m3.py --normalized ../cartridge-other-normalized --dataset ../cartridge-images-v2-other --m2 outputs/m5/m2 --out outputs/m5/m3
.venv/Scripts/python scripts/review_sheet.py --normalized ../cartridge-other-normalized --dataset ../cartridge-images-v2-other \
    --m2 outputs/m5/m2 --m3 outputs/m5/m3 --out outputs/m5/review --index ../cartridge-other-normalized/review_sheets/index.csv

# multi-scan fusion: one case, several scans (needs the run_m2 / run_m3 outputs above)
.venv/Scripts/python scripts/run_multiscan.py --normalized ../cartridge-9mm-normalized --m2 outputs/m2 --m3 outputs/m3 --out outputs/multiscan/9mm
.venv/Scripts/python scripts/run_multiscan.py --normalized ../cartridge-other-normalized --m2 outputs/m5/m2 --m3 outputs/m5/m3 --out outputs/multiscan/other
.venv/Scripts/python scripts/multiscan_report.py   # comparison table and step figure of the multi-scan fusion
```

`run_m2.py` / `run_m3.py` accept `--match <regex>` to process a subset. It rewrites the
summary and overview files of `--out`, so use a scratch folder for subsets.

Dependencies: NumPy, SciPy, OpenCV, scikit-image, Matplotlib and pandas, plus
pytest for the tests. Hand annotation additionally needs napari and PyQt6
(`pip install -e ".[annotate]"`). All of them are maintained by official
organisations.

## Data

`../cartridge-9mm-baseline` holds 35 files of fired **9mm Luger** cases. One
caliber keeps the primer size uniform (SAAMI Small Pistol, 4.432 mm).

| Set | Files | Role |
|---|---|---|
| NIST NRBTD, Fadul (2011), Ruger P95 | 6 x3p scans (3.125 µm/px) and 6 BF-S photos **of the same 6 cases** | development; the 3D result is the reference for the photos |
| AFTE Class Characteristic File Cards | 23 photos, 23 different firearms | generalisation test |

`../cartridge-images-v2-other` (generalisation test, M5) holds 134 non-9mm files:

| Set | Caliber | Files |
|---|---|---|
| AFTE photos | .40 S&W / .45 ACP / .380 ACP | 24 / 33 / 2 |
| NIST Kong, S&W Model 10-10 (**revolver**) | .38 Special | 12 cases × (BF-S photo, BF-R photo, x3p) |
| NIST Lightstone (2010), S&W 40VE Sigma | .40 S&W | 10 cases × (BF-S, BF-R, x3p) |
| NIST CTS 15-526, Glock | .40 S&W | 9 x3p |

**BF-S and BF-R are two 2D photos of the same case** in the same position, under side
light and ring light. NIST's 3DVM renderings of the x3p data are skipped.

---

## Method

### 1. Normalisation (`normalize.py`, `primer.py`)
Every sample is moved into one **canonical frame**: primer centred, primer
radius **R = 400 px**, on a 1280 x 1280 canvas. After this, every later
threshold is a fraction of R and works for every firearm, and for another
caliber through `calibers.py`.

- **Primer centre:** a radial-symmetry search. The common centre of the ring
  edges (case rim, primer gap, crater) is where image gradients point radially
  (after Loy & Zelinsky 2003). This is robust to letters, highlights and an
  off-centre firing-pin strike.
- **Primer edge:** the dark primer/pocket gap, fitted per angle with a RANSAC
  circle and iterated until the centre is stable. For 3D scans the edge is
  outside the measured area, so the SAAMI radius is used.
- **Photos:** illumination flat-field and CLAHE.
- **3D scans:** RANSAC plane levelling (after cmcR, Zemmels et al. 2023) and a
  hillshade with a fixed light direction.

### 2. 3D scans (`segment3d.py`, `shear.py`)
- **Firing-pin impression:** the central no-data blob (the crater walls are too
  steep for the confocal microscope), grown into measured steep walls. Its
  largest inscribed circle is the round crater.
- **Drag:** a localised elongation of the impression outline beyond the
  inscribed circle (per-degree excess profile).
- **Aperture region:** a star-shaped outline. On each of 720 rays from the
  crater centre, it ends where breech-face-like surface starts.
- **Aperture shear:** Hessian line evidence that is parallel to the drag axis
  and not tangential to the ring, on the side opposite the drag. Physical basis:
  unlocking moves the case along one axis; the protruding pin drags along it, and
  the aperture edge scrapes the opposite side. Without a drag, the axis is
  searched.

### 3. Photos (`segment2d.py`)
- **Impression:** for a sweep of thresholds, take the convex hull of the dark
  basin around the impression centre. Keep the threshold whose outline has the
  strongest "dark inside, bright outside" rim.
- **Drag:**
  - the same outline analysis as 3D, with a stricter threshold;
  - **or** a narrow black notch at the impression edge on the original photo.
    A deep drag channel is not lit under the coaxial light of the NIST
    microscope.
- **Aperture region:** the dark aperture-edge groove, traced by a closed
  polar dynamic-programming path within 0.30 R of the impression. When no ring
  is found, a conservative fallback is used.
- **Aperture shear:** the 3D detector, only opposite a detected drag (an axis
  search locks onto lighting artefacts on photos). The zone is searched inside
  and just outside the aperture outline.

### 4. Composition (`compose.py`)
Layers 1–4 are written into one label map in the layer order (a later
layer overwrites an earlier one where they meet). The drag arrow is drawn on
top. Colours were **measured on a reference figure** (hue and saturation per
layer), and the scan's brightness is kept, so the surface texture shows through
as in the specification.

## Assumptions

- **Purple and light blue follow the reference figure:** the round crater, where the
  arrow starts, is purple (3, "firing-pin shear"), and the elongated part
  towards the arrow tip is light blue (4, "firing-pin impression"). A crater
  **without** a drag is therefore entirely purple, so purple always means the
  same shape (author's decision, DEVLOG #28). This differs from the usual glossary
  meaning of the terms; it is a reading of the reference figure.
- **Green is drawn only with clear evidence:** on photos it is drawn only
  opposite a detected drag.
- **No interpolation:** no-data areas of 3D scans (crater walls, aperture
  edge) stay black. An interpolated crater would be invented (DEVLOG #26).
- **The primer is round:** the 9mm primer dimensions come from SAAMI.
  Micrometre values on photos are estimates (primer radius = SAAMI value).
- **x3p orientation:** rows are stored bottom-up (ISO 5436-2). They are flipped
  into image orientation, which was verified against the photos of the same
  cases.

## Results

### Hand-labelled evaluation (M4, `outputs/m4/`)
12 samples were labelled in napari (`scripts/annotate.py`): the 6 NIST 3D scans
and 6 AFTE photos chosen to include known problems (6, 7, 11, 12, 18, 20).
Labelling started from the algorithm's output, so the scores are biased
upwards.

| Mean IoU (current code) | 3D (n=6) | Photos (n=6) |
|---|---|---|
| 1 Breech face | **0.998** | **0.922** |
| 2 Aperture shear | 0.862 | 0.117 |
| 3 Firing-pin shear (crater) | 1.000 | 0.761 |
| 4 Firing-pin impression (drag part) | 1.000 | 0.425 |
| All layers together | 0.994 | 0.937 |
| Drag present / absent correct | 6 / 6 | 4 / 6 |
| Drag angle error, median | 3.4° | 3.7° (one reversed) |

### Other checks
- **Photo vs 3D of the same 6 cases:** impression IoU 0.68–0.88; breech face
  IoU 0.74–0.91.
- **Same-firearm consistency (6 Ruger P95 cases, 3D):** crater radius
  665 ± 18 µm (CV 2.7%); aperture radius 1265 ± 25 µm (CV 2.0%). The drag
  direction is the same on all four cases that have one.
- **Primer detection:** 35 / 35 visually correct. On AFTE, primer / case-rim
  ratio 0.476 ± 0.021.

## Generalisation to other calibers (M5)

Nothing in the masking is specific to 9mm. Every threshold is a fraction of the primer
radius R, and caliber dimensions live only in `calibers.py`. The test on 134 non-9mm
samples (`outputs/m5/`) needed the additions below. Each one was driven by a numbered
visual review, and each is logged in `docs/DEVLOG.md` (#41–#51).

### What was added
| Problem | Addition | DEVLOG |
|---|---|---|
| New primer sizes and case heads | registry entries for .40 S&W, .45 ACP, .380 ACP, .38 Special (SAAMI head diameters). .45 Auto is loaded with large **or** small primers; both priors are tried and the better-supported ring wins | #41 |
| NIST photos: a wide dark pocket band with two similar valleys | the NIST photo scale is known (2.547 µm/px at full resolution), so the gap is searched within ±5% of the SAAMI radius; the centre is taken from the bright primer-face edge | #41, #44 |
| BF-S and BF-R of the same case disagree | **pair cross-check**: same case and position, so the circles must coincide; the detection with more ring support is used for both, and both are flagged | #42 |
| AFTE photos with the case head cut off by the border | a larger, partly out-of-frame rim fitted on the visible arcs; the gap is searched around its centre; a wide refinement when the start is far off | #43, #45 |
| **Revolver** (Kong, S&W Model 10) | `firearms.py`: revolvers have no drag and no aperture shear (the cylinder does not move back); the crater is a fitted circle | #47 |
| Drags weaker than the 9mm threshold | **orientation prior**: AFTE and NIST photograph cases with the drag at 3 o'clock (71 of 74 strong drags within ±30°). Weak cues (outline, shallow black notch, dark tail) are accepted only near 3 o'clock and are flagged; off-prior drags need a strong outline | #48, #50 |
| Light blue covered only part of the drag | the whole dark tail beyond the crater is light blue; the arrow follows the tail centroid | #48, #50 |
| Large dark craters with a bright inner ring (.45) | if the basin shows no clear drag, a round crater edge replaces it (≤ 0.55 R, dark inside / bright outside) | #50 |
| Green only a thin arc | grown into the whole patch of striations parallel to the shear axis, limited to a strip as wide as the aperture; on 3D also outside the outline when the outer striations are as strong (Lightstone crescent) | #49, #51 |

### Results
| Set | n | Impression found | Drag | Aperture shear | Flagged for review |
|---|---|---|---|---|---|
| AFTE photos (.40/.45/.380) | 59 | 59 | 48 | 28 | 41 |
| Kong photos (.38 Spl, revolver) | 24 | 24 | 0 (by rule) | 0 (by rule) | 2 |
| Lightstone photos (.40) | 20 | 20 | 20 | 19 | 6 |
| Kong / Lightstone / CTS 3D | 12 / 10 / 9 | all | 0 / 10 / 8 | 0 / 10 / 0 | 12 / 3 / 6 |

- **Primer detection:** 134 / 134 confirmed by the author after three review rounds (34
  automatically flagged).
- **Photo vs 3D of the same case** (no labels needed): impression IoU median 0.91
  (Kong and Lightstone); breech face 0.80–0.84 on Lightstone and 0.52–0.60 on Kong (the
  revolver photos show a wide bright ring that the 3D scan reports as aperture).
- **9mm results with the M5 code (M4 evaluation, 12 labelled samples):** 3D unchanged.
  Photos (M4 code → M5 code): breech face 0.931 → 0.922, aperture shear 0.088 → 0.117,
  firing-pin impression 0.455 → 0.425, all impression 0.775 → 0.771. The 9mm outputs
  (`outputs/m2`, `outputs/m3`, `outputs/m4`, `outputs/review`) were regenerated with the
  M5 code on 2026-11-21, so the table above matches the code (DEVLOG #52).
- **9mm normalisation kept at the approved version.** With the M5 primer-face centring
  (#44), the six 9mm NIST photo circles would move by 0–5 px and agree *less* with the 3D
  scans of the same cases (impression IoU 0.788 → 0.745, Fadul F 0.838 → 0.549). So
  `../cartridge-9mm-normalized` is the approved M0 version. Re-running quick-start step 1
  with the current code reproduces it except for these six photos (DEVLOG #52).

### Known limitations on the other calibers
- Glock-type rectangular apertures (.40 #4, #7): the green should be the rectangle end
  with a notch; it is drawn as an arc-shaped patch.
- No drag where the dark band around the crater is equally dark on every side (#26, #30).
- #13 (SIG SP2340): the crater should be one ring larger, with the dark area on the
  right as light blue.
- Lighting artefacts on bright nickel .380 cases (#59) still give a weak drag.
- Aperture-shear evidence on photos does not separate the cases with green (ratio
  2.9–5.0) from those without (2.8–3.7): #17 and #48 get green, #84 does not.
- The dataset is small per caliber; no ground-truth labels were drawn for M5, so the
  results are reviewed by the author, not scored.

## Multi-scan fusion: one cartridge case, several scans

28 cases have more than one scan of the same physical case: Lightstone (.40, 10 cases)
and Kong (.38 Spl, 12) with a BF-S photo, a BF-R photo and a 3D scan; Fadul (9mm, 6)
with a BF-S photo and a 3D scan. `scripts/run_multiscan.py` (`multiscan.py`) masks
each case once, consistently across its scans:

1. **Mask every scan on its own** (run_m2 / run_m3).
2. **Register the scans.**
   - **BF-S → 3D:** the 3D surface is rendered under the photo's lighting (hillshade
     from 8 azimuths, or negative slope for ring light) and matched on band-passed
     brightness: rotation grid ±12°, FFT shift search, sub-pixel peak. A rotation is
     kept only if it clearly beats zero rotation.
   - **BF-R → BF-S:** same camera position, so the transform is exact from the two
     normalisation affines.
3. **Fuse.** Each layer comes from the most reliable scan that covers it: the 3D labels
   where the 3D scan measured (3D scored 0.998–1.000 in M4), the photo labels outside it
   (where the two photos agree, otherwise BF-S), and the drag from 3D when it has one.
4. **Map back.** The fused masks are mapped back into every scan.

![One case, three scans: own masks (top) and fused masks (bottom)](../docs/figures/multiscan_lightstone-sw-1-1_case.png)

| Result | Value |
|---|---|
| Registration accuracy (BF-R onto BF-S by image registration, against the exact transform) | median 0.49 px, max 5.1 px over the primer (identity: 3.4 / 8.1 px) |
| Photo → 3D transforms | rotation 0° in 20 of 28 cases, otherwise −3.25° to +2.5°; shift up to 24 px; 1 case (Fadul 4-2) kept at identity |
| Primer area covered: 3D alone → fused | 0.61–0.81 → 0.92–0.94 (the rest is the gap ring outside 0.96 R) |
| Photos disagreeing outside the 3D area | ≤ 0.5% of pixels |
| Layers transferred | 3D aperture shear, crater, drag part and arrow appear on the photos; photo breech face fills the outer ring the 3D scan did not measure |
| Pairwise mask IoU, identity → registered (all layers) | Fadul photo vs 3D 0.831 → 0.838; Lightstone 0.886–0.896 → 0.883–0.901; Kong 0.744–0.781 → 0.746–0.779 |

The pairwise IoU hardly changes. The primer-centred canonical frames already align the
scans to within a few px, and the red outer edge of every scan follows that scan's own
primer detection, so the remaining differences come from segmentation rather than
alignment. No case has two scans of the same modality, so the scan-to-scan
repeatability of one instrument could not be measured (DEVLOG #53, #54).

`scripts/multiscan_report.py` re-runs the registration and fusion, checks that the fused
label maps are identical to the saved ones, and writes `outputs/multiscan/multiscan_comparison.csv`
(per case: primer area covered and coloured per layer by each scan alone and by the fused
masks, and how much of each fused layer comes from the 3D scan) and the tiles of a
step figure (`outputs/multiscan/figure/`).

## Edge cases and known limitations

| Case | What happens | Where |
|---|---|---|
| Steep crater walls not measured (3D) | black no-data; the impression is found as the no-data blob | DEVLOG #3 |
| Off-centre firing-pin strike | handled by iterative re-centring | #11 |
| Nickel cases with two dark rings | a soft caliber prior picks the primer gap; a regression test guards it | #18, #29 |
| Specular highlights | marked, not inpainted; the convex hull bridges highlights inside the crater | #15, #30 |
| Round crater without a drag | no arrow; whole crater purple | #22, #28 |
| Small drags on photos | below the outline threshold; black-notch cue on NIST photos only | #35, #37 |
| Aperture shear on photos | **low recall** (IoU 0.09): striations are faint and broken; 3D is the reliable source | #34, #39, #40 |
| Concentric, evenly lit crater (AFTE 12, H&K P95) | wrong impression basin (IoU 0.30) | #40 |
| Glock-type rectangle with one end missed (AFTE 7) | drag arrow reversed | #40 |
| Small drag cavity beside the crater (AFTE 18) | missed | #39 |
| Other calibers | tested on 134 samples (.40, .45, .380, .38 Spl); see above | #41–#51 |
| Revolvers | no drag, no aperture shear, round crater (by firearm type) | #47 |

Every sample with a weak result is flagged `needs_review` in its
`result.json`, with the reason.

## Outputs

Per sample, in `outputs/m2/<name>/` (3D) or `outputs/m3/<name>/` (photos):
- `side_by_side.png`: **original | masks on scan | label map**, the summary
  figure;
- `label.png` (0–4) and one PNG mask per layer;
- `label_source.png` / `overlay_source.png`: the same, in the original image
  frame;
- `result.json`: drag angle, aperture-shear axis and evidence, areas, review
  flags.

Overviews:
- `outputs/review/` (numbered before/after sheets);
- `outputs/m2/m2_overview.png`;
- `outputs/m3/m3_overview_*.png`;
- `outputs/m3/m3_photo_vs_3d.png`;
- `outputs/m5/review/` (other calibers, numbered 1–134 as in the normalisation sheets),
  `outputs/m5/m2|m3/*_summary.csv` and overviews. The per-sample M5 folders (~1 GB) are
  not tracked in git; regenerate them with the Quick start commands.
- `outputs/multiscan/9mm|other/`: per case `case.png` (own masks above, fused masks below),
  the fused label map in every scan's frame, `multiscan_overview.png` and the CSVs
  `multiscan_registration.csv`, `multiscan_agreement.csv` and `multiscan_cases.csv`.

## Code layout

| Path | Purpose |
|---|---|
| `src/cartridge_mask/io_x3p.py` | X3P reader (MD5-verified, image orientation) |
| `src/cartridge_mask/calibers.py` | caliber registry: the only place with caliber dimensions |
| `src/cartridge_mask/firearms.py` | firearm types that change which layers exist (revolvers) |
| `src/cartridge_mask/primer.py`, `normalize.py`, `preprocess.py`, `geometry.py` | primer detection, canonical frame, lighting, polar tools, RANSAC, closed-path DP |
| `src/cartridge_mask/segment3d.py` | 3D impression, drag, crater split, aperture region |
| `src/cartridge_mask/segment2d.py` | photo impression, round crater, aperture ring, drag cues (black notch, dark tail), drag tail, photo thresholds |
| `src/cartridge_mask/shear.py` | aperture shear detection and patch growth |
| `src/cartridge_mask/compose.py` | layer table, label map, reference-style rendering, figures |
| `src/cartridge_mask/multiscan.py` | multi-scan fusion: registration across scans (photo ↔ 3D rendering, exact same-camera transform), fusion |
| `scripts/` | `normalize_dataset.py`, `normalization_sheet.py`, `run_m1.py`–`run_m3.py`, `run_multiscan.py`, `multiscan_report.py`, `review_sheet.py`, `annotate.py`, `evaluate.py` |
| `annotations/` | hand-labelled ground truth of the 6 NIST 3D scans (the 6 AFTE labels are not published) |
| `docs/DEVLOG.md` | **every correction and optimisation (#1–#73): problem, cause, fix, result** |
| `dl/` | the deep-learning comparison (U-Net), code only; see `dl/README.md` |
| `tests/` | unit tests on synthetic data, regression tests on the approved results |

## References

- SAAMI Z299.3 (2015), Primers and Primer Pockets.
- Zemmels, Hofmann, VanderPlas (2023). *A Study in Reproducibility: The
  Congruent Matching Cells Algorithm and cmcR Package.* The R Journal. The
  RANSAC levelling idea is re-implemented; no code is copied.
- Loy & Zelinsky (2003). *Fast radial symmetry for detecting points of
  interest.* IEEE TPAMI.
- NIST Ballistics Toolmark Research Database, Fadul (2011),
  https://doi.org/10.18434/M32021.
- AFTE Class Characteristic File Cards, https://afte.org/class-characteristic/
  (images used for private study).
- NIST Ballistics Toolmark Research Database: Kong (S&W Model 10-10, .38 Special),
  Lightstone (2010, S&W 40VE Sigma) and CTS 15-526 (.40 S&W) studies.
- SAAMI pistol cartridge and chamber drawings (head diameters of .40 S&W, .45 Auto,
  .380 Auto and .38 Special).
- AFTE / NIJ firearm-examiner training glossary (definitions of drag, breech-face
  and aperture-shear marks).
