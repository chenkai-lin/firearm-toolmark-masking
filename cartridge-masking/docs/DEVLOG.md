# Development log — corrections and optimisations

Every correction or optimisation made during development is recorded here.
Each entry gives the **problem**, the **cause**, the **fix**, and the
**result / evidence**. The newest entries are at the bottom.
Entries #56 and #74–#76 (building private distribution packages) are not included in
this public copy.

---

## 2026-11-20

### #1 Plan relied on numbers from a program that does not exist
- **Problem:** The first plan used a primer/case ratio prior of 0.50, AFTE
  statistics (mean 0.514, SD 0.034) and a Fadul firing-pin/primer area ratio of
  0.256–0.266. These were all taken from the dataset README.
- **Cause:** The README had mistakenly included the description and outputs of
  an unrelated earlier program (`cartridge-masking/src/mask_cartridge.py`). That
  program does not exist in this project. The user corrected the README.
- **Fix:** All derived numbers were removed from the plan. The only prior kept
  is the SAAMI specification: Small Pistol primer 4.432 mm and case base 9.93 mm,
  giving a cup-only ratio of 0.446. Our own statistics will be measured by our
  own code. `primer_ratios.csv` / `primer_ratios_full.csv` are not used.
- **Result:** The plan has no dependency on unverifiable numbers.

### #2 Personal-project dependency (tifffile) replaced by an official library
- **Problem:** `tifffile` was planned for writing float32 height maps.
- **Cause:** It is maintained on a personal account (cgohlke). The user's rule
  is: official / organisation-maintained tools by default; personal projects
  only after the user approves them.
- **Fix:** Removed it from `requirements.txt` and the virtual environment.
  Height maps are written with OpenCV (`cv2.imwrite`) as float32 TIFF.
- **Result:** A float32 round trip with NaN values was verified: NaN positions
  and values were preserved exactly. For the same reason, `surfalize` and
  `xhtai/cartridges` were not adopted (the user decided). x3p reading is
  validated with the format's own MD5 checksums.

### #3 The x3p field of view does not contain the primer edge
- **Problem:** The plan assumed the primer edge could be detected in the 3D
  scans.
- **Cause:** The Fadul x3p scans are about 1200 x 1200 px at 3.125 µm/px, which
  is about 3.76 mm square. That is smaller than the primer (4.43 mm). Only
  52–56% of the points are valid. Valid data form a disc of radius about
  1.82 mm with a ragged edge. This edge is a measurement dropout where the
  primer cup's rounded rim becomes too steep for the confocal sensor (NA 0.30).
  The firing-pin impression is also NaN, because its walls are too steep.
- **Fix:** For x3p, the primer centre is the centre of a circle fitted to the
  valid disc. The primer radius is the **physical** SAAMI value
  (2.216 mm / pixel size = 709 px), not a detected edge. The measured
  valid-disc radius is logged for information.
- **Result:** All 6 scans read correctly, and both MD5 checksums (data.bin and
  main.xml) pass. Rendering shows the firing-pin hole with a drag tail, the
  firing-pin aperture ring (r ≈ 1.19 mm), and, on Fadul 4-2, striations that
  look like aperture shear.

### #4 Initial centre from the Hough transform was wrong on several photos
- **Problem:** With `cv2.HoughCircles`, picking the candidate nearest the image
  centre put the centre about 155 px off on Glock 48 and about 85 px off on
  PF940C. The radial profiles were then smeared and unusable.
- **Cause:** In AFTE photos the case head is often cropped by the image border,
  or not centred in the frame. Hough candidates from letters or partial rims
  win over the primer.
- **Fix:** Replaced it with a **radial-symmetry centre search**. On a 256 px
  downscaled gradient-magnitude image, a coarse-to-fine grid search maximises
  the variance of the angular-mean radial profile. The case rim, primer and
  firing-pin rings are roughly concentric, so their edges line up only at the
  true centre.
- **Result:** See #5 and #6. Two more bugs had to be fixed first.

### #5 `cv2.warpPolar` left garbage values outside the image
- **Problem:** Overflow / invalid-value warnings appeared, and 8 of 29 photo
  centres were pulled towards the image borders.
- **Cause:** Without the `cv2.WARP_FILL_OUTLIERS` flag, polar samples that fall
  outside the source image are left **uninitialised**. They contain random huge
  values, which dominated the score.
- **Fix:** Always pass `cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS`.
- **Result:** The warnings disappeared, and Armscorp and Fadul 4-2 were fixed.
  7 photos were still pulled towards the borders (H&K P95, Beretta F Compact,
  Kel-Tec P11, Daewoo DP51, Astra A100, Ruger P89, Ruger Speed-Six). See #6.

### #6 Centre score rewarded candidates near the image border
- **Problem:** After #5, centres were still biased towards the image edges on
  7 photos.
- **Cause:** Samples outside the image are filled with 0. For a candidate near
  the border, the angular mean drops sharply at the radius where circles leave
  the image. This artificial step has a large variance, so the score
  (variance of the profile) is maximised by off-centre candidates.
- **Fix:** Compute the angular mean **over valid samples only**: also warp an
  all-ones image, and divide the sum of values by the sum of weights. Only use
  radii where at least half of the angles are inside the image.
- **Result:** This fixed nothing on its own. The criterion itself was wrong
  (see #8).

### #7 scikit-image 0.26 / SciPy 1.18 API changes
- **Problem:** `CircleModel.params` raises a FutureWarning, and every
  `ransac` / `from_estimate` call prints DeprecationWarnings about
  `minkowski_distance`.
- **Cause:** scikit-image 0.26 deprecates `params` in favour of `center` /
  `radius`. Internally, scikit-image still calls SciPy functions that SciPy 1.18
  deprecated.
- **Fix:** Use `model.center` and `model.radius`. Suppress only that specific
  SciPy DeprecationWarning, and only inside `geometry.fit_circle_ransac`.
- **Result:** On a synthetic test (200 points, 40 outliers), the fitted circle
  was (100.01, 80.02, r = 50.00) against a true circle of (100, 80, 50). There is
  no warning noise.

### #8 Centre criterion: profile variance and η² both lock onto blobs; switched to radial gradient alignment
- **Problem:** Even with valid-only means (#6), Glock 48, H&K P95 and Ruger
  Speed-Six got wrong centres. A correlation-ratio criterion (η² = between-radius
  variance / total variance) fixed H&K and Speed-Six but still failed on Glock 48.
- **Cause:** Both criteria reward any bright compact blob at the candidate centre,
  such as the embossed letter "M" or the specular firing-pin highlight. Such a
  blob alone makes the profile vary strongly with radius. A score map of Glock 48
  showed local maxima on the letters "M" (η² 0.351) and "G", higher than at the
  real centre.
- **Fix:** New criterion, **radial gradient alignment**: the magnitude-weighted
  mean of cos² of the angle between each strong-edge gradient (top 30% of
  magnitudes) and the ray from the candidate centre. Ring edges (case rim, primer
  gap, firing-pin crater) are all radial only at their common centre. Letters and
  scratches average 0.5 for every candidate. This is the idea of the fast radial
  symmetry transform (Loy & Zelinsky 2003).
- **Result:** **29 of 29 photo centres are correct** by visual check, taking
  0.6–1.3 s per image. Alignment scores are 0.75–0.94.

### #9 NIST close-ups: the primer-face edge was found on an inner ring
- **Problem:** For Fadul 2-1, 5-1 and F, the "primer face" was detected at
  about 250–300 px instead of about 345 px, so the primer radius was too small
  (303–358 px instead of about 435 px).
- **Cause:** The face edge was taken as the steepest point of a lightly
  smoothed profile. Short bumps from inner rings (flow-back ring, aperture edge)
  can be steeper than the end of the textured face.
- **Fix:** Use a wide step detector instead:
  max over r of [mean(I[r−w, r]) − mean(I[r, r+w])] with w = 0.04 x the image's
  short side. This prefers a sustained change of level.
- **Result:** Face radii are now consistent. Primer radii for the 6 Fadul photos
  are **434.2–437.2 px** (spread < 1%), and primer/face ratios are 1.25–1.28.

### #10 Ring refinement was rejected too often
- **Problem:** The per-angle RANSAC refinement was rejected on Security-9,
  Kel-Tec PF9, SAR-9X, Beretta F Compact and Astra A100. These circles stayed at
  the initial estimate, slightly off centre.
- **Cause:** The acceptance rule allowed the centre to move only 8% of r. The
  symmetry centre can legitimately be 10–20 px away from the primer centre (see
  #11), so correct refinements were thrown away.
- **Fix:** Accept when inliers are ≥ 0.35–0.4, the centre moves ≤ 15% of r, and
  the radius changes ≤ 12–15% (to avoid jumping to another ring).

### #11 Off-centre firing-pin strikes pull the symmetry centre; iterate the centring
- **Problem:** Fadul 5-1 still got the wrong ring (r = 388 px, true about
  435 px). Many samples were also flagged "weak gap contrast" although they were
  visually correct.
- **Cause:** (a) The strongest radial structure in the NIST close-ups is the
  firing-pin crater and its aperture ring. The firing pin strikes off-centre, so
  the symmetry centre sits about 50 px away from the primer centre, the radial
  profile is smeared, and the wrong valley was chosen. (b) The contrast measure
  (window median minus valley) depends on what else falls in the window, so it
  was not a good quality indicator.
- **Fix:** (a) Iterate up to 4 times: profile → gap radius → per-angle ring fit
  → new centre, until the centre moves < 1 px. (b) New review rules: flag when
  ring inliers < 0.35, primer/rim ratio is outside 0.40–0.52, primer/face ratio
  is outside 1.10–1.40, the centre drifts > 0.2 r from the symmetry centre,
  disc coverage < 98%, or contrast < 0.05. Contrast is otherwise only reported.
- **Result:** **All 29 photos are visually correct, and none is flagged.** AFTE
  primer/rim ratios are 0.416–0.499 (mean about 0.48). Independent check from
  the 3D scans: the firing-pin crater centre is 107–340 µm from the primer
  centre. The photo drifts (22–53 px x about 5.1 µm/px = 112–270 µm) are of the
  same order, which confirms that the strikes are off-centre.

### #12 Open question: x3p orientation compared with the photos
- **Problem:** It is not yet known whether x3p rows (stored order) have the same
  up/down orientation as the BF-S photos of the same cases.
- **Attempt:** Compare the direction of the firing-pin offset in both
  modalities. This was inconclusive: the quick "darkest blob" firing-pin finder
  used on the photos gave implausible 600–800 µm offsets.
- **Decision:** This does not affect cropping or scaling. The normalisation
  output includes a panel `fadul_photo_vs_x3p.png` (photo | x3p as stored |
  x3p flipped vertically) for a visual decision at the review checkpoint.
  Resolved in #13.

### #13 x3p rows are stored bottom-up; flipped into image orientation
- **Problem:** By eye, the panel from #12 was ambiguous. For example, the
  striated marks on Fadul-F appear lower-left in the photo but upper-left in the
  x3p as stored.
- **Cause:** ISO 5436-2 axes have their origin at the lower-left with Y pointing
  up, and `data.bin` is written row by row from Y = 0. Image rows run
  top-down, so displaying the matrix directly mirrors it vertically.
- **Test:** A rotation-invariant comparison between the normalised photo and the
  normalised x3p hillshade of the same case. Both were converted to gradient
  magnitude, unwrapped to polar coordinates around the primer centre, and
  circularly cross-correlated along the angle with an FFT (best rotation
  allowed), for x3p as stored and flipped:
  - Annulus r = 50–330 px: **flipped wins on 2-1, F and Y with a best rotation
    of exactly 0.0° in all three** (correlation 0.127 / 0.109 / 0.115 against
    0.068 / 0.058 / 0.054 as stored). 6-1, 4-2 and 5-1 were undecided
    (≤ 0.05 either way, at random angles).
  - Annulus r = 120–300 px (aperture ring only): flipped wins 4/6 (2-1, 6-1, F,
    Y) at rotations 0°, −6.5°, 2° and 0°. The two "stored" wins are weak (≈ 0.045)
    at unrelated angles (127°, 165°), which is noise.
- **Fix:** `io_x3p.read_x3p` now returns the matrix flipped vertically (row 0 =
  top of the view). All later steps work in image orientation. Exporting masks
  back to the x3p layout will need the inverse flip.
- **Result:** See the regenerated `fadul_photo_vs_x3p.png`. The middle column
  ("x3p used") should now match the photos.

### #14 x3p hillshade looked almost white
- **Problem:** The normalised x3p hillshade images were nearly uniform light
  gray, and the breech-face texture was hard to see.
- **Cause:** Raw hillshade of a nearly flat surface gives about sin(45°) = 0.71
  everywhere. The texture only changes the shading by a few percent.
- **Fix:** Contrast-stretch the shading between its 0.5th and 99.5th
  percentiles over the valid pixels, then map to [16, 255] (0 stays "no data").
- **Result:** Breech-face texture, aperture-ring breaks and striations are
  clearly visible (checked on Fadul F and 4-2).

### #15 Highlight inpainting created dashed artefacts
- **Problem:** Normalised SAR-9X and Norinco 77B photos showed rows of bright,
  blocky dashes along arcs inside the primer.
- **Cause:** Saturated specular arcs (0.25–0.36% of the pixels) were dilated
  and inpainted with Telea's method. The smooth patches then stood out after
  flat-fielding and CLAHE. Saturated pixels carry no surface information, so
  inpainting only invents content.
- **Fix:** Removed the inpainting. Highlights are kept as they are and marked
  in a per-photo mask `<name>_saturated.png` (source gray ≥ 0.98), so that later
  segmentation steps can ignore them. `preprocess.suppress_specular` was
  replaced by `saturation_mask`.
- **Result:** A side-by-side comparison (with / without inpainting) on SAR-9X
  and Norinco 77B shows the artefacts gone and the surfaces looking natural.

### #16 Review-panel text was hard to read
- **Problem:** On the normalised (right) half of the review panels, the info
  text looked doubled and was hard to read (for example on Glock 48).
- **Cause:** White text with a thick black outline, drawn directly on a bright,
  high-texture background, produces a halo that reads as ghosting.
- **Fix:** `viz.put_lines` now darkens a box behind the text block (to 30%) and
  draws plain anti-aliased text on it.

---

## M1 (started after the user approved M0)

### #17 Caliber registry, so later tests on other calibers do not need code changes
- **Problem:** 9mm values were spread across `primer.py` (primer diameter,
  gap/rim prior 0.46) and the scripts (2216 µm). The user will later test other
  calibers and firearm models.
- **Fix:** New module `calibers.py`, the only place with caliber dimensions
  (SAAMI primer type and diameter, case base diameter) and the derived priors.
  The gap search window, the plausibility range and the x3p morphology / RANSAC
  sizes are now expressed **relative to the caliber prior or the primer radius**,
  not as 9mm pixel constants. Detection functions take `caliber=`, and the
  normalisation script reads it from `inventory.csv`.

### #18 Regression caught: moving the gap prior to the measured mean flipped four nickel cases
- **Problem:** In the first version of #17, the gap/rim prior was set to the
  measured AFTE mean, 0.476 (factor 1.067), instead of 0.46. Re-running M0
  changed four **already-approved** results: Glock 48 r +17.6 px, PF940C
  +39.2 px, Security-9 +24.6 px (centre +24.6 px), and Girsan MC28 +65.7 px (now
  flagged). In addition, the x3p RANSAC threshold had changed from 4.0 to 3.97 px,
  which moved Fadul 5-1 x3p by about 4 px (its ragged boundary makes RANSAC
  sensitive).
- **Cause:** All four are nickel cases on a dark background whose dark band
  has **two valleys of similar depth**: the primer gap and the outer pocket
  chamfer edge. The soft prior decides between them, so a 0.016 shift in the
  prior was enough to choose the outer ring.
- **Fix:** Kept the visually verified prior 0.46 for 9mm
  (factor 0.46 / 0.4463 = 1.031) and the original window (0.36–0.58) and
  plausibility range (0.40–0.52), now as ratios. The x3p RANSAC threshold is
  exactly 4.0 px at 9mm scale. Added `tests/test_regression_m0.py`: it re-runs
  detection on 15 samples (the four fragile nickel cases, other AFTE, NIST
  photos, and all six x3p) and fails if any circle moves > 1 px from the approved
  values (`tests/data/m0_approved_primers.csv`).
- **Result:** Every circle is identical to the approved M0 run (max change
  0.000 px). 20/20 tests pass.
- **Open risk (for M3 / other calibers):** Choosing the gap among two
  similar valleys depends on the prior. A more robust selection, for example
  scoring each candidate ring by its per-angle RANSAC support, is needed before
  the generalisation tests.

### #19 Uncoloured crescent between the round crater and the drag extension
- **Problem:** In the M1 overlays of Fadul 2-1 and 6-1, a dark crescent was left
  between the crater (blue circle) and the magenta extension. On 5-1 it looked
  like a piece of the impression was missing.
- **Cause:** The crater was defined as ≤ 1.05 x the inscribed radius and the
  extension as > 1.15 x, so the band in between belonged to neither. A zoom with
  the no-data area highlighted showed that the impression outline itself was
  correct on all scans, including the teardrop tips of 4-2 and 2-1.
- **Fix:** Use one boundary (1.05 x). Extension = impression minus crater; slivers
  are removed by an opening and a minimum area of 1% of the impression.
- **Result:** The extension fraction now matches the visual shapes: 2-1 0.078
  and 6-1 0.105 (clear tails), 4-2 / 5-1 / F 0.018–0.031 (small tips), Y 0
  (round).

### #20 Aperture outline missed the striated aperture-shear band (Fadul F)
- **Problem:** On Fadul F (lower left), the aperture outline cut inwards and left
  out part of the striated band at the aperture edge, which is where the aperture
  shear (green) has to be marked in M2.
- **Cause:** The first version defined the region by a height threshold (the
  raised flow-back plateau) plus 0.03 R of growth into steep / unmeasured pixels.
  The sheared band is tilted, lies between the plateau and breech-face heights,
  and is 40–60 px wide, so it was neither "plateau" nor reachable by the growth.
- **Fix:** A star-shaped outline around the crater centre. On each of 720 rays,
  the outline starts at the first run of 0.04 R consecutive **breech-face-like**
  pixels (measured, within h0 ± 3σ of the breech-face level, slope < 25°).
  Missing rays are interpolated, and the outline is median-filtered over 15°. The
  plateau (h > h0 + max(4σ, 25% of its height)) is still reported as a
  diagnostic.
- **Result:** On all 6 scans the outline now encloses the full striated bands
  (F lower left, Y left, 4-2 left) and runs just outside the dark aperture-edge
  line. A breech-face run was found on 99.6–100% of the rays. Aperture
  equivalent radius 1265 ± 25 µm (CV 2.0%) across the six cases from the same
  firearm.

---

## M2 (five layers on the 3D scans)

Before M2, the layer specification and its two annotated reference figures were read
closely, including the numbered callouts. The text confirms the order and colours (1 red
breech-face impression, 2 green aperture shear, 3 purple firing-pin shear,
4 light-blue firing-pin impression, 5 blue drag arrow). The callouts point 3 to
the purple round part and 4 to the light-blue elongated part, which matches the
mapping in `docs/pdf_reference_comparison/README.md`.

### #21 Firing-pin impression leaked into the aperture-edge no-data band (false drag on Fadul F)
- **Problem:** In the reference-style preview, the arrow on Fadul F pointed to the
  lower left, towards a bulge of the impression (0.25 r at 149°) next to the
  striated band. The BF-S photo of F shows no drag notch.
- **Cause:** The wall-growth step allowed growth through no-data pixels
  (`steep | invalid`). Where the unmeasured aperture-edge band touches the crater
  wall, the impression leaked along it for up to 0.06 R.
- **Fix:** Grow only through **measured** steep pixels. No-data pixels enclosed
  by the impression are still included by hole filling.
- **Result:** The F bulge is gone (peak 0.25 r → 0.07 r, no drag). The drag tails
  of 2-1, 6-1, 4-2 and 5-1 are kept. Impression areas changed by −4% to −11%.
  Consistency across the six cases improved: crater radius CV 4.5% → 2.7%,
  impression/primer area CV 9.0% → 7.0%.

### #22 Firing-pin drag from the outline-excess profile
- **Method:** For each degree around the crater centre, take the farthest
  extent of the impression outline beyond the inscribed crater radius r
  (smoothed over 5°). Prominence = peak − median (median = outline roughness).
  A drag is reported if prominence ≥ 0.12 r and the elongation is localised
  (width at half prominence ≤ 120°). A prominence of 0.08–0.12 r is reported as
  an uncertain drag. Direction = weighted circular mean over the half-prominence
  span. Tip = farthest impression pixel within ±10° of that direction.
- **Result:**

  | Scan | Prominence | Drag |
  |---|---|---|
  | 2-1 | 0.47 r | 360° |
  | 6-1 | 0.30 r | 358° |
  | 4-2 | 0.16 r | 0° |
  | 5-1 | 0.25 r | 359° |
  | F | 0.07 r | none |
  | Y | 0.04 r | none |

  This matches the BF-S photos of the same cases: a drag notch is visible on
  2-1, 6-1 and 5-1, slight on 4-2, and absent on F and Y. All four drags point
  the same way, as expected for one firearm.
- **Split:** Layer 3 (purple) = round part. Layer 4 (light blue) = the part of
  the impression outside 1.05 r within the drag window. Without a drag, the whole
  impression is the round part. This is an interpretation of the reference figure and
  is flagged for the user's decision.

### #23 Aperture shear: five approaches failed before the final one
- **Problem:** The aperture shear (green) must mark the striated band at the
  aperture edge. The aperture edge line itself is the strongest linear feature
  there and must not be confused with it.
- **Attempts that failed:**
  - v1, structure-tensor coherence of the height map: dominated by the
    tangential edge line all around the ring.
  - v2, non-tangential coherence: isolated spots that missed the visible bands
    (F, 4-2).
  - v3, geometry only (the wide part of the edge band): inconsistent. It found
    nothing on Y and also selected the flow-back ridge on F.
  - v4, hillshade with dominant-direction gating: right places, but the
    dominant direction was contaminated and no threshold was stable.
  - v5, Hessian lines on the height map with a fixed axis and a side sector: it
    lit up the edge line at the sector ends. The striations themselves were weak
    because the striated bands are mostly **unmeasured streaks**, which the NaN
    fill erases.
- **Final method (v6, `shear.py`):** A Hessian line field on the **texture**
  image (hillshade, no-data = 0, so the streaks are visible; for 2D photos, the
  photo itself). Each line pixel is weighted by cos²(line − axis) · sin²(line −
  tangent): it must be parallel to the shear axis **and** not run along the ring.
  - **Axis:** the drag axis, with the band side opposite the drag. Physical
    reason: the unlocking motion causes both the drag and the shear, and both
    reference figures show this layout. Without a drag, all axes (5° steps) and both
    sides are searched.
  - **Decision:** band strength (mean of the top 20% of the evidence in the
    sector) divided by the zone median. ≥ 4.5 → drawn; 3–4.5 → weak, flagged,
    not drawn.
- **Result:**

  | Scan | Ratio | Outcome |
  |---|---|---|
  | 6-1 | 6.9 | drawn on the visible left band |
  | 4-2 | 7.4 | drawn on the visible left band |
  | F | 6.5 | drawn on the visible left band |
  | Y | 6.6 | drawn on the visible left band |
  | 2-1 | 3.1 | not drawn, flagged for review |
  | 5-1 | 3.7 | not drawn, flagged for review |

  For F and Y (no drag), the search independently found a horizontal axis with
  the band on the left, the same as the drag cases. This supports the physical
  model.

### #24 Aperture-shear band on Fadul Y was split in two
- **Problem:** Two green pieces, at about 10 and 8 o'clock. In the original
  frame the striated band is continuous; at 9 o'clock the striations are finer
  and lower in contrast, so they fell below the candidate threshold.
- **Cause:** Evidence pieces were merged along the ring only if their gap was
  ≤ 30°. The gap here was about 35–40°.
- **Fix:** Merge gap 45°. Within the ±60° side sector, pieces belong to the band
  made by one scraping motion.
- **Result:** Y has one band (97° arc). The other scans are unchanged (arcs:
  4-2 88°, 6-1 57°, F 48°).

### #25 Colours too dark and covering the texture; switched to the reference tint
- **Problem (user feedback):** The colours should look like the reference example: not
  too dark, applied like shading, without covering the surface texture. The old
  overlay blended fixed dark colours at 55% opacity. Purple on the crater was
  almost black, and the relief under the red was flattened.
- **Measurement:** The page-2 figure (750 x 735 px) was measured in HSV per layer:

  | Layer | Hue | Saturation | Brightness vs. uncoloured surface |
  |---|---|---|---|
  | Red | 2° | 0.89 | ≈ 1.0 |
  | Green | 120° | 0.32 | ≈ 0.8 |
  | Purple | 286° | 0.33 | ≈ 0.9 |
  | Light blue | 180° | 0.55 | ≈ 1.0 |
  | Arrow | 234° | solid | solid BGR (240, 10, 4) |

  The red band has the same brightness distribution (V 89–173) as the
  uncoloured surface (V 71–181). So the specification replaces hue and saturation and
  **keeps the brightness of the scan**, which is why its texture stays visible.
- **Fix:** `compose.render_overlay` now applies exactly this tint: hue and
  saturation from the layer, brightness = scan brightness x the layer's value
  gain. The measured values are stored in `compose.LAYERS`. Pixels without data
  inside a layer get a fixed brightness of 0.62, so the layer is still visible
  there, for example the purple on the unmeasured crater. Legend and label-image
  colours are derived from the same hue and saturation.
- **Result:** Breech-face texture, striations and shadows are visible under all
  colours (compared side by side with the reference figure).

### #26 Display-only interpolation of no-data holes (comparison for the user's decision)
- **Question:** Should the black no-data areas (crater walls, aperture edge) be
  filled for display, so the figures look closer to the specification?
- **Method prepared:** `preprocess.fill_holes_for_display`. Biharmonic
  inpainting (scikit-image) inside the measured primer face, computed at half
  resolution (0.3 s per scan). It continues the slopes at the hole border. It is
  for display only; masks and measurements always use the original data.
- **Finding:** The filled crater shape is invented. A biharmonic fill is a
  minimum-curvature surface: steep near the rim, then a flat, pan-like floor.
  This shows as a flat grey patch in large craters (2-1, F) and as a small flat
  disc at the 2-1 drag tip. Y's smaller crater looks like a bowl.
- **Comparison figure:** `outputs/display_fill_comparison.png`, made by
  `scripts/compare_display_fill.py`. Columns: no fill / filled, each plain and
  with masks.
- **Decision (user, 2026-11-20): no interpolation.** No-data stays black in all
  figures, so everything shown is measured data. `fill_holes_for_display` and the
  comparison script are kept for reference only and are not used by the pipeline.

### #27 Colour of a firing-pin impression without drag, derived from the specification's descriptions
- **Question:** Both reference examples have a drag. In both, the round crater (where the
  drag arrow starts) is purple and the elongated part towards the arrow tip is
  light blue. Page 1 was measured again for this question: purple centroid
  (303, 287) at the arrow's start circle, light blue (305, 242) along the arrow,
  green arc on the opposite side. What should a round impression **without** a
  drag (Fadul F, Y) be? The user asked for the answer to be derived from how the
  specification describes each colour.
- **What the specification says:**
  1. The objective (page 1) is to distinguish "the primer surface and **firing pin
     impression**" from the outer casing, with "the firing pin impression in
     **blue**". This is a requirement for every scan.
  2. The list (page 2): 3 firing-pin **shear** = purple, 4 firing-pin
     **impression** = light blue, 5 firing-pin **drag** = arrow.
  3. In both figures, purple (shear) only appears together with a drag arrow.
     It marks the part of the mark tied to the pin's lateral movement.
- **Analysis:** Every fired primer has a firing-pin impression, so layer 4 must
  appear on every scan (point 1). "Shear" and "drag" describe lateral movement of
  the pin (points 2 and 3). A pin that strikes without lateral movement leaves an
  impression but no shear. If the no-drag crater were purple, F and Y would have
  no firing-pin impression at all, which contradicts the objective. The geometric
  reading ("round part = purple") comes from examples that both have a drag, so
  it does not cover this case.
- **Decision:** With a drag, follow the figures exactly: round crater → layer 3
  (purple), elongated part → layer 4 (light blue). Without a drag, the whole
  impression → layer 4 (light blue), with no purple and no arrow. Implemented in
  `compose.firing_pin_regions`, the only place where this is decided.
- **Result:** F and Y: layer 3 area 0, layer 4 area 0.109 / 0.090 of the primer
  area. The four drag scans are unchanged. New test:
  `test_firing_pin_layer_assignment`. The question figure is kept as
  `outputs/no_drag_colour_question.png`.
- **Superseded by #28** (user decision).

### #28 User decision: a crater without drag stays purple (one geometric rule)
- **Decision (user, 2026-11-20):** Without a drag, the whole impression is layer 3
  (purple), as before #27. Reason: consistency. Purple always marks the round
  crater and light blue only the elongation along the drag, on every scan. This
  is the geometry of both reference figures.
- **Consequence:** Scans without a drag (F, Y) have no layer 4. This is stated
  in the README.
- **Terminology check (user question):** The user asked whether a pasted
  explanation of purple / light blue was correct. Compared with the AFTE / NIJ
  glossary definitions:
  - It is correct that a firing-pin impression is the strike dent, that drag
    marks come from a projecting firing pin during extraction and ejection, and
    that the breech-face impression is the negative of the breech face.
  - But it described "firing-pin shear" as striations cut by the edge of the
    firing-pin **aperture**. That is the glossary definition of primer /
    aperture shear (layer 2, green).
  - It also placed light blue on the crater body and purple on a ring around it.
    That is the opposite of both reference figures.
  - It placed aperture shear "on the side of the primer". It is on the primer
    face, at the aperture edge.

  The implementation follows the reference figures. Layers 2, 3 and 4 remain separate,
  non-overlapping masks.
- **Code:** `compose.firing_pin_regions`, test updated.

---

## M3 (2D photos)

### #29 Double-ring risk (#18): no prior-free rule separates the primer gap from the pocket chamfer
- **Goal:** Make the primer-gap choice independent of the exact prior value,
  before testing other calibers.
- **Test:** For each of the 29 photos, all dark valleys in the gap window were
  listed around the approved centre, with depth (prominence) and ring support
  (per-angle valley + RANSAC inliers), and three candidate rules were scored:

  | Rule | Correct | Failures |
  |---|---|---|
  | Innermost strong valley | — | Glock 48 (inner valley at 0.419 with prominence 0.50; the gap is at 0.486); Kel-Tec PF9 (0.398) |
  | Deepest valley | — | Kel-Tec PF9 (deepest at 0.398, the gap is at 0.481); Security-9 and Girsan (deepest is the outer ring) |
  | Highest ring support | 26/29 | PF940C, Security-9, Girsan |

  The three failures of the support rule are the nickel cases with two complete,
  equally supported dark rings: the primer gap and the outer pocket-chamfer edge
  (support 0.48 vs 0.56, 0.50 vs 0.51, 0.65 vs 0.93).
- **Decision:** Keep the current, visually verified method (prior plus soft pull,
  29/29 correct). For other calibers this needs an extra cue, for example the
  texture inside versus outside the ring, or the expected gap-to-chamfer spacing.
  It will be done in M5 together with the other-caliber data. The regression
  test (`tests/test_regression_m0.py`) guards the 9mm results.

### #30 Firing-pin impression in photos: dark basin, convex hull, rim contrast (`segment2d.py`)
- **Approaches that failed:**
  - Polar dynamic programming (closed contour, texture step + edge). It jumped
    out to the aperture ring (Fadul IoU vs 3D 0.29–0.55). With a radius penalty
    it collapsed onto highlights in the AFTE photos.
  - Most-stable dark basin (MSER-like). Fadul IoU 0.67–0.90, but 8 AFTE photos
    had no result and highlights were cut out.
  - The same with a grey-level opening to suppress highlights. Worse on Fadul.
- **Final method:** For a sweep of thresholds, take the dark pixels connected
  to the impression centre. Seeds are dark pixels within 0.3 R, or a dark ring
  that encloses the centre. Take the **convex hull**, which re-includes
  highlights touching the rim. Constraints: minimum radius 0.15 R; the analysis
  stops when the basin covers more than 20% of the 0.5 R circle's edge. The
  threshold with the best outward rim contrast ("dark inside, bright outside")
  is chosen; among candidates within 85% of the best, the smallest wins.
- **Result:** All 29 photos have an impression. NIST photos vs 3D, IoU
  0.68–0.88 (mean 0.79). AFTE, visually: about 24 of 23 + 6 are good, including
  drag notches and Glock-type rectangles. Partial: Girsan (drag tail cut),
  Benelli, Beretta, H&K. Wrong: SAR-9X. Weak rims are flagged.
- The crater/extension split was moved into `segment3d.crater_split`, shared by
  2D and 3D. Verified: 0 changed pixels in the M2 labels.

### #31 First complete M3 run (`scripts/run_m3.py`) — open issues
- Every photo gets all layers, side-by-side figures with the original colour
  photo, and source-frame copies. For the 6 NIST photos, the run also compares
  with the 3D result: `outputs/m3/m3_photo_vs_3d.csv` and `.png`.
- **Open (next session):**
  1. Aperture shear is drawn on **no** photo (3D: 4/6). The photo aperture region
     from texture is probably too tight, so the shear zone is nearly empty.
     Check the aperture outline (breech-face IoU vs 3D is only 0.53–0.65).
  2. Drag on photos does not match 3D on 4-2 and 5-1 (photo: no drag).
     Y shows a false drag (276°, 3D: none), and the 2-1 angle is off by 15°.
     A hull smooths away small notches; the drag thresholds may need a 2D value.
  3. No visual review of the M3 figures yet. Add tests for `segment2d`.
     Update the README.

  All three are addressed in #32–#36.

### #32 Photo aperture region: trace the dark aperture-edge ring instead of texture
- **Problem:** In the photos, red covered the flow-back plateau and the aperture
  edge, which are grey (aperture region) in 3D. Breech-face IoU vs 3D was only
  0.53–0.65, and the aperture-shear zone was nearly empty.
- **Cause:** In BF-S photos the plateau is textured too, so the texture rays
  ("first breech-face-like run") stopped right at the impression.
- **Attempt that failed:** Snapping the impression hull to the rim edge with the
  same polar DP lowered the impression IoU on every NIST photo (for example
  0.78 → 0.69), and the drag directions became random. Dropped; the hull is kept.
- **Fix:** `segment2d.find_aperture_ring`. The aperture edge is a dark groove
  ring around the impression. Build a polar "valley" image (darker than the
  pixels 8 px further in and further out). Trace a closed, smooth, minimum-cost
  path through it (`geometry.closed_path_dp`; at most 3 px per degree), outside
  the impression + 0.06 R and inside 0.78 R. Accept the ring if ≥ 75% of the path
  lies on a valley (depth > 0.02). Otherwise fall back to the texture rays.
- **Result:** Aperture region vs 3D on the six NIST photos: IoU 0.81–0.94.
  Breech-face IoU vs 3D: **0.81–0.91** (was 0.53–0.65). The ring was accepted
  on 20 of 29 photos (14 AFTE plus all six NIST ones). The other nine use the
  texture fallback.

### #33 Photo drag thresholds: the 3D values were too loose for hull outlines
- **Problem:** With the 3D thresholds (prominence ≥ 0.12 r), the photos showed a
  false drag on Fadul Y, and several AFTE photos got arrows in implausible
  directions.
- **Cause:** A convex hull is a noisier outline than the measured 3D crater.
  Shadows and highlights bend the hull by 0.1–0.3 r.
- **Fix:** `analyse_drag` now takes its thresholds as parameters (defaults = 3D).
  Photos use `segment2d.DRAG_*_2D`.

### #34 Photo aperture shear: no axis search; threshold from the NIST photo / 3D pairs
- **Test:** On the six NIST photos, the evidence ratio separates the 3D
  shear / no-shear cases at about 2.9 (shear 2.95–3.82, no shear 2.61–2.80).
  But with the axis **search** (no drag), the band was on the wrong side in
  3 of 3 cases: 4-2, F and Y were drawn upper right, while 3D has them on the
  left. Bright arcs of the aperture ring look like striations in photos.
- **Fix:** `detect_aperture_shear` takes `min_ratio`, `weak_ratio` and
  `allow_search`. Photos: threshold 2.9 (weak 2.5), **only opposite a detected
  drag**, no axis search. Physical reason: the drag gives the unlocking axis.
- **Result:** With the drag threshold of #33 (0.15 r), Fadul 6-1 (the only NIST
  photo with a detected drag) got its band on the left, the same side as 3D. No
  more wrong-side bands. With the final drag threshold of #35 (0.30 r), no NIST
  photo has a drag, so no band is drawn on the NIST photos. Final state on the
  AFTE photos: a band is drawn on **Astra A100 only** (left side, opposite its
  right-pointing drag, evidence 3.64). Girsan (2.30) and PF940C (3.31 but too
  scattered) dropped out once their fallback aperture regions were clipped
  (#35). On photos, aperture shear is therefore a low-recall layer. The 3D
  scans are the reliable source for it.

### #35 Photo artefacts: ray spokes in the aperture region; drag threshold raised to 0.30 r
- **Problem 1:** When no ring was accepted, the texture-ray outline produced
  spokes and blocks (P95DC, PF940C, Girsan, SAR, Speed-Six, S&W 39-2).
- **Cause:** Rays crossing saturated highlights find no texture, so they run on
  until they meet breech-face texture.
- **Fix:** Opening with a 0.04 R disc, and in the fallback the region is clipped
  to within 0.10 R of the impression (without a ring the edge is unknown, so
  stay conservative).
- **Problem 2:** With prominence ≥ 0.15 r, drag arrows still appeared in
  implausible directions: Speed-Six 100°, Security-9 231°, Beretta 172°,
  Benelli 318°, S&W 39-2 137°.
- **Analysis:** The clear drags on the AFTE photos all have prominence
  ≥ 0.41 r and point the same way (≈ 0° ± 25°; Glock, Girsan, PF9, SAR, P11,
  IMI, Astra, P89). The implausible ones all have ≤ 0.29 r.
- **Fix:** Photos report a drag only at ≥ 0.30 r. Between 0.15 and 0.30 r it is
  flagged as weak and not drawn.
- **Known limitation:** The small NIST drags (3D prominence 0.16–0.47 r) appear
  in the photo hulls at only 0.09–0.17 r, so they are not drawn on the photos.
  The 3D result is the reference for those cases. Two false drags remain on
  photos whose impression outline is itself flagged (H&K P95 117°,
  PF940C 197°).

### #36 Ring validation is weak on strongly textured surroundings (documented limitation)
- **Problem (found by a unit test):** On a synthetic photo **without** a
  groove, the ring was still "found".
- **Cause:** Textured breech face has dark minima everywhere, so a smooth path
  through them meets the 75% valley criterion. A dominance test (path depth vs
  the best other valley on each ray) did not separate real from false rings:
  validated NIST rings 0.87–1.18, synthetic no-groove 0.70, AFTE 0.53–1.06.
- **Assessment:** The failure is mild. Without a groove, the path runs through
  the first texture minima just outside the smooth plateau (synthetic: equivalent
  radius 246 vs plateau edge 226, i.e. 0.05 R too large). The tests now check
  this bound, and the forced texture fallback separately.
- **Status:** Ring outlines are validated quantitatively only on the six NIST
  photos (IoU 0.81–0.94). On the AFTE photos they are visually plausible but
  unvalidated. The M4 hand annotation (napari) will measure this.

---

## M3 review by the user (numbered before/after sheets, `scripts/review_sheet.py`)

User feedback by number (1–23 AFTE photos, 24–29 NIST photos, 30–35 the same six
cases in 3D): 1 fine marks at the top may be green; 3, 12, 23 red reaches into
the centre; 7 the arrow should point right, and the right part should be light
blue; 11 the left striations should be green; 18 a small right notch should be
light blue; 24, 25, 27 the black region at the right of the purple crater is the
drag; 30–35 fine.

### #37 Drag on NIST photos from the black notch
- **Problem:** On 24, 25 and 27 (Fadul 2-1, 6-1, 5-1) the black notch is the
  drag, but no drag was drawn.
- **Cause:** (a) The hull includes the notch, but it also bulges at the lower
  left, so the inscribed "crater" circle is too large and the notch hardly
  sticks out (prominence 0.09–0.17 < 0.30). (b) In the contrast-normalised
  image the notch (82/255) is barely darker than the crater wall (86–90):
  normalisation flattens the darkest tones. In the original photo the notch is
  black.
- **Fix:** `segment2d.dark_notch_drag`, a second drag cue for photos. On the
  **original** photo (warped to the canonical frame), build a per-degree
  darkness profile in the band 0.60–1.02 x the impression outline radius. A drag
  is a narrow (≤ 60° at half depth), almost black lobe: ≥ 90% darker than the
  profile median. The black notch pixels become layer 4 (light blue), and the
  arrow points along the notch. It is used only when the outline cue finds no
  drag. Physical reason: the deep, narrow drag channel is not lit by the
  microscope's coaxial light.
- **Result:** 24 (11°), 25 (12.5°) and 27 (8.5°) now have a drag, all pointing
  right like 3D (358–0°). 26 (4-2, depth 0.58), F and Y (wide dark areas,
  115–118°) are not detected. This matches 3D, where the 4-2 drag is tiny and F
  and Y have none. AFTE photos have depth ≤ 0.53, so nothing changes there. On 25
  the green band is now drawn on the left, the same place as in 3D.

### #38 Red reaching into the centre (3, 23): keep the aperture ring close to the impression
- **Problem:** On 3 (P95DC) and 23 (Speed-Six), red covered the visible ring
  around the impression.
- **Cause:** The ring path score (0.71, 0.69) was just below the 0.75
  acceptance threshold, so the conservative texture fallback (impression +
  0.10 R) was used. Simply lowering the threshold to 0.68 accepted 7 rings, but
  5 of them wandered far out into the breech-face texture (#36).
- **Fix:** The ring is searched only within **0.30 R** of the impression
  outline (measured ring distances: NIST 0.26 R, AFTE 0.12–0.19 R), and the
  threshold is 0.68.
- **Result:** Rings on 26 of 29 photos (texture fallback only on 7, 9, 11). 3,
  23, 2, 13 and 22 follow the visible ring. NIST breech-face IoU vs 3D is
  unchanged or better (F 0.81 → 0.87). On the synthetic photo without a groove,
  no ring is invented any more: the fallback is used. The test was updated.

### Not fixed in this round (reported to the user)
- **12 (H&K P95):** the impression itself is wrong (a small rotated block
  instead of the dark crater), so red covers the real crater. The dark-basin
  method fails on this concentric, evenly lit crater. Flagged.
- **7 (PF940C):** the basin misses the right end of the rectangular impression,
  so the arrow points left. The direction of a Glock-type rectangle cannot be
  told from the outline when one end is missing. Flagged.
- **18 (Armscorp):** the right notch is small (0.14 r) and not black, so it is
  below both drag cues. Flagged as a weak elongation.
- **11, 1 (green):** on photos, green is only drawn opposite a detected drag.
  11 has a drag (346°), but its striations lie outside the fallback aperture
  zone. 1 has no drag. The user accepted that on photos green is drawn only when
  certain, and that 3D is the reference.

### #39 Photo aperture shear: search outside the aperture outline too (user review: 6, 11)
- **Problem:** The user circled the striated bands on 6 (Glock 48) and 11
  (SAR-9X), on the left, opposite the drag. Neither was green. On 11 the band
  lies entirely **outside** the detected aperture outline (in red). On 6 it lies
  on the outline.
- **Cause:** The shear zone was only the inner 0.15 R strip of the aperture
  region. The photo aperture outline (#32, #38) is not always at the edge of the
  striated band.
- **Fix:** `detect_aperture_shear` got `zone_outside` (zone extended outwards
  by this x R, with a signed distance for the band shape) and `min_component`.
  Photos evaluate both the inner zone and the zone extended by 0.15 R, and keep
  the detected one with the higher evidence. Photo threshold 2.7 (was 2.9),
  minimum piece 0.001 πR² (was 0.002).
- **Result:** Green opposite the drag on 9, 10, **11** (ratio 7.25), 14, 19,
  20 and 25 (25 matches 3D, on the left). 6 gets only a small piece at the right
  place: its evidence (2.72) peaks on the circled band, but the band is broken
  into small pieces. 27 (5-1) now has a small band, while 3D flags it as weak.
  7 has a band on the wrong side because its drag direction is wrong (open
  issue).

### Open after #39
- **18 (Armscorp), user: the small notch at the right is light blue.** It is a
  small separate cavity just outside the impression hull. It is neither an
  outline elongation (0.14 r, 80° wide) nor black, so neither drag cue finds it.
  It needs a third cue (a small cavity adjacent to the crater). Not done yet.
- **6:** green is drawn only partially.

---

## M4 (evaluation against hand-labelled ground truth)

### #40 Annotation tooling and the first evaluation (12 samples)
- **Tools:** `scripts/annotate.py` (napari; official org, user-approved) opens a
  sample in the canonical frame with a Labels layer in the layer colours
  and a read-only cyan line showing the algorithm's drag. `scripts/evaluate.py`
  computes per-layer IoU / Dice, the "primer total" IoU (layers 1–4 together),
  drag presence and angle error, and writes figures with
  "grey ok / red missed / orange extra".
- **Problems during annotation and their fixes:**
  - `napari[pyqt5]` installed no Qt binding: napari 0.10 renamed the extras.
    Installed PyQt6 explicitly; `pyproject` extra is now
    `annotate = ["napari>=0.5", "PyQt6>=6.5"]`.
  - The user could not find how to draw the drag line. Drag ground truth is now
    recorded from a verbal verdict (`--drag-verdict algorithm-correct | none |
    direction --drag-angle`), and any shape in the drag layer is accepted.
  - The offscreen test cannot create an OpenGL canvas once a Qt binding
    exists, so it now skips in that case.
- **Protocol:** 12 samples: 3D 30–35, AFTE photos 6, 7, 11, 12, 18, 20.
  Annotation started from the algorithm's labels (`--prefill`), so the scores
  are **biased upwards** (an annotator tends to accept borders that are nearly
  right). The 3D scans were mostly accepted as they were (0–5 800 px changed).
  Ground truth in `annotations/`, metrics in `outputs/m4/`.
- **Results (mean IoU):**

  | Layer | 3D (n=6) | Photos (n=6) |
  |---|---|---|
  | Breech face (red) | 0.998 | 0.931 |
  | Aperture shear (green) | 0.862 | 0.088 |
  | Firing-pin shear (purple) | 1.000 | 0.761 |
  | Firing-pin impression (light blue) | 1.000 | 0.455 |
  | All layers together | 0.994 | 0.939 |
  | Drag present / absent correct | 6/6 | 4/6 |
  | Drag angle error (median) | 3.3° | 3.1° (7: 163°) |

- **Photo failures, quantified:**
  - Green: the annotator drew wide striated bands on 7, 11, 18 and 6. The
    algorithm finds only part of 11 and misses the others; on 7 it draws on the
    wrong side, and on 20 it draws a band that the annotator removed.
  - 12: impression IoU 0.30 (wrong basin).
  - 7: arrow reversed.
  - 18: the drag notch is missed.

  These match the user's visual review (#37–#39).

---

## M5 (generalisation to other calibers, generalisation test)

Test data: `cartridge-images-v2-other` (prepared by the user; non-9mm only):
- AFTE photos: .40 S&W 24, .45 ACP 33, .380 ACP 2;
- NIST .38 Special (Kong, S&W Model 10-10, 12 cases) and .40 S&W (Lightstone,
  S&W 40VE Sigma, 10 cases): BF-S photo, BF-R photo and x3p per case;
- NIST .40 S&W CTS 15-526: 9 x3p only.

BF-S and BF-R are two 2D photos of the **same case** under different lighting
(side light / ring light). 3DVM renderings are NIST's own renderings of the x3p
data and are skipped. A separate small pack, `cartridge-other-calibers` (14
images), was kept as well; it adds three AFTE images re-assigned by headstamp
(Beretta Elite II and AMT Backup, 40 S&W; Bersa Mini Firestorm, 45 AUTO).

### #41 Caliber registry and the NIST photo scale
- **Registry:** Added .40 S&W, .45 ACP, .380 ACP and .38 Special, with the SAAMI
  head diameter from the SAAMI pistol catalog (theballisticassistant.com, rev.
  2025-07-20): .424, .480, .374 and .440 in (rim). 9mm keeps its base diameter
  9.93 mm, so the approved results are unchanged.
  - .45 Auto is loaded with large **or** small pistol primers
    (`alt_primer_type`). The photo gap search tries both priors and keeps the
    candidate whose gap ring has the higher per-angle support.
- **New NIST photos are framed differently from Fadul:** primer, pocket and
  part of the headstamp are in view, and a **wide dark pocket band** surrounds the
  primer. The band holds two valleys of similar depth, the primer gap (inner) and
  the pocket's outer edge (about +10%). The old rule ("darkest ring near 1.22 x
  the bright face") picked the outer valley on most Kong photos and on the
  Lightstone BF-R photos, and an inner ring on some others.
- **The user identified the inner ring (A) as the primer edge.** This agrees
  with a scale check: Fadul half-resolution photos have the gap at 435 px ↔ SAAMI
  2.216 mm, i.e. 2.547 µm/px at full resolution (870 px). The Lightstone BF-S
  gaps were all at 875–882 px. So the NIST photos share one magnification.
- **Fix:** For NIST photos the known scale is passed (`pixel_um`). The gap is
  searched within ±5% of the SAAMI radius, and if the per-angle refinement still
  jumps outside that band it is redone in a narrow band around the expected
  radius.
- **Attempt that failed:** initialising the centre with a fixed-radius ring
  fit made the BF-S / BF-R centres disagree by 100–260 px and moved Fadul Y by
  49 px; reverted.
- **Result:** Fadul unchanged (≤ 0.2 px). Lightstone: 20/20 gaps at 875–884 px.
  Kong: 840–900 px. 17 of 22 BF-S / BF-R pairs agree within 5 px; 4 pairs
  disagree by about 100 px (see #42).

### #42 BF-S / BF-R cross-check (same case, two lightings)
- **Problem:** On Kong 247-2, 251-3 and 254-3 and Lightstone 4-1, the two
  photos of the same case got primer centres about 100 px apart. One of each pair
  is wrong; the symmetry centre was pulled by the crater or by headstamp letters.
- **Fix:** `normalize_dataset.resolve_lighting_pairs`. The two photos show the
  same case in the same position, so their circles must coincide. If the centres
  differ by more than 3% of r, the detection with the higher per-angle ring
  support is used for both, and both are flagged for review with the reason.
  This uses multiple images of one case, as the multi-scan fusion (#53) does.

### #43 AFTE photos with the case head cut off by the image border (user review)
- **Problem (user, sheet numbers 27, 38, 57, 59):** Part of the case head is outside the
  photo. The blue rim circle was too small (27), or both circles slid towards the visible
  part (38 up; 57, 59 down).
- **Cause:** The rim search assumed the whole head is in view (rim at 0.36–0.56 of the
  short image side). The radial symmetry centre is pulled towards the visible part.
- **Fix (`primer._locate_gap`):** When the usual rim candidate has weak per-angle support
  (< `RIM_SUPPORT_CUTOFF` = 0.5; all 23 approved 9mm photos are ≥ 0.54, the cut-off heads
  0.29–0.45), a larger rim (0.58–0.90 of the short side) is also tried. It is fitted on the
  in-frame arcs only, and the gap is searched around **that rim's centre**, since the
  primer is concentric with the head. The candidate with the best gap-ring support wins.
- **Result:** 27, 38, 57 and 48 have both circles on the rim and the primer edge. 59
  (.380) is centred but still flagged (primer/rim 0.57). The 9mm regression test is
  unchanged. A first version that also searched the gap on the wide profile moved Ruger
  Security-9 by 25 px; the gap is now searched on the normal profile.

### #44 Kong photos: centre on the bright primer face edge (user review)
- **Problem (user, 60/61, 70/71, 76–81):** The green gap circle was slightly off-centre
  (left, or lower) or too small. The magenta face circle was too small.
- **Cause:** With the photo scale known, only the radius was constrained. The centre
  still came from the symmetry centre and the gap ring, both pulled by the crater and
  the headstamp letters.
- **Fix:** For primer close-ups with known scale, the per-angle fit of the bright primer
  face edge (`FACE_TO_GAP_PRIOR` = 0.85 × the expected gap radius) sets the centre. The
  gap radius is then refined around that centre within ±5% of the SAAMI radius.
- **Result:** On the zoomed Kong views, the face circle sits on the bright face edge and
  the gap circle is in ring A. Lightstone is unchanged. On the approved 9mm Fadul photos
  the circles move 0–5 px (≈1% of r); the approved 9mm outputs were not regenerated.

### #45 Wide ring-refinement fallback (user review #38, Kriss Vector CRB)
- **Problem:** After #43, both circles on #38 were still off towards the upper left.
  The lower part of the head is cut off by the image border.
- **Cause:** The start centre was about 100 px from the true primer centre. That is
  more than the ±10% window the per-angle ring refinement can follow, so the refinement
  was rejected (support 0.30) and the unrefined centre was kept. An unwrapped polar view
  showed the gap ring as a large sine wave.
- **Fix (`detect_primer_photo`, full-head photos only, and only when the normal
  refinement is rejected):** one wide pass (±25%), then narrow passes (±8%). Accepted
  only if the ring support is ≥ 0.6 and the radius stays within 25% of the profile
  radius.
- **Result:** #38 converges to the primer gap with support 0.85, and the primer/rim
  ratio is 0.488 (.45 large primer prior 0.451). The other cut-off samples and the 9mm
  regression test are unchanged.

### #46 Five layers on the other-caliber pack (first run)
- **Adaptation (`run_m3.py`, `review_sheet.py`):**
  - Photos are labelled "AFTE photo", "NIST BF-S photo" or "NIST BF-R photo" (same case,
    ring light).
  - The photo-vs-3D comparison runs for every photo that has an x3p of the same case. CTS
    has x3p only.
  - One bad sample no longer stops the batch (`failures.csv`).
  - The before/after review sheet can reuse the numbers of the normalisation sheet
    (`--index`, 18 pairs per sheet); the 9mm sheet names are unchanged.
- **Run:** 134 samples (59 AFTE, 44 NIST photos, 31 x3p) in `outputs/m5/`, 0 failures.
- **First observations (before user review):**
  - CTS 3D (Glock, .40): the five layers look like the 9mm results, with drag arrows to
    the right.
  - Lightstone photos look plausible.
  - AFTE .40 is mostly plausible.
  - Kong (.38 Special revolver, hemispherical firing pin) is the weak spot. On several BF-R
    photos no impression is found (60, 64, 72, 80). On others the impression is cut by a
    straight chord and a spurious drag arrow is drawn (61, 65, 67, 73, 78, 81).

### #47 Revolver rule and round-crater fit (user review, Kong .38 Special)
- **Problem (user):**
  - 60, 72, 80: the whole primer was red, so no impression was found.
  - 61, 73, 78, 81 were "completely wrong; should be only purple and red": the impression
    was cut by a chord and a spurious drag was drawn.
  - 3D 124: there should be no light blue.
- **Cause:** The S&W Model 10-10 is a revolver. Its cylinder does not move back during
  firing, so there is no firing-pin drag and no aperture shear. The hemispherical
  firing pin leaves a round crater that, on ring-light (BF-R) photos, is a dark disc
  inside a bright ring. The threshold sweep of the pistol segmentation leaked or cut it.
- **Fix:**
  - `firearms.py`: a list of revolver models, matched by name.
  - For revolvers, no drag and no aperture shear (photos: `run_m3`; 3D: `run_m2`).
  - Photos: `segment2d.round_impression_2d` takes the strongest dark-to-bright step on
    the mean radial profile, then refines it per angle with a RANSAC circle fit.
  - The two 9mm revolvers (S&W 547, Ruger Speed-Six) already had no drag and no
    shear, so their approved results are unchanged.
- **Result:** 24/24 Kong photos have a round impression. The photo-vs-3D IoU of the
  impression is 0.74–0.96.

### #48 Drag: orientation prior, whole dark tail, arrow along the tail (user review)
- **Problem (user):** Light blue was missing on about 30 photos ("the deep black part right
  of purple should be light blue"), too small on 7, 17, 54, 85 and 99, and arrows were
  not exactly to the right (21, 23, 28, 99).
- **Cause:**
  - The outline elongation on these photos was 0.15–0.30 of the crater radius, below
    the 0.30 threshold, and almost always towards 0 deg.
  - The light-blue part was limited to the impression outline, while the dark tail
    reaches beyond it.
  - The arrow followed the outline peak, which can sit on one flank of a wide tail.
- **Fix:**
  - *Orientation prior:* AFTE and NIST photograph cases with the drag at 3 o'clock. 71 of
    74 strong drags (all non-revolver photos and scans) are within ±30 deg of right.
    The 9mm weak elongations point at 318, 172, 302, 231 and 137 deg and were confirmed
    as "no drag".
    - A weak outline (≥ 0.15) or a shallower black notch (depth ≥ 0.5) is accepted only
      within ±30 deg of right, and flagged "drag from a weak cue: check".
  - *Tail* (`segment2d.extend_drag_tail`): dark pixels (≤ 0.6 × the aperture-zone median
    of the original photo) in the drag window, beyond the crater, inside the aperture,
    within 0.3 R and connected to the crater edge. A first version dropped the
    black-notch pixels inside the crater radius, leaving holes (99, 85); fixed by
    keeping the original drag part.
  - *Arrow:* from the crater centre through the centroid of the light-blue part.
  - *Strip:* the drag groove is at most as wide as the firing pin, so the elongated
    part is limited to one crater radius from the drag axis
    (`segment3d.split_impression`). This removes the light blue running along the
    ring on 3D #105.

### #49 Aperture shear: the whole striated patch, also outside the outline (user review)
- **Problem (user):** Green was too small on many photos (6, 7, 32, 54, 57, 85, 88–103)
  and missing on Lightstone 3D 125–134. "The missing green areas are all parallel
  scratches."
- **Cause:** The band was cut to a narrow arc along the aperture outline. On 3D scans the
  striated plateau lies outside the outline and was not searched at all.
- **Fix:**
  - `shear.grow_shear_patch`: after detection, grow into the patch of striations
    parallel to the shear axis. The patch is limited to:
    - the side opposite the drag (±80 deg);
    - the aperture outline extended by 0.04 R (photos) or 0.15 R (3D);
    - a strip of 1.1 × the impression radius on each side of the axis (the aperture
      edge scrapes a strip as wide as the aperture).
    - Without the strip and with a 0.15 R reach on photos, the patch leaked into
      breech-face machining marks parallel to the axis (6, 54, 12).
  - 3D: the search zone is also extended 0.15 R outside the outline, as for photos.
- **Result:** Lightstone 3D shear is detected on 10/10 (before 3/10). On photos the
  green covers the striated band left of the crater (85, 88, 99, 6).

### #50 Large dark craters: round edge, drag before enlarging, dark-tail cue (user review, round 2)
- **Problem (user):**
  - Purple too small on 13, 29, 30 and 31; 26 still all red.
  - Light blue missing on 13, 15, 29, 30, 39 and 47.
  - Arrows not exactly right on 31 and 40; 58 and 59 "only purple".
- **Cause:**
  - On many .45/.40 photos the crater is a large dark disc with a bright ring inside.
    The threshold sweep stopped at the inner ring, because the next threshold leaked
    along the drag tail and ended the sweep. On 26 there was no candidate at all.
  - Enlarging the crater before the drag analysis hid the elongation (8 and 57 lost
    their drag in a first attempt).
  - "Dark" was measured against the ring right at the crater edge, which is itself dark
    on these photos.
- **Fix (`segment2d`, `run_m3`):**
  - `enlarge_with_round_crater`: the round crater fit (as for revolvers) replaces the
    basin crater if it is ≥ 1.15 × larger, dark inside and bright outside (edge
    contrast ≥ 0.04), and contains ≥ 80% of the basin. It is not used on 15 or 6, where
    the circle sits on an inner ring.
  - The round fit is also the fallback when no basin is found (26).
  - Order: drag cues on the basin outline first, then enlarge. The light-blue part is the
    drag part outside 1.05 r. If no drag was found, the prior-only cues are tried again
    on the enlarged crater.
  - `dark_tail_drag`: a third cue, accepted near 3 o'clock only. It is the length of the
    dark run starting at the crater edge, per degree; a drag needs the peak ≥ 0.12 r
    above the median run. A try with 0.06 added a false drag on #2, so 0.12 was kept.
  - `face_reference`: "dark" is relative to the primer face 0.15–0.40 R outside the
    crater. With a round-fit crater, the light blue starts at 0.8 r, so the dark wedge
    at the crater edge is included (26, 30 and 31 show the tail as a wedge that hardly
    protrudes from the circle).
  - Off-prior guard: a drag away from 3 o'clock needs outline prominence ≥ 0.5. The two
    off-prior 9mm drags the user confirmed have 0.56 and 1.09. This removes the 207 deg
    drag on #58.
- **Result (subset):**
  - Purple fixed on 26, 29, 30, 31 and 40.
  - New light blue on 8, 13, 15, 29, 31, 39, 40, 47 and 57.
  - Still open: no drag on 26 and 30 (the dark band around the crater is as dark on every
    side); 59 still gets a weak drag; 17 and 48 still get green.

### #51 Green: wider patch on photos, outward crescent on 3D when the outer zone is as strong
- **Problem (user):**
  - Green should reach further on 4, 6, 7, 8, 22, 57, 92 and 98.
  - On Lightstone 3D 128, 132 and 134, green should be a crescent left of the purple;
    it was covered by red.
- **Fix:**
  - Photo patch growth: reach 0.04 → 0.10 R beyond the outline; strip half-width
    1.1 → 1.4 × impression radius.
  - 3D (`run_m2`): grow outwards also when the band is found inside the outline, if the
    outer-zone evidence ratio is ≥ 0.85 × the inner one (`SHEAR_OUTSIDE_GAIN_3D`).
    Lightstone 128/132 are at 0.93–0.99; Fadul is at 0.64–0.76, so it is unchanged.
- **Evidence ratios** cannot separate the photos where the user wants no green (17: 3.06,
  48: 3.7, 25: 2.81, 28: 2.99) from those with green (2.93–5.0). The 2D threshold was not
  changed.
- **Result:** Lightstone 3D 10/10 crescents; Fadul 3D shear IoU unchanged at 0.862.
- **Regression check (M4 evaluation, 12 user-labelled 9mm samples):**
  - The first version enlarged the crater on four 9mm photos with clear outline drags
    (Glock 48, Ruger P89, H&K P95, Polymer80). The round fit landed on the aperture ring,
    and the photo impression-total IoU fell 0.775 → 0.617.
  - The enlargement now applies only when the basin shows no clear drag (none, or a
    weak prior-only cue).
  - 9mm photo IoU (before → after): breech face 0.931 → 0.922; aperture shear
    0.088 → 0.117; firing-pin impression 0.455 → 0.425; impression total
    0.775 → 0.771. 3D: unchanged.
  - Consequence on the other calibers: 8 and 31 keep their basin crater (clear outline
    drag), so their purple is not enlarged.
- **Cap:** after the first full run, #38 (Kriss Vector; basin without drag) was enlarged to a
  0.58 R circle on the primer-cup edge. Enlargements are now limited to ≤ 0.55 R
  (`ROUND_ENLARGE_MAX_RADIUS`; accepted enlargements were 0.25–0.51 R). The fallback with
  no basin (#26, 0.64 R) is not capped. The 9mm evaluation is unchanged.
- **Tooling note:** `run_m3 --match` rewrites the summary CSV and the overview sheets of its
  `--out` folder with the matched subset only. Run it into a scratch folder.

---

## After M5 (main session, 2026-11-21)

### #52 9mm outputs regenerated with the M5 code; approved 9mm normalisation kept
- **Task (user):** Regenerate the 9mm outputs so that they match the current code. They had
  been made with the M4 code (HANDOVER §5).
- **Check first: normalisation.** `normalize_dataset.py` (M5 code) was re-run into a scratch
  folder. AFTE (23) and x3p (6) are identical. The six NIST BF-S photos move by 0–5 px
  (largest: 4-2, 5.3 / 4.3 px; radius ≤ 0.11 px), from the primer-face centring of #44.
- **Which centring is better on 9mm?** Both normalisations were masked with the current code
  and compared with the 3D result of the same cases (photo vs 3D, no labels needed):

  | | Impression IoU, mean | Breech face IoU, mean | Fadul F impression |
  |---|---|---|---|
  | Approved M0 centring | **0.788** | **0.828** | **0.838** |
  | M5 centring | 0.745 | 0.810 | 0.549 |

  The M5 centring helps the Kong close-ups (#44), but it is worse on the 9mm Fadul photos.
- **Decision:** Keep `../cartridge-9mm-normalized` at the approved M0 version, and
  regenerate only the masking outputs: `run_m2`, `run_m3`, `review_sheet`, `evaluate`.
- **Regression-test gap found:** `tests/test_regression_m0.py` calls `detect_primer_photo`
  without `pixel_um`. #44 only acts when the photo scale is known, and
  `normalize_dataset.py` passes the scale for NIST photos, so the test does not cover that
  path. It still passes although the pipeline moves the NIST photo circles by up to 5 px.
  Not changed yet; noted for the user.
- **Result (M4 evaluation, 12 labelled samples, M4 code → current code):**
  - 3D: identical, and every `outputs/m2` file is unchanged.
  - Photos: breech face 0.931 → 0.922; aperture shear 0.088 → 0.117; crater 0.761 → 0.761;
    drag part 0.455 → 0.425; all layers 0.939 → 0.937; drag presence 4/6 → 4/6; drag angle
    median 3.1° → 3.7°.
  - Photo vs 3D (6 NIST cases): impression IoU 0.68–0.88 (unchanged); breech face
    0.74–0.91 (was 0.81–0.91 at the end of M3).
  - The README table was updated. The 3D drag-angle median in the README said 3.3°; the
    CSV has 3.4° both before and after, so the README was corrected.
  - `pytest`: 37 passed, 1 skipped.

---

## Multi-scan fusion: one cartridge case, several scans (2026-11-21)

### #53 Multi-scan masking: data, registration across modalities, fusion
- **Task (user):** Mask a cartridge case that has several scans, consistently across them.
- **Data:** 28 cases have more than one scan of the same physical case:

  | Study | Cases | Scans per case |
  |---|---|---|
  | Lightstone (.40) | 10 | BF-S photo, BF-R photo, 3D |
  | Kong (.38 Spl, revolver) | 12 | BF-S photo, BF-R photo, 3D |
  | Fadul (9mm) | 6 | BF-S photo, 3D |

  CTS (3D only) has no second scan. The NIST 3DVM images are renderings of the same x3p,
  not independent scans, so they are not used. No case has two scans of the same
  modality, so scan-to-scan repeatability of one instrument cannot be measured.
- **Why registration is needed:** Each scan's canonical frame is centred on its own
  primer detection. Photo and 3D come from different instruments, so a few px and a
  few degrees may remain between them.
- **Attempt 1 failed (photo -> 3D on gradient magnitude, masked NCC):** score about 0
  (0.004, −0.02). Photo brightness edges and hillshade slope edges have unrelated
  magnitudes.
- **Attempt 2, weak (doubled-angle edge-orientation fields with FFT shift search):**
  - photo ↔ photo works: BF-R → BF-S, score 0.47–0.54;
  - photo → 3D stays weak: 0.15–0.19 on Lightstone, 0.02 on Kong.
- **Attempt 3 (kept), render the 3D surface under the photo's lighting:** On three test
  cases, each photo was correlated with 3D hillshades from 8 light azimuths and with
  the negative slope (steep = dark, as under a ring light). BF-S matched the hillshade
  at azimuth 180° best (0.27, 0.32, 0.11); BF-R matched the negative slope (0.17,
  0.10, 0.04). `register_photo_to_3d` picks the best rendering at zero rotation, then
  searches the rotation (±12°, 1° then 0.25° steps) with an FFT shift search on
  band-passed brightness (half resolution, shift window ±0.10 R).
- **BF-R → 3D:** A direct match disagreed by 16–25 px with the route through BF-S, so
  BF-R is composed through BF-S (#54).
- **Fusion (`multiscan.fuse_case`):** Each layer comes from the most reliable scan that
  covers it.
  - Inside the area the 3D scan measured: the 3D labels (M4: 3D breech face 0.998,
    crater 1.000, drag part 1.000; photos 0.92 / 0.76 / 0.43).
  - Outside it (the 3D field of view ends inside the primer edge): the photo labels.
    Where the two photos agree, their common label; otherwise BF-S.
  - Drag: from 3D if detected, otherwise from the photos if they agree within 25°.
  - The fused map is mapped back into every scan, so all scans of one case carry the
    same masks.
- **Seam fix during review:** The first version gave the 3D scan its whole face disc,
  including unmeasured spots and the ragged edge. That left a thin unlabelled ring and
  holes on the photos. Now the 3D scan decides only where it measured (closed valid
  area inside 0.97 × measured face radius), plus its labelled impression.

### #54 Registration validation: exact BF-S/BF-R transform, rotation-significance rule
- **Finding:** BF-S and BF-R share the camera position, but their primer circles were
  detected separately and differ by 6.5 px (median of dcy; up to 17.8 px). So their
  canonical frames differ, and the transform between them is known **exactly** from
  the two normalisation affines (`same_camera_transform`).
- **Validation of the registration method:** The image registration of each BF-R onto
  its BF-S (different lighting, nothing assumed) was compared with the exact transform
  over the primer (centre plus 8 edge points). After adding parabolic sub-pixel peak
  refinement, the error is median 0.49 px, max 5.13 px (Kong 251-3, where the two
  radii differ by 10 px). Identity would be wrong by 3.3 px (median), max 8.1 px. In
  the pipeline BF-R uses the exact transform, and the image registration is reported
  as a check.
- **Rotation significance:** On photo → 3D, the score gain of the best rotation over
  the best zero-rotation solution splits into two groups:
  - ≤ 0.050 (9 cases): these include every large angle (±5.75° to 9.25°), which the
    images do not support;
  - ≥ 0.074 (8 cases): all small angles (−3.25° to +2.5°).

  `ROTATION_MIN_GAIN` = 0.06 sits in this gap. Below it only the shift is used.
  Fadul 4-2 falls back to identity (score 0.09 < 0.10).
- **Mask agreement is not a clean alignment metric:** Each scan's red outer edge is the
  circle of its own primer detection, not a physical feature. Applying the exact
  BF-R → BF-S transform therefore slightly *lowers* the BF-R/BF-S agreement
  (Lightstone all layers 0.900 → 0.896). It is reported, but registration is validated
  with the exact transform above.
- **Results (pairwise IoU, identity → registered, inside the area both scans cover):**

  | Pair | All layers | Breech face | Impression |
  |---|---|---|---|
  | Fadul BF-S vs 3D | 0.831 → 0.838 | 0.864 → 0.876 | 0.789 → 0.800 |
  | Lightstone BF-S vs 3D | 0.886 → 0.883 | 0.840 → 0.838 | 0.877 → 0.865 |
  | Lightstone BF-R vs 3D | 0.896 → 0.901 | 0.862 → 0.866 | 0.919 → 0.931 |
  | Kong BF-S vs 3D | 0.744 → 0.746 | 0.658 → 0.659 | 0.867 → 0.872 |
  | Kong BF-R vs 3D | 0.781 → 0.779 | 0.708 → 0.705 | 0.920 → 0.911 |

  The primer-centred canonical frames already align the scans to within a few px. The
  remaining differences come from segmentation, not from alignment.
- **Coverage gained by fusion:** The 3D scan alone covers 62–81% of the primer area
  (mean 0.66 Fadul, 0.73 other). The fused masks cover 92–94%; the rest is the primer
  gap ring outside 0.96 R. Outside the 3D area the two photos disagree on ≤ 0.5% of
  the pixels.
- **Tests:** `tests/test_multiscan.py`:
  - rigid recovery in both modes (< 1.5 px);
  - zero rotation on a rotation-free pattern;
  - exactness of the same-camera transform;
  - fusion rules.
- **Overview captions (found in review):** The overview tiles were cut from the case
  figure, whose tile already carried the caption "BF-S photo: fused masks". The specimen
  name was drawn over it and left fragments ("SW 10-2  asks"). The tiles are now cut from
  the clean fused overlay and captioned "<specimen>: fused masks (on BF-S)".

---

## Reproducibility (2026-11-21)

### #55 Reproducible 9mm normalisation from the raw images
- **Problem (found in a reproducibility check):** The documented command
  `normalize_dataset.py --input ../cartridge-9mm-baseline` (M5 code) gives different
  primer circles for the 6 NIST Fadul photos than the approved 9mm normalisation (up to
  5.3 px, #52). Anyone regenerating the results from the raw images would get 9mm
  results that differ from the approved ones, and are worse against the 3D scans.
- **Cause:**
  - The approved normalisation (M0) found the primer in NIST photos from the image
    alone: `canonical_pixel_um` is empty for photos in the committed log.
  - Since M5 the script passes the known NIST photo scale. That switches on the narrow
    gap search (#41) and the face-edge centring (#44).
  - `tests/test_regression_m0.py` calls the detector without a scale, so it never
    covered the script's path.
- **Fix:**
  - `normalize_dataset.py --nist-photo-scale {use,ignore}` (default `use`). The 9mm
    commands use `ignore`; the other-caliber pack keeps `use`. The setting is chosen
    per dataset, as validated against the 3D scans of the same cases (#52), not per
    caliber.
  - The generated folder README states which setting was used.
  - New regression test: the script path with `ignore` must give the approved circle
    (within 0.01 px) for all 6 NIST photos.
- **Result:**
  - **9mm pack with `ignore`:** all 105 data files (normalised images, valid masks,
    highlight masks, height maps, orientation panel) and every value in
    `normalization_log.csv` are identical to the committed normalisation. The only
    differences are in files whose layout changed after M0 (35 review panels and the
    contact sheet, the README text, the added `photo_category` column and
    `failures.csv`).
  - **Other-caliber pack with the default:** 541 of 542 files are identical to the M5
    normalisation; only the README text has the new line.
  - Runtime on this PC: 4 min 23 s (35 samples) and 15 min 23 s (134 samples).
  - Tests: 48 passed, 1 skipped, also in a clean environment that has only the 24
    pinned packages (no napari).

### #57 State the bias of the hand-label evaluation in the new documents
- **Problem (found while writing the program explanation):** The root README
  and `docs/RESULTS.md` quoted the hand-label scores (3D crater IoU 1.000 and so on)
  without the caveat in this README and in #40.
- **Cause:** All 12 hand labels were drawn by correcting the program's output
  (`annotate.py --prefill`; `initialised_from = algorithm` in `metrics_per_sample.csv`).
  The 3D labels were accepted almost unchanged. The 6 AFTE photos were chosen to include
  known problems.
- **Fix:** The documents now say that the scores are biased upwards, and that the
  choice of photos biases the photo scores downwards.
- **Result:** The numbers are unchanged.

---

## Deep-learning route (preparation, 2026-11-21)

### #58 Tools for a U-Net trained on reviewed labels
- **Goal (user):**
  - Train a segmentation model that colours the normalised images, as a comparison with
    the classical pipeline.
  - Labels come from reviewing the program's results and correcting the wrong ones
    (drawing from scratch takes too long).
  - Train on Kaggle's free GPU and run the model locally.
- **Added:**
  - **`scripts/annotate.py --review`:**
    - opens several samples in turn, with the program's colours and arrow prefilled;
    - Shift-U marks a sample uncertain;
    - saves to `../cartridge-labels-reviewed/labels/<set>/`, with the status (accepted /
      corrected / uncertain), changed pixels, time spent and program version.
    - The M4 ground-truth mode is unchanged.
  - **`scripts/build_dl_dataset.py`:**
    - builds the training set from the review decisions: images, labels, `meta.csv`, and
      torchvision's ResNet-34 weights (SHA-256 checked), so no internet is needed;
    - 5 folds grouped by cartridge case: 119 groups, none split, 28 multi-scan cases
      kept whole, scan types balanced across folds.
  - **`dl/train_unet.py`:** U-Net on a torchvision ResNet-34 encoder (official
    components), plus a radius channel for the canonical frame. Training uses
    cross-entropy plus Dice and rotation/lighting/JPEG augmentation. It runs grouped
    5-fold cross-validation with out-of-fold predictions, then trains a final model and
    exports ONNX.
  - **`dl/make_kaggle_notebook.py` → `dl/kaggle_train_unet.ipynb`:** a thin Kaggle
    notebook that finds the dataset (and unpacks it if Kaggle kept the zip), checks the
    GPU, runs the script, shows the results and zips them.
  - **`scripts/run_dl.py`:** local inference with onnxruntime (`requirements-dl.txt`),
    with the same outputs and figures as `run_m2` / `run_m3`.
- **Checks:**
  - CPU smoke test (`--quick`, 20 samples, 256 px): training, out-of-fold metrics, final
    model and ONNX export in 1 min.
  - ONNX matches PyTorch to 9e-8, with identical classes.
  - `run_dl.py` writes all outputs.
  - Review mode, run automatically on two samples (windows closed by a timer): saved as
    `accepted`, 0 px changed.
- **Found while preparing the review:**
  - In napari 0.10 the number keys 1–7 switch tools, not colours; the M4 docstring said
    "press 1-4".
  - Added Shift-1 … Shift-4 for the colours and Shift-A to edit the arrow (the short layer
    list can hide its layer).
  - Added Shift-Q to save and stop (exit code 3), and a help text on the canvas (new napari
    0.10 overlay API).
  - Samples already reviewed are now skipped (`--redo` reopens them).
  - The default brush of 10 px was too small for 1280 px images; brush and eraser now start
    at 30 px (`BRUSH_SIZE`, both modes). The slider still changes it.
  - Shift-Q saved the open sample even when it was untouched, so 9mm #5 and #7 were recorded as
    `accepted` though they need a fix (the reviewer pressed Shift-Q only to stop). An untouched
    sample is now not saved on Shift-Q and is listed as not yet reviewed; #5 and #7 are reopened
    with `--redo`.
- **Second look at the corrections:** `scripts/reviewed_sheet.py` writes check sheets (original |
  program | reviewed label with arrow | changed pixels) of the 66 corrected samples to
  `../cartridge-labels-reviewed/check_sheets/`. An automatic check of the corrected maps found:
  other #26 has a dragged part (light blue) but no arrow; small leftover patches from repainting
  (other #5: two purple patches of about 390 and 310 px right of the crater; other #97: a light-blue
  patch of about 315 px); and 152 brush-edge specks under 300 px (about 3,200 px in all, 66 images).
- **Decisions on the check (reviewer, 2026-11-22):**
  - other #26: the arrow is derived from the reviewed colours by the model's rule (crater
    centre to the farthest light-blue pixel, `run_dl.drag_of`): angle 355°. The JSON records
    this in `drag_line_source`.
  - Specks are cleaned automatically when the training set is built (`build_dl_dataset.py`,
    `clean_specks`). Coloured parts smaller than 0.1 % of the primer area (503 px) take the most
    common class on their border. The reviewed files are not changed. The rule applies to all
    169 labels, including the program's own specks in the accepted ones.
  - Result: 701 parts, 10,210 px, in 81 labels. These include the leftovers of other #5 and
    #97. The smallest real part is 5,406 px. The build also warns when a label has light blue
    but no arrow, or the reverse; there are none now. 3 new tests.
- **Training set built:** 169 samples (66 corrected, 103 accepted program labels, none left
  out), `dl/cartridge-dl-dataset.zip`, 206 MB; 5 folds grouped by case.

### #59 A small and mixed training set: what the model is told, and the limits to report
- **Question (author, 2026-11-22):**
  - The samples differ in firearm, calibre, clarity, file format and lighting.
  - Some are 3D height maps, others colour photos.
  - Does this hurt the training, and is the model told about these differences?
- **Findings:**
  - Normalisation removes size, position, file format and overall lighting.
  - Augmentation covers orientation, light direction, blur, compression and noise.
  - What remains: the photo versus hillshade appearance, firing-pin shapes and rare calibres.
  - Composition: 169 samples from 119 cases. There are 5 calibres (.380 ACP: 2 samples;
    .45 ACP: no 3D scans) and 86 firearm models, 79 of them with one sample. The aperture
    shear and dragged part cover 2.7 % and 1.4 % of the primer.
  - The folds group cartridge cases, not firearms. So for the three NIST firearms (78 of the
    87 NIST samples), the test cases come from a firearm the model has seen.
- **Decision:**
  - One model without metadata inputs. The network tells the scan types apart by itself,
    extra inputs invite shortcuts on 169 samples, and images of unknown origin still work.
  - The scan type balances the folds and splits the evaluation.
  - If one type is clearly worse, the options are:
    - a scan-type channel;
    - oversampling of rare types;
    - height input for the 3D scans;
    - more NIST data;
    - nnU-Net.
- **Recorded in:** `dl/README.md`, section "Training data: how the samples differ, and the
  limits this sets". It has the composition tables, seven limits to state with the results,
  and a one-paragraph summary of the limits.
- **Follow-up:** `compare_dl.py` reports results per scan type, per calibre, and for seen
  versus unseen firearms, with the spread across folds.

### #60 Comparison script: U-Net vs the classical program (`scripts/compare_dl.py`)
- **Goal:** score the out-of-fold predictions of the Kaggle run against the reviewed labels and
  against the 3D scans, with the limits of #59. Written while the full training ran on Kaggle
  (the quick run printed `QUICK RUN OK`).
- **Rules:**
  - Both methods are scored the same way: inside the primer, with the label maps clipped to the
    primer as in `run_dl.py`.
  - The classical program is scored on the 66 corrected samples only. On an accepted sample
    the reference is its own output.
  - The U-Net and the program are compared pair by pair, with a 95 % interval from a bootstrap
    over cartridge cases.
  - Results are split per scan type, calibre and seen or unseen firearm, with the spread over
    the folds.
- **Found while testing:**
  - **"All layers" missed wrong colours.** The first headline measure was the IoU of any colour
    versus none. It scored 1.00 on other #17, where the program painted a large area green that
    the reviewer made red. The headline is now the mean IoU over the four colours, plus pixel
    accuracy. With it, the program scores 0.68 on the corrected samples instead of 0.92.
  - **Photo vs 3D used the wrong zone.** The first draft used the 3D valid area. On Kong 246-3
    it gave 0.676 and 0.591, against the multi-scan fusion's 0.785 and 0.725. The cause was the outer
    band, where the photo and the 3D scan follow different labelling conventions.
    - The script now uses the multi-scan fusion's coverage. It was moved into
      `run_multiscan.scan_coverage`; the 9mm multi-scan rerun gives identical tables.
    - Registrations rebuilt from `multiscan_registration.csv` reproduce the multi-scan
      agreement: Fadul 2-1 0.886, Fadul 6-1 0.839, Kong 246-3 BF-S 0.785 and BF-R 0.725.
    - The rebuilt direction scores best, ahead of identity and the reverse.
    - The one untrusted registration (Fadul 4-2 photo) is left out.
- **Baselines that do not depend on the U-Net** (from a test run):
  - The classical program against the corrections, on the 66 corrected samples: mean IoU
    0.678 (3D 0.698, AFTE photos 0.647, NIST BF-R 0.867, NIST BF-S 0.709).
  - NIST photos against the 3D scan of the same case (49 photos): program 0.739, reviewed
    photo labels 0.759.
- **Tests:** 3 new (rebuilt registration, scores that see a wrong colour, case bootstrap). Also
  checked on the smoke run and on a synthetic full run of all 169 samples.

### #61 Dundee masks: an independent manual reference for the NIST photos
- **Source:** the author downloaded the University of Dundee masks into `AMCC/dundee_download/`
  (git-ignored).
  - The masks (DOI 10.15132/10000262), the predicted masks of UNet, Dense UNet and DeepLabv3+
    (DOI 10.15132/10000268), the Readme and the paper (Mookiah et al. 2025, FSI 375, 112554).
    CC BY 4.0. The automated download of 2026-11-20 had failed (403 / 401); a browser worked.
  - 1,703 NIST photos (BF-R / BF-S) from 12 NIST studies, each with a breech-face and a
    firing-pin mask, 512 x 512 px for the whole photo; split 72 / 8 / 20 % train / validate / test.
  - 14 photos have no firing-pin mask, for example Lightstone 7-3 BF-R.
- **Match with our data:** all 50 NIST photos (Fadul 6, Kong 24, Lightstone 20) have Dundee masks.
  Names are matched after removing separators and our `nist_fadul_` prefix
  (`scripts/dundee.py name_key`). A mask is stretched back to the photo's size and moved into
  the canonical frame with the normalisation transform. Overlays showed it concentric with our
  primer.
- **Their convention:** the masks are drawn circles.
  - The firing-pin circle covers the round crater, not the dragged part (Lightstone 4-1). It
    agrees best with our class 3 (crater IoU 0.90 vs 0.86 for classes 3+4, BF-R).
  - The breech-face ring reaches about 0.86 of the primer radius and covers the aperture shear,
    the dragged part and the gap around the crater. Its IoU with our breech face is about 0.5
    for every method, so it measures a different area and is not scored.
- **Added:** `scripts/compare_dl.py` comparison 8 (crater IoU, centre offset and radius ratio
  against the Dundee firing-pin circle).
- **First results, independent of the U-Net** (49 photos):
  - classical program: crater IoU 0.860 (BF-R 0.886, BF-S 0.841);
  - our reviewed labels: 0.865 (0.886, 0.850);
  - median centre offset about 10 px (2.5 % of the primer radius).
  - The two manual annotations agree at about 0.87; the program is close to that.
- **Unseen firearms:**
  - The other 1,491 Dundee photos come from 10 NIST studies outside our data: Hamby Hi-Point
    C9, Weller P95, Cary Persistence (Ruger P89), DeKinder/Tulleners (Sig Sauer P226), NBIDE
    and PopStat Colt, Glock, Ruger, S&W and Sig Sauer. Their study IDs come from the NRBTD
    "Search & Download" results for photo images.
  - `scripts/dundee_nist_links.py` walks the public study pages (study, firearm, cartridge
    case, file) and writes the direct NIST link of every photo that has a Dundee mask. It reads
    the size of a few files from the response headers and downloads no image.
  - Hamby: 60 photos, 154 MB (2.5 to 2.9 MB each); its "Full Study" zip (362 MB) also holds
    the 3D files.
  - 1 new test (name matching).

### #62 First U-Net results (Kaggle run of 2026-11-22)
- **Run:**
  - Kaggle, Tesla T4, 89 min. Full run: 5 folds of 80 epochs at 768 px, then the final model on
    all 169 samples, exported to ONNX.
  - `results.zip` (608 MB) was checked (CRC, no unsafe paths) and unpacked to `AMCC/dl/results`.
  - The final model runs locally with `run_dl.py` on the CPU, about 1.4 s per image.
- **Checkpoint choice:** each fold keeps the epoch with the best score on its own held-out fold,
  which could make the out-of-fold scores optimistic. The best epoch (55 to 80) scores at most
  0.007 above the last epoch, so the effect is negligible.
- **Results** (`../dl/compare/summary.md`; mean IoU over the four colours unless stated):
  1. **Out-of-fold vs the reviewed labels**, 169 samples: 0.758 (95 % CI 0.731-0.782), pixel
     accuracy 0.889.
     - By scan type: 3D 0.822, NIST BF-R 0.859, NIST BF-S 0.831, AFTE photos 0.677.
     - Weakest layer: aperture shear on AFTE photos (IoU 0.21). The model misses it or draws a
       full ring.
  2. **Corrected samples (66), U-Net vs classical:** 0.704 vs 0.678, difference +0.026 (CI
     -0.011 to +0.066), 32 better and 32 worse. This is not a significant difference overall.
     - 3D +0.056 (CI +0.017 to +0.099).
     - Drag arrow off by more than 15°: U-Net 2 of 50, classical 12 of 50. Presence agrees in
       0.97 vs 0.88 of the samples.
  3. **NIST photos vs the 3D scan of the same case**, 49 photos, an independent reference:
     - U-Net 0.781, classical 0.739, reviewed photo labels 0.759.
     - U-Net minus classical +0.042 (CI +0.017 to +0.068; 36 better, 8 worse).
     - U-Net minus reviewed +0.023 (CI +0.001 to +0.044).
     - A model trained on many reviewed labels agrees with the 3D better than the single
       reviews do. A likely reason is that it averages out the per-image noise and the bias of
       accepting nearly-right borders. The 3D labels follow the same conventions and reviewer.
  4. **Dundee firing-pin circles**, 49 photos: U-Net 0.870, classical 0.860, reviewed 0.865.
     No significant difference: U-Net minus classical +0.009, CI -0.006 to +0.027.
- **Finding: seen and unseen firearms cannot be separated with our data.** The unseen firearm
  models are all AFTE photos, and every NIST sample comes from a firearm seen in training. So
  the gap of 0.827 vs 0.680 mixes a new firearm with a web photo.
  - `compare_dl.py` now shows the split by scan type (5c) and states this.
  - NIST photos of unseen firearms with Dundee masks would separate the two
    (`dundee_nist_links.py`).
- **Script changes:** paired tables 7d and 8b (bootstrap over cases) and table 5c, so every
  number above comes from `compare_dl.py`.

### #63 NIST photos of unseen firearms: link table and downloader
- **Link table:** `dundee_nist_links.py` walked the 10 studies: 3,722 measurement files, 2,575
  of them photos.
  - 1,507 photos have a Dundee mask. 16 NBIDE photos are filed by NIST under both NBIDE and
    PopStat Ruger; `dedupe` keeps one, leaving 1,491 photos.
  - These, plus the 212 photos of Fadul, Kong and Lightstone, account for all 1,703 Dundee
    masks.
  - 297 of the 1,491 are in the Dundee test set.
  - Size: 2.6 to 3.3 MB per photo; 4.4 GB for all, 0.89 GB for the test photos.
  - Files: `dundee_download/nist_links.csv`, `nist_links_summary.csv`, `nist_measurements.csv`.
- **`scripts/download_nist_photos.py`** (standard library only):
  - By default it downloads the 297 Dundee test photos into
    `dundee_download/nist_photos/<study>/`.
  - It writes through a `.part` file, accepts only real PNG files, skips finished files on
    the next run and logs every file.
  - Tested offline with `file://` links: one PNG accepted, one non-PNG rejected, and the
    resume worked. `--dry-run` lists the selection and its size without any network use.
- **Why the test set:** the paper's three models (UNet, Dense UNet, DeepLabv3+) have published
  predictions for these images (DOI 10.15132/10000268), so all methods can be compared on the
  same unseen photos.
- **Also fixed: `.gitignore` hid the training code.**
  - The rule `dl/`, meant for the large `AMCC/dl/` folder (dataset, Kaggle results, training
    environment), also matched `cartridge-masking/dl/`. So `train_unet.py`, the Kaggle notebook,
    its generator and the README would never have been committed.
  - The rule is now anchored to the root (`/dl/`). `git check-ignore` confirms the code is
    tracked and the data stays ignored.
  - `/results.zip` (the 608 MB Kaggle download) is ignored too.

### #64 Colouring with the U-Net, and sheets to look at it
- **Question (author):** can the model be used to colour images?
- **Answer: yes.**
  - `run_dl.py` with the final model (ONNX, CPU, about 1.4 s per image) writes the same files as
    the classical program.
  - The input must be normalised first (`normalize_dataset.py`, which needs an `inventory.csv`).
- **Two colourings of the 169 samples,** in `AMCC/dl/colour/` (git-ignored):
  - `oof/<set>`: the cross-validation predictions. Each image is coloured by a model that
    never saw its cartridge case. This one shows the real quality.
  - `final/<set>`: the final model. It has seen these images, so it looks better than it
    would on new ones.
- **Added `scripts/dl_sheet.py`:** numbered sheets with the review numbers (original |
  classical | U-Net), 12 samples per sheet. They mark which classical results the reviewer
  corrected.
- **First look at 9mm #1-12** (cross-validation):
  - The U-Net sizes the crater better than the program on #5, #9 and #12.
  - It fixes the drag direction of #7.
  - Aperture shear stays the weak point: a full green ring on #8, small green specks on #1 and #12.

## Folder tidy-up (2026-11-22)

### #65 One place for each route: classical untouched, deep-learning code and data gathered
- **Problem (author):** the AMCC folder looked mixed.
  - 8 deep-learning scripts sat in `cartridge-masking/scripts/` next to the classical ones.
  - Two folders were called `dl`: `cartridge-masking/dl` (code) and `AMCC/dl` (data).
  - The deep-learning data was spread over four places at the top level.
  - There was clutter: an empty folder, an old smoke test, an old git worktree, and an unused
    14-image pack.
- **Rule:** the classical program keeps every path. It is committed and documented, so a
  move would break the documented commands.
- **Moves** (old path -> new path; entries #58-#64 use the old paths):

| Old | New |
|---|---|
| `cartridge-masking/scripts/{build_dl_dataset, run_dl, compare_dl, dl_sheet, reviewed_sheet, dundee, dundee_nist_links, download_nist_photos}.py` | `cartridge-masking/dl/` (same names) |
| `AMCC/dl/` | `AMCC/dl-data/` |
| `AMCC/dl/results/` | `AMCC/dl-data/kaggle-results/` |
| `AMCC/results.zip` (Kaggle download, kept at the user's request) | `AMCC/dl-data/kaggle-results.zip` |
| `AMCC/cartridge-labels-reviewed/` | `AMCC/dl-data/labels-reviewed/` |
| `AMCC/dundee_download/` | `AMCC/dl-data/external/dundee/` |

- **Deleted** (user's approval):
  - `AMCC/dl/smoke/`: the CPU smoke run of #58, 282 MB.
  - `scratch_m3/`: empty.
  - `cartridge-other-calibers/`: the earlier 14-image AFTE pack, never normalised or used, 4 MB.
  - The worktree `.claude/worktrees/m3-review-sheet`: removed with `git worktree remove`. It was
    clean, its commit is in `main`, and the process that held it had ended. 530 MB.
- **Code:**
  - `dl/dl_paths.py` holds every data path of the route. The scripts take their defaults from
    it, so a move of the data needs one change.
  - The deep-learning scripts reach the classical ones (`annotate`, `run_multiscan`) through
    `cartridge-masking/scripts` on `sys.path`.
  - `annotate.py` stays in `scripts/` (both routes use it); only its review
    output moved.
  - The module is called `dl_paths`, not `paths`, so it cannot clash with another package.
- **`.gitignore`:**
  - `/dl-data/*` is ignored, except `labels-reviewed/` (the author's corrections, tracked)
    without its regenerable sheets.
  - Added `cartridge-images-v2-other/` and `.claude/`, which were never to be committed but had
    no ignore rule.
  - Dropped the rule for the deleted pack.
- **Docs:**
  - New `AMCC/FOLDERS.md`, a folder map with the part and git status of each folder.
  - Updated `dl/README.md`, `labels-reviewed/README.md`, `DATA_SOURCES.md`, and a status note
    in `HANDOVER.md`.
- **Checks:**
  - Full test suite: 57 passed, 1 skipped.
  - `compare_dl.py`: `per_sample.csv`, `photo_vs_3d.csv` and `dundee_crater.csv` are
    byte-identical; `summary.md` differs only in two path strings.
  - `build_dl_dataset.py` rebuilt into a scratch folder: `meta.csv` and all 340 files are
    byte-identical.
  - Smoke runs of `run_dl` (oof and final model), `dl_sheet`, `reviewed_sheet`,
    `download_nist_photos --dry-run` and `dundee_nist_links --help`.
  - The moved `.venv-train` still imports torch, torchvision and onnx.

### #66 Unseen-firearm test: inventory, normalisation, pipeline check
- **Photos:** the author downloaded the 297 Dundee test photos of the 10 unseen studies
  (`dl/download_nist_photos.py`): 297 of 297 OK, 902 MB, all readable.
  - 296 photos are 2592 x 1944 px; one PopStat Sig photo is 3648 x 2736 px.
  - The NIST photo scale is set per image width, so that photo is handled.
- **`dl/nist_unseen_inventory.py`** writes `inventory.csv` in the schema of
  `normalize_dataset.py`.
  - Calibre, brand, model and firing-pin class come from the public NIST page of each firearm
    (189 firearms), cached in `nist_firearms.csv`.
  - Lighting comes from the file name (`... BF R`, `_BFR`, `-BF-R`; Cary and Weller put R or S
    before "BF").
  - The case name is the file name without the lighting, so the BF-S and BF-R photos of one case
    pair up.
  - Decisions:
    - NIST's calibre group ".38/.357" (27 Colt revolver photos) is scored as .38 Special: .357
      Magnum has the same case head and primer size. The mapping is in the DL script, so the
      classical calibre registry is unchanged.
    - "NBIDE R BF": the 2 photos are ring light, checked by eye against the BF-R and BF-S
      photos of Hamby and DeKinder.
  - Result: 297 photos, none left out (270 9mm, 27 .38/.357).
- **Normalisation:** `normalize_dataset.py` takes about 10 s per photo.
  - `dl/normalize_parallel.py` splits the inventory by study into 4 balanced parts, so the
    BF-S / BF-R pairs stay together, runs them as parallel processes and merges the outputs.
  - Finding: with 4 processes the total speed stayed at about 9.5 s per photo, because a single
    process already uses the 16 cores. The split is kept for reproducibility; it does not save
    time.
- **`dl/compare_unseen.py`:**
  - It scores our crater (class 3), the classical program and the U-Net (final model) against
    the Dundee firing-pin circle.
  - On the same photos it scores the published UNet, Dense UNet and DeepLabv3+ predictions,
    raw and post-processed.
  - Everything is scored in our canonical frame. The published models are also scored in
    their own 512 px frame, as a check of the frame change.
  - A reference level is added: our reviewed labels against Dundee on our own NIST photos,
    0.865.
  - The paper reports a firing-pin IoU of 0.941 for DeepLabv3+, 0.930 for UNet and 0.922 for
    Dense UNet on its 339 test images.
- **Pipeline check** on 3 photos (Hamby BF-R, PopStat Glock BF-S, Cary BF-R) in a scratch folder:
  - Normalised primer radii were 877-883 px, which agrees with the NIST photo scale.
  - The published models scored the same in both frames (difference at most 0.001).
  - The examples figure is correct.
  - The Glock photo shows the difference in conventions: Dundee circles only the round part of
    the elongated firing-pin impression.
- **Tests:** 4 new (name rules, calibre groups, split, merge).
- **Next:** the author checks the normalisation (numbered sheets, checkpoint rule). Then the
  classical and U-Net colouring, and `compare_unseen.py`.

### #67 Unseen-firearm normalisation: centre from the concentric pocket band
- **Problem (author's review of the 297 numbered sheets):** 24 primer circles were wrong.
  - Numbers: 40, 46 (DeKinder), 53, 54, 57, 60 (Hamby Hi-Point), 76 (Colt), 115, 117, 130
    (Glock), 143 (Ruger), 182, 192, 198, 210 (S&W), 237, 240, 261, 263, 270, 273, 275 (Sig),
    278, 296 (Weller P95).
  - The author's observations:
    - On #53-60 the circles are centred on the firing pin, which is not at the primer centre.
    - In many of the wrong photos the dark ring is cut off at the top and bottom.
    - The author asked whether the cut-off causes the error.
- **Cause:**
  - The cut-off is normal for these photos.
    - The gap lies at R = 880 px, while the half-height of the photo is 972 px.
    - Measured around the approved centres, the dark pocket band runs from the primer-face edge
      (0.68-0.87 R) to the outer edge of the pocket (1.13-1.32 R).
    - So the outer part of the band is beyond the top and bottom border in nearly every photo:
      only 65-85 % of that ring is in the frame. This includes the photos that were right.
  - The root cause is the centring, which the cut-off makes worse.
    - The detection starts at the symmetry centre (edges aligned with the radius, 0.18-1.1 R).
      The firing-pin impression dominates it.
    - The gap ring is refined around that start. With a wrong start, and with the rays that leave
      the image, the ring has little support and is rejected (97 of 297 photos). The circle then
      stays at the start.
    - The face-edge centring (DEVLOG #44) is accepted only when the bright face ring is 0.75-0.95
      of the expected radius. It fails when the face is not a clean bright circle: the
      rectangular flattened area of a Glock, the large off-centre firing pin of the Hi-Point, side
      light.
    - Then the circle stays on the firing pin (#53, 57, 76, 117, 182, 192, 270, 278: the final
      centre is the symmetry centre).
- **Fix:** `primer.py`, `detect_primer_photo(..., closeup_centre="band")`, used through
  `normalize_dataset.py --closeup-centre band`.
  - The score `band_concentricity` measures how concentric the band is around a candidate centre.
    - The image is unwrapped around the candidate over 0.62-1.36 R.
    - Each ray is high-passed along the radius, which removes the lighting gradient.
    - The in-frame samples are averaged over the angles. The score is the mean square of this
      profile.
    - Around the true centre the rings (face edge, gap, outer edge of the pocket) are straight
      columns, so the mean keeps their contrast. Around a wrong centre each ring becomes a sine
      wave and the mean is smeared.
    - Samples outside the photo are left out, so a band cut off by the border does not bias the
      score. The firing pin lies inside 0.6 R and does not enter it.
  - The search `find_band_centre`:
    - A coarse grid with a step of 0.05 R covers the central 30 % of the photo, on a working
      image with R = 110 px. The approved centres lie within 6 % (x) and 9 % (y) of the image
      centre.
    - A local search starts from the 3 best separated grid points.
    - The best result is refined on a working image with R = 440 px. This takes 4-5 s per photo.
  - The radius comes from the per-angle gap valley ring (+-5 % of the expected radius, as before)
    when its centre is within 3 % R of the band centre. Otherwise it is the valley of the
    angular-median profile around the band centre.
  - New review flags:
    - a flat score peak (less than 1.5 x the score 0.05 R away);
    - a second local maximum nearly as good (more than 0.8 of the best);
    - a gap radius more than 3 % off the expected radius.
    - The rejection flags of the start steps are dropped, because the band centre replaces them.
    - Two old checks are kept in the log but are not review reasons with band centring.
      - The profile contrast of the gap in the +-5 % window: the window lies inside the dark band.
        In the first run it flagged 70 of 297 photos whose circles were right. The radius comes
        from the per-angle gap ring, whose support is still checked.
      - The primer / face ratio (1.10-1.40): the face edge is drawn only for the review. It lies at
        0.68-0.87 R, a ratio of 1.15-1.47, so 1.40-1.47 is normal.
  - The default stays "face". The approved M5 and 9mm normalisations do
    not change. `dl/normalize_parallel.py` uses "band".
- **Tried first and dropped:** gradient voting (a circular Hough transform on the two band edges,
  with their polarity), then a joint fit of two concentric circles.
  - On side-light (BF-S) photos the polarity of the edges flips on the lit side.
  - The centre moved 100-165 px on PopStat Colt BF-S photos that were right.
  - BF-S / BF-R pairs disagreed by up to 122 px.
- **Checks of the new centring (prototype run on all 297 photos):**
  - Polar unwraps around the old and the new centre: the rings are straight around the right
    centre and sine waves around a wrong one. All 24 reported photos have straight rings around
    the new centre (checked on #40, 46, 53, 117, 278 and others).
  - Of the 273 approved photos, the new centre is within 7 px of the old one for half of them,
    and within 26 px for 90 %.
    - 15 approved photos moved more than 50 px. Their polar views show that the old centre was
      wrong (#156, 202, 217, 259: sine waves of about 100-190 px). The author had not noticed
      them on the small sheet panels.
  - BF-S / BF-R pairs (the same case, the same position): the 19 pairs agree within a median of
    6 px and at most 17 px, without the pair override.
  - Earlier approved NIST close-ups, a set the method was not tuned on:
    - 6 Fadul 9mm photos and 44 Kong / Lightstone photos (M5).
    - New vs approved centre: median 0.6-0.8 % R, at most 3.7 % (Kong 252-2, where both
      lightings moved the same way).
  - Tests: 2 new, on a synthetic close-up whose firing pin is off-centre and whose band is cut
    off at the top and bottom.
- **Result** (`dl/normalize_parallel.py --closeup-centre band`, 297 photos, 17 min with 4 parts):
  - Output in `external/dundee/nist_normalized/`. The first run is kept as
    `nist_normalized_v1_face/` for the record.
  - All 24 reported circles moved, by 75-229 px (median 120).
  - Of the 273 approved photos, 53 moved by more than 2 % R and 15 by more than 50 px. The other
    220 stayed within 2 % R (median shift of the approved photos: 7 px).
  - Primer radius: median 881 px at full size, 2-98 % range 848-900 px.
  - Flagged for review: 17 of 297 (124 in the first run).
    - 16 have a gap radius 3.1-4.3 % off the expected radius.
    - 1 has a second band centre nearly as good (#80, 0.87).
  - `dl/normalization_change_sheet.py` (new) draws the 77 photos that moved by more than 2 % R,
    with the old circle in red and the new one in green, numbered as in the review sheets.
  - Tests: 1 new (change table). Full suite: 64 passed, 1 skipped.
- **Next:** the author checks the change sheets (and, if wanted, the full review sheets) before
  the classical and U-Net colouring.
- **Outcome:** the author approved the new normalisation on 2026-11-23.

### #68 Unseen-firearm test: results
- **Runs** on the approved normalisation (DEVLOG #67), 297 photos each:
  - Classical program (`scripts/run_m3.py`, unchanged): no failures, a crater on every photo.
    It flagged 36 % of the photos for review. Time: 6-20 s per photo, because it shared the CPU
    with the U-Net run.
  - U-Net, final model (`dl/run_dl.py --model`): median 1.7 s per photo on the CPU.
- **Changes to `dl/compare_unseen.py`:**
  - Numbered result sheets in `compare/sheets/`: 25 sheets, with the numbers of the normalisation
    review sheets.
    - Panels: the photo with the Dundee circle, the classical program, the U-Net (both with all
      their layers), and the published DeepLabv3+ crater.
    - The white outline is the Dundee circle; the captions give the crater IoU; a red badge marks
      a flagged normalisation.
  - `per_photo.csv` gets the review number.
  - The summary gets three additions:
    - U-Net minus classical, per lighting;
    - the photos where one of our methods scores below 0.5;
    - how many of them the classical program flagged itself.
  - `examples()` now skips photos that lack one of the three methods; a test on a partial run
    had crashed it.
  - Tests: 1 new (`low_scores`). Full suite: 65 passed, 1 skipped.
- **Result:** crater IoU against the Dundee circles, in our canonical frame, on 297 photos of 278
  cartridge cases. The 95 % intervals come from a bootstrap over cases.

  | Method | Mean | 95 % CI | Median | IoU >= 0.8 | IoU < 0.5 |
  |---|---|---|---|---|---|
  | U-Net (ours) | 0.894 | 0.887-0.902 | 0.912 | 90 % | 0 |
  | Classical program | 0.862 | 0.845-0.878 | 0.905 | 83 % | 11 |
  | DeepLabv3+ (published; trained on these studies) | 0.940 | 0.936-0.944 | 0.947 | 99.7 % | 0 |

  - **U-Net minus classical, paired:** +0.032 (+0.017 to +0.047). The U-Net is better by more
    than 0.02 on 102 photos, the classical program on 69.
    - Ring light (BF-R, 157 photos): -0.004 (-0.013 to +0.004), no difference.
    - Side light (BF-S, 140 photos): +0.073 (+0.046 to +0.102). The U-Net's whole lead comes from
      side light.
  - **Against the reference level:** on our own NIST photos (firearms seen in training), the
    U-Net scored 0.870, the classical program 0.860 and our reviewed labels 0.865 against Dundee
    circles. Neither method scores lower on the unseen firearms. The photo sets differ, so this
    comparison is rough.
  - **Published models:** DeepLabv3+ 0.940, UNet 0.928, Dense UNet 0.925.
    - They score the same in their own 512 px frame as in ours, so the frame change does not
      affect the scores.
    - They were trained on other photos of these studies and firearms, in Dundee's convention.
      Their lead over our U-Net (0.046) is an upper reference, not a fair comparison.
  - **Size:** the median radius ratio (method / Dundee) is 1.00 for all three methods, so there
    is no systematic size difference between the two conventions.
  - **By study:**
    - The U-Net is lowest on the Glock (0.844), the Weller Ruger P95 (0.845) and the Colt
      revolvers (0.867).
    - The classical program is lowest on the Colt (0.769), the Weller (0.810) and the Glock
      (0.812).
- **Failures (looked at on the sheets):**
  - **Classical program:** 11 photos score below 0.5; 10 of them are side light.
    - **Too large** (radius ratio 1.36-1.89), on Ruger and Weller P95 photos (#141, 145, 146, 148,
      280, 296): the outline follows an outer ring around the crater instead of the crater rim.
    - **Too small** (0.29-0.70), on Colt revolver photos under side light (#80, 81, 91, 95): the
      large, shallow crater has a weak rim, so the program takes an inner feature.
    - **Wrong place** (#117, Glock, IoU 0): the crater went to a second dark round mark below the
      firing-pin impression. The U-Net got this photo right (0.87); the published DeepLabv3+
      scored 0.66.
    - The program flagged 9 of the 11 itself; #95 and #148 were not flagged. It flags 36 % of
      all photos.
  - **U-Net:** no photo scores below 0.63. The lowest is #80, the photo with a rival band centre.
    The weaker photos (0.66-0.79) have outline errors, not misses:
    - Part of the crater is labelled aperture shear or drag, on S&W and Glock photos with a
      rectangular flattened area (#111, 124, 133, 186-188, 202).
    - The crater is too small on some Weller photos (#292, 295; median radius ratio 0.92 on
      Weller).
    - The crater is too large on some Ruger and Colt photos (#94, 142).
    - The lit side of the crater is left out under side light (#243).
- **Conclusion:**
  - The test covers 10 studies of firearms that neither method saw. On them the U-Net keeps its
    level and is more robust than the classical program: it misses no crater and clearly leads
    under side light.
  - Under ring light the two methods are equal.
  - The published models, trained on these firearms, stay ahead by 0.046.
- **Outputs:** `dl-data/unseen/classical/`, `unseen/unet/` and `unseen/compare/` (`summary.md`,
  `per_photo.csv`, `examples.png`, `sheets/`).
- **Note on "unseen" (checked on 2026-11-23, while comparing the author's new test set):**
  - The firearms are unseen: no photo or scan of these guns is in the training data.
  - Some firearm models are not unseen. Ruger P89, P94 DC, P95 / P95DC, Sig Sauer P250 and S&W
    39-2 appear in training: one AFTE photo each (CTS scans for the P94 DC), and Fadul's Ruger P95
    (6 photos and 6 scans). Brand names are matched with their short forms (S&W, Sig, H&K).
    - This covers 72 of the 297 photos: all of Cary and Weller, 10 PopStat Ruger, 4 PopStat S&W
      and 2 PopStat Sig.
  - The scores do not depend on it:
    - U-Net: 0.898 on the photos of seen models, 0.893 on the other 225.
    - Classical program: 0.863 and 0.862.

### #69 Held-out test pack: overlap check, inventories, normalisation
- **The pack:** `AMCC/cartridge-test-set.zip`, built by the author on 2026-11-22. It holds 406
  files:
  - 123 AFTE photos: 9mm 54, .40 S&W 33, .45 ACP 36. The author checked the headstamp of each.
  - 90 NIST cases of 9 studies: BF-S photo, BF-R photo and x3p scan each, plus 10 Hamby 3DVM
    renderings.
  - 3 Wikimedia photos.
  - It is unpacked to `AMCC/cartridge-test-set/`, which git ignores (AFTE images).
- **Overlap check** (scratch script, files read from the zip):
  - Methods: SHA-256 of every file; NIST download ids; NIST case ids; AFTE numbers, links and
    models; image similarity (normalised cross-correlation of 64 px thumbnails, every pair).
  - **Training packs:** no overlap.
    - No identical file, no similar image (best AFTE match 0.88; duplicates score 1.00).
    - No shared AFTE number, link or AFTE model.
  - **Photos of the unseen-firearm test (DEVLOG #66-#68):**
    - 33 NIST photos are the same files.
    - 29 of the 90 cases appear there (54 photos).
    - All 9 studies are among its 10 studies.
  - **Firearm models seen in training:** 25 cases, other guns of the same model. Ruger P89 (all of
    Cary and 2 PopStat), Ruger P95DC (all of Weller and 1 PopStat), Ruger P94 DC and S&W 39-2
    (1 each).
    - The pack's README says "zero overlap" by model. That holds for the AFTE photos, not for
      these NIST cases.
    - The same applies to the unseen-firearm test, see the note under #68.
  - Within the pack: no duplicates. Two Hamby 3DVM renderings look alike (0.96) but are
    different files of different cases.
- **`dl/testset_inventory.py`:** writes `inventory_nist.csv` and `inventory_afte.csv` next to
  the pack's inventory, in the schema of `normalize_dataset.py`.
  - The study and firearm names follow `dl/nist_unseen_inventory.py`.
  - The case and firearm ids come from the cached NIST measurement table: 279 of 280 files match
    by study and file name, and every case has one id.
  - Brand, model and firing-pin class come from the NIST firearm pages: 33 new pages were read
    and added to the cache.
  - Columns added: Dundee mask and split (151 photos), overlap with the unseen test,
    `model_in_training` (brand short forms S&W, Sig, H&K matched).
  - Left out: the Wikimedia photos (960 px thumbnails with several cases in one frame; .32 S&W
    and .223 Rem are not in the registry) and the 3DVM renderings.
- **Normalisation:**
  - NIST: `normalize_dataset.py --closeup-centre band`, as in #67.
  - AFTE: the default settings.
  - **NIST photos (180):**
    - Primer radius at full size: median 881 px, range 841-903 px.
    - 23 flagged:
      - 7 BF-S / BF-R pairs whose centres differed by 31-71 px; the pair rule used the detection
        with more ring support for both photos.
      - 11 photos with a gap radius 3.3-3.7 % off the expected radius.
    - The 33 photos that are also in the unseen test got exactly the circles approved there
      (0 px difference).
  - **x3p (90):**
    - The centre is the centre of the measured disc; the radius is the SAAMI primer radius
      (709 px at 3.125 um).
    - 36 flagged:
      - 33 have a ragged edge of the measured area (corner artefacts on the Cary scans);
      - 5 DeKinder and Hamby scans have a measured face larger than expected (#192, 196, 197, 199,
        211).
    - On the first sheet the centring looks right.
  - **AFTE (123):** 6 flagged:
    - weak gap contrast (#10, 11, 32);
    - primer / rim ratio (#19, 117);
    - ring centre far from the symmetry centre (#64).
    - On the panels all look right except #117 (Sig P938): the photo is cropped close and the rim
      circle is wrong, so the primer circle needs the author's check.
- **`dl/compare_testset.py`** (written for the next step):
  - Each photo is scored in every colour against the classical 3D result of the same case.
    The 3D result is mapped into the photo with the multi-scan registration (trusted only) and
    compared where both scans decide the labels.
  - Also scored: the drag arrow (present, angle), and the crater against the Dundee circles.
  - Numbered sheets for the photos, the 3D results (the reference) and the AFTE photos.
  - Tests: 3 new.
- **Next:** checkpoint. The author checks the review sheets of `dl-data/testset/nist_normalized/`
  (photos 1-180, 3D 181-270) and `afte_normalized/` (1-123). Colouring starts after that.

### #70 Held-out pack: the author's normalisation review (face circles, one AFTE circle)
- **Problem (author's review of the #69 sheets):**
  - NIST photos #23, 24, 31-34, 37, 38: the magenta circle (primer-face edge) was wrong. All 8 are
    DeKinder cases fired with Wolf ammunition (SS009, SS215, SS314, SS430, both lightings).
  - AFTE #117 (Sig Sauer P938): the green circle sat a little up and to the right of the primer,
    not on its edge.
- **Cause:**
  - **Face circle:**
    - With band centring the face edge is drawn for the review only (#67). It was searched
      between 0.62 and 0.92 of the expected radius.
    - The flat face of the Wolf primers reaches 0.93-0.96 of the gap radius, outside that window,
      so an inner texture step was taken (0.67-0.75 R).
    - The green circle, the centring and the normalised images were right. The face circle of a
      photo is not used by the normalisation or the colouring (only the x3p face radius is used,
      for the multi-scan coverage).
  - **AFTE #117:** the photo is cropped close.
    - The case rim was taken on the headstamp letters (primer / rim 0.608, flagged), so the gap
      search had no anchor.
    - The ring fit stayed near the symmetry centre, which the large off-centre crater pulls up and
      to the right; ring support was 0.37.
- **Fix:**
  - **`primer.py`, band path only:** the face edge is searched from 0.62 E up to the gap
    (r_gap - 0.03 E).
    - Checked on all 477 band-centred photos (297 of the unseen test, 180 of the pack).
    - The face circle moves by more than 3 % on the 8 reported photos and on one Glock photo
      (CBS776US BF-S: #86 here, #113 in the unseen test; 0.79 -> 0.95 R, now at the face edge).
    - In the unseen test it also moves on #40 and #46, the same Wolf photos. 6 others move by
      1-2 %.
    - No centre or radius changes.
  - **AFTE #117, tried and dropped:** re-centring full-head photos with an implausible
    primer / rim ratio on the concentric pocket band, then re-fitting the gap ring within +-10 %.
    - On #117 the re-fitted ring was not better supported than the first fit, so it did not apply.
    - On an approved M5 photo also flagged for its ratio (Sig P250 #608) it moved a right circle
      27 px onto an inner ring.
  - **AFTE #117, used:** `normalize_dataset.py --corrections <csv>`.
    - A circle set on the author's review replaces the detected one. The sample stays flagged,
      with the note as its reason, and the method ends in "+ circle set on review".
    - `dl-data/testset/normalization_corrections.csv` holds one row, #117:
      - centre (775.5, 539.1) from `find_band_centre` (radius 265 as the scale);
      - radius 285 px, the dark gap of the angular-median profile around that centre (dark from
        263 to 297 px, darkest at 287).
    - Compared on a zoomed view with the old circle and a per-angle ring fit (775, 549, r 287),
      which sat too low at the bottom.
  - Tests: 2 new (the face edge up to the gap, on a synthetic Wolf-like close-up; a correction in
    the dataset script).
- **Result:**
  - The pack is normalised again: NIST into `nist_normalized/`, AFTE into `afte_normalized/`. The
    first runs are kept as `*_run1/`.
  - NIST: all 270 circles are identical to the first run. 13 face circles moved by more than 1 px.
    59 samples are flagged, as before.
  - AFTE: only #117 changed. 6 samples are flagged, as before.
  - The numbering is unchanged. The author was sent the 11 changed review panels as images (the
    author was working from a phone).

### #71 Held-out pack: colouring and first comparison (3D reference not yet checked)
- **Runs** (after the author approved the normalisation, #70):
  - Classical program: `run_m2.py` (90 scans), `run_m3.py` (180 NIST photos, 123 AFTE photos)
    and `run_multiscan.py` (90 cases). No failures.
  - U-Net, final model: `run_dl.py` on all 393 images.
  - Registration BF-S -> 3D was trusted for 83 of 90 cases. Rotations were within +-10 deg,
    median 0. BF-R -> BF-S was trusted for all 90.
- **Fixes to `dl/compare_testset.py`:**
  - The registration table is read from the single output folder; `compare_dl.registrations()`
    looks one level down.
  - Boolean columns are cast after the Dundee rows: their NaN had made the columns object type,
    and `~` gave -2.
  - Every sheet strip is also saved alone, for phone-sized views.
- **Results:** `dl-data/testset/compare/summary.md`. Photo against the classical 3D result of the
  same case, 166 photos of 83 cases:
  - **Mean IoU over the colours present:** U-Net 0.577, classical 0.580. The difference is -0.003
    (-0.031 to +0.024).
    - Each colour favours the U-Net (below). The mean is level because the U-Net draws green on
      66 of 120 photos where the 3D result has none (classical: 25). A colour drawn where the
      reference has none adds an IoU of 0 to that photo's mean.
  - **Per colour, on the photos whose 3D result has that colour:**
    - red: 0.819 vs 0.784, +0.035 (+0.022 to +0.049);
    - purple: 0.805 vs 0.767, +0.039 (+0.023 to +0.058);
    - green (46 photos): 0.150 vs 0.054, +0.096 (+0.022 to +0.167);
    - light blue (100 photos): 0.322 vs 0.279, +0.043 (-0.014 to +0.094).
  - **Drag arrow:**
    - Present / absent agrees with the 3D result: 86 % (U-Net) vs 77 % (classical).
    - Within 15 deg of the 3D arrow: 80 % vs 74 %.
  - **Crater against the Dundee circles** (151 photos): U-Net 0.900 (0.889-0.909), classical 0.870
    (0.847-0.887). IoU < 0.5: 0 vs 4. This is the level of the unseen-firearm test (#68).
- **Why the 3D scores are low (looked at on the sheets):**
  - NIST's breech-face scans leave the firing-pin impression unmeasured: 95-98 % of every 3D
    crater is no-data. The same holds for the training scans (Fadul, CTS, Kong, Lightstone: 98 %).
    So the 3D crater is the unmeasured hole, as in the reviewed training labels.
  - On Glock and S&W cases with a flattened area the hole covers the whole area, and the 3D
    program coloured all of it as crater (#228, #246). Its crater radius exceeds 0.45 R on 4 scans.
  - Some trusted registrations look shifted (#198, #213). On #213 the crater is not centred in
    the measured disc.
  - 13 cases have both photo methods below 0.45 mean IoU against the 3D result: 3D #198, 204,
    207, 213, 215, 217, 228, 229, 238, 240, 246, 247, 256.
  - Green and light blue cannot be judged from these numbers until the reference is checked. The
    3D aperture shear is the weakest layer (#62), and here the reference is the raw program
    output, not reviewed labels as in comparison 7 of #62.
- **Next:**
  - The author checks the 90 3D results (sent as images) and the 13 suspect cases.
  - Rejected cases are left out with `--exclude`, and the comparison is re-run.

### #72 Held-out pack: the author's check of the 3D reference, final comparison
- **The author's check** (90 3D results and the 13 suspect cases, sent as images):
  - **Suspect cases:** only 3D #207, 215 and 217 are right. 3D #198, 204, 213, 228, 229, 238, 240,
    246, 247 and 256 are wrong (wrong colouring, or a 3D result that does not line up with the
    photo).
  - **All 90 results:**
    - Wrong: #184, 198, 205 (should lie further right), 213, 216, 227, 228, 229, 246, 247.
    - Green where there should be none: #192, 194.
    - Green missing on the left: #221-225.
    - Light blue where there should be none: #199, 250, 260, 267.
    - Light blue wrong: #239.
    - Light blue partly covered by red: #218.
  - In all, 27 of the 90 classical 3D results were rejected. That is the classical 3D program's
    error rate on these unseen firearms, by the author's eye.
- **Comparison without the 27 cases** (`dl/compare_testset.py --exclude ...`): 59 cases and 118
  photos with a trusted registration.
  - **Per colour, on the photos whose 3D result has that colour:**

    | Colour | n | U-Net | Classical | U-Net minus classical (95 % CI) |
    |---|---|---|---|---|
    | red, breech face | 118 | 0.833 | 0.798 | +0.035 (+0.018 to +0.050) |
    | purple, crater | 118 | 0.853 | 0.805 | +0.048 (+0.026 to +0.074) |
    | light blue, dragged part | 64 | 0.394 | 0.313 | +0.081 (+0.017 to +0.141) |
    | green, aperture shear | 30 | 0.191 | 0.049 | +0.143 (+0.050 to +0.233) |

  - **Drag arrow:**
    - Present / absent agrees with the 3D result: 91 % (U-Net) vs 79 % (classical).
    - Within 15 deg: 86 % vs 78 %. Median angle difference: 6.2 vs 8.3 deg.
  - **Mean IoU over the colours present:** 0.628 vs 0.619, +0.009 (-0.027 to +0.045). The U-Net
    draws green on 42 of the 88 photos whose 3D result has none (classical: 16). Each such photo
    adds an IoU of 0 to its mean.
  - **By lighting (mean IoU):**
    - Ring light: classical 0.672, U-Net 0.648.
    - Side light: U-Net 0.608, classical 0.566.
- **Conclusion:**
  - Against 3D references the author accepted, the U-Net is better on every colour, and the drag
    arrow agrees more often.
  - Green stays weak for both: below 0.2 IoU, and the U-Net often draws it where the 3D result
    has none.
  - The crater against the independent Dundee circles confirms the unseen-firearm test: U-Net
    0.900, classical 0.870 (151 photos).

### #73 Held-out pack, AFTE photos: the author's verdict where the two methods differ most
- **Selection:** AFTE photos have no reference. The 12 of 123 where the classical and U-Net maps
  agree least were sent to the author as images (photo | classical | U-Net). Agreement between
  the two maps: mean IoU 0.20-0.35; median of all 123: 0.58.
  - They are 5 .45 ACP photos (#43, 47, 53, 62, 66) and 7 9mm photos (#83, 85, 96, 97, 108, 117,
    123).
- **The author's verdict (2026-11-24):**
  - U-Net better on 10: #47, 53, 62, 66, 83, 85, 96, 97, 108, 123.
  - Classical better on 1: #43.
  - Neither good on 1: #117, the close-cropped Sig P938 whose circle was set on review (#70).
  - Saved as `dl-data/testset/compare/afte_author_verdicts.csv`.
- **Seen on the sheets:**
  - The classical drag arrow often points away from the visible drag (#47, 66).
  - The U-Net sometimes draws aperture shear (green) where there is none.
- **Meaning:** on firearm models outside the training data (AFTE, .45 ACP and 9mm), the U-Net
  wins most of the cases where the two methods disagree most.
  - This is a judgement by one person on a selection of the hardest disagreements, not a score
    over all 123 photos.
