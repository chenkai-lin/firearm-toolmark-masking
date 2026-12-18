# Results by scan type and firearm, and the known issues

All numbers on this page come from the author's own run of the program (Windows 11,
Python 3.13.13, the library versions in `requirements.txt`) on 169 samples:

| Set | Samples | Calibers | Scan types |
|---|---|---|---|
| 9mm baseline | 35 | 9mm Luger | 23 AFTE photos, 6 NIST side-light photos (BF-S), 6 NIST 3D scans (x3p) |
| Other calibers | 134 | .40 S&W, .45 ACP, .380 ACP, .38 Special | 59 AFTE photos, 22 BF-S, 22 ring-light photos (BF-R), 31 x3p |

The same run regenerated from the raw images is pixel-identical to the results in the
package (see "Reproducibility" in the main README).

## 1. Evidence used

| Evidence | Covers | What it shows |
|---|---|---|
| Hand-labelled ground truth (IoU per layer, drag-direction error) | 12 samples of the 9mm set: 6 AFTE photos, 6 3D scans | accuracy, optimistic: see the note below |
| Photo vs 3D scan of the **same** cartridge case | 28 cases: Fadul (9mm), Lightstone (.40), Kong (.38 Spl) | how much each photo type agrees with the 3D scan |
| Detection statistics and the program's own `needs_review` flag | all 169 samples | behaviour per scan type, caliber and firearm type |
| Visual review of every result by the author (numbered review sheets) | all 169 samples | the known issues in section 4 |

IoU (intersection over union) is 1 for a perfect match and 0 for no overlap. The hand labels were drawn by correcting the program's output (napari, `annotate.py --prefill`), so the scores are biased upwards; the 3D labels were accepted almost unchanged. The 6 photos were chosen to include known problems, which biases the photo scores downwards.

## 2. By scan type

| | 3D scan (x3p) | NIST photo, side light (BF-S) | NIST photo, ring light (BF-R) | AFTE photo |
|---|---|---|---|---|
| Samples | 37 | 28 | 22 | 82 |
| Primer radius in the original image (median) | 709 px | 879 px (9mm: 435 px, half resolution) | 880 px | 272 px, enlarged x1.5 |
| File format | x3p height map | PNG (lossless) | PNG (lossless) | JPEG, 1.3 bit/pixel |
| Sharpness of the breech face (median, normalised photo) | - | 24 300 | 24 300 | 3 000 |
| Accuracy vs hand labels (9mm) | breech face 0.998, crater 1.000, aperture shear 0.86, drag present/absent right 6/6, direction error median 3.4 deg | - | - | breech face 0.92, crater 0.77 (median 0.84), aperture shear 0.12, drag present/absent right 4/6, direction error median 3.7 deg |
| Agreement with the 3D scan of the same case (crater IoU) | reference | Lightstone 0.88, Kong 0.87, Fadul 0.79 | Lightstone 0.92, Kong 0.92 | - |
| Drag direction vs the 3D scan (median difference) | reference | Lightstone 7.8 deg, Fadul 14 deg | Lightstone 2.3 deg | - |
| Known issues | 1 | 0 | 1 | 13 |

- **3D scans are the most reliable source.** The height map shows the crater, the
  striations of the aperture shear and the drag directly; lighting plays no role. The
  scanners measured only about half of the primer disc (median 51 %), so the outer breech
  face is missing; the multi-scan fusion fills it from the photos.
- **NIST photos are good.** They are sharp, lossless and taken under controlled light.
  Ring light (BF-R) gives the most consistent crater and drag; side light (BF-S) shows
  striations better but the shadows shift the drag direction slightly. The half-resolution
  Fadul photos (primer 435 px) agree less with their 3D scans than the full-resolution
  Lightstone photos (880 px): drag direction 14 deg vs 2-8 deg; the photo and the 3D scan
  agree on the aperture shear (present or not) in 2 of 6 vs 19 of 20 cases.
- **AFTE photos are the hardest.** They are reference photographs on web pages: about a
  third of the resolution of the NIST photos, JPEG-compressed, enlarged by about 1.5 for
  processing, and lit differently on every card. Breech face and crater are still found
  well (breech face 0.92, crater median 0.84), but the faint striations of the aperture shear are rarely
  visible (IoU 0.12), and 13 of the 15 known issues are on AFTE photos.
- **Aperture shear (green) on photos is the weakest layer** on every photo type. Where a
  3D scan of the same case exists, the multi-scan fusion takes the green from the 3D scan.

## 3. By firearm and caliber

| Firearm type | Samples | Drag found | Aperture shear found | Known issues |
|---|---|---|---|---|
| Pistols with a round firing pin | 123 | 79 % | 52 % | 12 (10 %) |
| Glock-type pistols (rectangular firing pin and aperture: Glock, Polymer 80) | 8 | 100 % | 100 % | 3 (38 %) |
| Revolvers (S&W Model 10-10, Ruger Speed-Six, S&W 547) | 38 | 0 % (none by design) | 0 % (none by design) | 0 |

| Caliber | Samples | Known issues | Notes |
|---|---|---|---|
| 9mm Luger | 35 | 3 | development set; hand-labelled evaluation |
| .40 S&W | 63 | 6 | 10 Lightstone cases with three scans each (multi-scan fusion) |
| .45 ACP | 33 | 5 | large pistol primer; AFTE photos only |
| .380 ACP | 2 | 1 | bright nickel case (reflections) |
| .38 Special | 36 | 0 | revolvers: red and purple only, by rule |

- **Revolvers** have no firing-pin drag and no aperture shear (the cylinder does not move
  back under recoil). The program knows the revolver models in the data and draws only
  the breech face (red) and the firing-pin shear (purple). No issues were found.
- **Glock-type firing pins** leave a rectangular impression and the aperture is a
  rectangle with a notch. The method models round firing pins and round apertures, so
  the green is drawn as an arc and one end of the rectangle can be missed (3 of 8).
- **Calibers** need no special handling beyond the caliber registry (primer and case
  size); the issues follow the image source and the firearm type, not the caliber.

## 4. Known issues and their likely causes

"No." is the number on the review sheets (9mm set or other-caliber set). The likely
causes are inferred from the image measurements in `docs/image_quality.csv`, compared
with the median of the same scan type; they are not proven. "Flagged" says whether the
program itself marked the sample `needs_review`.

| No. | Firearm (caliber), scan | What is wrong | Likely cause | Evidence | Flagged |
|---|---|---|---|---|---|
| 9mm 7 | Polymer 80 PF940C (9mm), AFTE photo | drag arrow reversed (165 deg off) | **special firearm** (Glock-type rectangle, one end missed) and **unclear image** | blurriest AFTE photo (sharpness 1st percentile); primer 217 px enlarged x1.84; strong JPEG compression (0.83 bit/px) | yes |
| 9mm 12 | H&K P95 (9mm), AFTE photo | crater outline wrong (crater IoU 0.30) | **lighting / special case**: concentric, evenly lit crater without a dark rim | rim contrast 0.05; image quality normal | yes |
| 9mm 18 | FN Browning (9mm), AFTE photo | small drag cavity beside the crater missed | **special case**: drag mark smaller than the outline threshold | image quality normal | no |
| 4, 7 | Glock 22, Glock 27 (.40), AFTE photos | green drawn as an arc instead of the rectangular aperture end with a notch | **special firearm** (rectangular aperture; the method assumes a round one); #4 also **unclear image** | #4: lowest-resolution AFTE photo (2nd percentile, primer 201 px, enlarged x2.0, 0.85 bit/px) | yes |
| 13 | SIG Sauer SP2340 (.40), AFTE photo | crater one ring too small; the dark area on the right should be light blue | **lighting / reflections**: several concentric rings around the crater | reflections 1.3 % of the primer (3x the AFTE median); resolution 17th percentile | yes |
| 17, 48 | Star Firestar (.40), SIG P250 (.45), AFTE photos | green drawn where the reviewer sees none | **method limit**: striation evidence on photos overlaps between cases with and without aperture shear; #48 also **blur and reflections** | #48: sharpness 11th percentile, reflections 2.2 % | #48 |
| 26, 30 | Thompson Auto, Colt 1991A1 (.45), AFTE photos | no light blue (no drag direction) | **lighting**: the dark band around the crater is equally dark on every side, so there is no cue for the direction | image quality high (resolution 95th percentile) | #26 |
| 27 | Bersa TPR45C (.45), AFTE photo | purple crater shifted up | **unclear crater rim** and reflections | rim contrast 0.06; reflections 1.3 %; sharpness 20th percentile | yes |
| 31 | Colt M1991A1 Commander (.45), AFTE photo | arrow at 330 deg instead of to the right; crater not enlarged | **unclear image**: small source photo (1024 px wide) | primer 214 px, 9th percentile, enlarged x1.87; rim contrast 0.08 | yes |
| 59 | Bersa Thunder 380 Combat (.380), AFTE photo | weak false drag; only purple expected | **reflections** on a bright nickel case | reflections 2.0 % (5x the AFTE median) | yes |
| 84 | Lightstone SW 1-1 (.40), NIST ring-light photo | aperture shear (green) missed | **method limit**: ring light shows the striations weakly | image quality high; the 3D scan of the same case has the green, and the multi-scan fusion adds it | no |
| 104 | CTS Ruger P94DC (.40), 3D scan | shallow drag not detected | **special case**: shallow drag; the scan measured 45 % of the primer (median 51 %) | flagged for another reason (weak striations) | yes |

**How useful is the program's own flag?** It marked 11 of the 15 known-issue samples,
and 70 of the other 154 (45 %). It is a conservative triage signal: a flagged result
should be checked; an unflagged result is right in most cases (4 of 88 had an issue).

## 5. What affects the results

| Factor | Effect | Recommendation for new images |
|---|---|---|
| Resolution | below about 250 px primer radius the crater rim and striations blur after enlargement | primer radius of at least 400 px in the original (NIST full resolution: 880 px) |
| Compression | JPEG below about 1 bit/pixel smears the fine striations | lossless PNG or TIFF |
| Lighting | concentric, evenly lit craters hide the drag direction; one-sided light shifts it slightly | ring light for crater and drag, side light for striations; or a 3D scan |
| Reflections | bright nickel primers and cases create false dark/bright cues | diffuse or polarised light; flag nickel cases for review |
| Firearm type | rectangular (Glock-type) firing pins and apertures are not modelled | review these results; a rectangular aperture model is future work |
| 3D field of view | NIST scans cover about half of the primer disc | scan the whole primer, or combine with a photo (multi-scan fusion) |
