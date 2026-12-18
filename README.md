# Firearm toolmark masking

Automatic masking of firearm toolmarks on the primer of fired cartridge cases, from 2D
photographs and 3D topography scans. The program finds the primer and colours five regions,
in a fixed order:

| Layer | Colour |
|---|---|
| 1 Breech-face impression | red |
| 2 Aperture shear | green |
| 3 Firing-pin shear (the round firing-pin crater) | purple |
| 4 Firing-pin impression (the part of the crater the firing pin dragged) | light blue |
| 5 Firing-pin drag direction | blue arrow |

![What the five layers are, on a NIST 3D scan of a fired .40 S&W primer](docs/figures/layer_guide.png)

The crater (3, purple) is where the firing pin struck. When the action unlocks, the case and the
pin move against each other: the pin drags out of the crater (4, light blue, in the direction of
the arrow 5), and the edge of the firing-pin hole scrapes striations on the opposite side
(2, green). The rest of the primer carries the breech-face impression (1, red).

- **Inputs:** 3D topography scans (`.x3p`, ISO 5436-2) and photos (side light, ring light,
  web photos).
- **Classical computer vision only.** There is no trained model: about 2 s per sample on a
  laptop, and every step can be inspected. A U-Net trained for comparison is
  [described below](#deep-learning-comparison).
- **Calibers:** developed on 9mm Luger, then tested on .40 S&W, .45 ACP, .380 ACP and
  .38 Special (including a revolver). Every threshold is a fraction of the primer radius, and
  caliber dimensions live in one registry.
- **Several scans of one case** (3D scan, side-light photo, ring-light photo) are registered
  and fused into one consistent set of masks.

## Quick start

Install Python 3.13 (3.11 or newer works), then in this folder run:

```bash
python start_here.py          # Windows: py start_here.py
```

`start_here.py` needs only Python itself:

1. It creates a private environment in `.venv` and installs the pinned libraries from
   `cartridge-masking/requirements.txt`.
2. It colours the five NIST sample files in this repository:
   - Fadul 4-2 (9mm): 3D scan and side-light photo;
   - Lightstone SW 4-1 (.40 S&W): 3D scan, side-light and ring-light photo.
3. It compares every result with the author's results, pixel by pixel, and prints
   IDENTICAL / PASS / DIFFERENT.

The results are written to `my_results/<pack>/m2` (3D) and `m3` (photos). Options:

| Option | Effect |
|---|---|
| `--tests` | also run the automated tests |
| `--no-open` | do not open the results folder at the end |
| `--no-pause` | do not wait for Enter at the end |
| `--only 9mm` / `--only other` | process only one data pack |
| `--full` | process all 169 samples; needs the full data set (see [Data](#data-and-licences)) |

To run each step by hand, see [`cartridge-masking/README.md`](cartridge-masking/README.md#quick-start).

**If something goes wrong**
- Installing the libraries fails: use Python 3.13, delete `.venv` and run again.
- Windows reports a path problem: move the folder to a short path such as `C:\work`.
- The full output of every run is in `my_results/run_log.txt`.

## How it works

1. **Normalise.** Find the primer with a radial-symmetry search and a RANSAC circle fit.
   Then move every sample into one canonical frame: primer centred, radius 400 px. Photos get
   flat-field and CLAHE correction; 3D scans get RANSAC plane levelling and a hillshade.
2. **3D scans.** The firing-pin crater is the region the microscope could not measure (steep
   walls), grown into the measured steep pixels. Its largest inscribed circle is the round
   crater, and any outline beyond that circle is the drag. Aperture shear comes from
   Hessian line evidence opposite the drag.
3. **Photos.**
   - The impression is the dark basin with the strongest rim, found over a threshold sweep.
   - The aperture ring is traced by a closed-path dynamic program.
   - The drag comes from the outline, a black notch or a dark tail, with an orientation prior.
4. **Compose.** Layers are written into one label map in order and tinted in HSV, so the
   surface texture stays visible.
5. **Several scans of one case.** Photo-to-3D registration renders the 3D surface under the
   photo's lighting and uses FFT cross-correlation. The side-light and ring-light photos are
   related by an exact transform. Each layer is then taken from the most reliable scan.

![One case, three scans: each scan's own masks (top) and the fused masks (bottom)](docs/figures/multiscan_lightstone-sw-1-1_case.png)

The full method, assumptions and edge cases are in
[`cartridge-masking/README.md`](cartridge-masking/README.md). Every correction made during
development (problem, cause, fix, result) is in
[`cartridge-masking/docs/DEVLOG.md`](cartridge-masking/docs/DEVLOG.md).

## Results

The full data set has 169 samples: 82 AFTE photos, 28 NIST side-light photos, 22 NIST
ring-light photos and 37 NIST 3D scans. Details are in
[`cartridge-masking/docs/RESULTS.md`](cartridge-masking/docs/RESULTS.md).

| | 3D scans | NIST photos | AFTE photos |
|---|---|---|---|
| Accuracy vs hand labels (9mm, IoU) | breech face 0.998, crater 1.000, aperture shear 0.86 | - | breech face 0.92, crater 0.84 (median), aperture shear 0.12 |
| Drag direction error vs hand labels (median) | 3.4 deg | - | 3.7 deg |
| Agreement with the 3D scan of the same case (crater IoU) | reference | 0.79-0.92 | - |
| Known issues (visual review) | 1 of 37 | 1 of 50 | 13 of 82 |

The hand labels were drawn by correcting the program's output, so the scores are biased
upwards; the 3D labels were accepted almost unchanged. The 6 labelled photos were chosen to
include known problems, which biases the photo scores downwards.

- **3D scans are the most reliable source.** AFTE web photos are the hardest: about a third
  of the resolution of the NIST photos, and JPEG-compressed.
- **Multi-scan fusion** takes each layer from the most reliable scan. The fused masks cover
  92-94 % of the primer, against 61-81 % for the 3D scan alone, and every scan of a case shows
  the same masks.
- **Reproducible.** Running `start_here.py --full` on the full data set in a fresh environment
  regenerated all 169 label maps identically.
- **Tests:** 51 unit and regression tests. With only the sample files, the tests that need
  other samples are skipped.

| Fadul 4-2, 3D scan | Fadul 4-2, side-light photo |
|---|---|
| ![](docs/figures/nist-fadul_ruger-p95_fadul-4-2_x3p_side_by_side.png) | ![](docs/figures/nist-fadul_ruger-p95_fadul-4-2_photo_side_by_side.png) |
| **Lightstone SW 4-1, side-light photo** | **Lightstone SW 4-1, ring-light photo** |
| ![](docs/figures/nist-lightstone_smith-wesson-40ve-sigma_lightstone-sw-4-1_photo_side_by_side.png) | ![](docs/figures/nist-lightstone_smith-wesson-40ve-sigma_lightstone-sw-4-1_photo-bfr_side_by_side.png) |

## Deep-learning comparison

For comparison, a U-Net was also trained: a torchvision ResNet-34 encoder, cross-entropy plus
Dice loss, trained on a Kaggle GPU. Its training labels were the 169 results above, reviewed by
hand and corrected where wrong (66 corrected, 103 accepted). It predicts the same four layers
plus the drag arrow. It was then tested on data it had never seen:

| Test | U-Net | Classical | Note |
|---|---|---|---|
| **Unseen firearms:** 297 NIST photos from 10 other studies, crater IoU against independent hand masks (Dundee, CC BY 4.0) | **0.894** | 0.862 | difference +0.032 (95 % CI +0.017 to +0.047) |
| same, side-light photos only (140) | **0.875** | 0.803 | the classical method is most affected by oblique light |
| same, ring-light photos only (157) | 0.912 | 0.916 | no difference |
| same, photos with crater IoU below 0.5 | **0** | 11 | U-Net minimum 0.63 |
| **Held-out NIST cases:** 118 photos, every layer against the 3D scan of the same case (mean IoU) | 0.628 | 0.619 | not significant; U-Net better on crater (+0.048) and breech face (+0.035) |
| same, drag arrow within 15° of the 3D scan's arrow | **86 %** | 78 % | |

The published DeepLabv3+ of the Dundee study scores 0.940 on the same 297 photos. It was trained
on other photos of the same firearms, so that comparison favours it. The training set is small and
mixed (5 calibres, 86 firearm models, 79 of them with one sample), so the U-Net results carry
the limits listed in [`cartridge-masking/dl/README.md`](cartridge-masking/dl/README.md).

![Unseen NIST photos: photo | classical | U-Net | published DeepLabv3+; white circle = Dundee hand mask; number = crater IoU](docs/figures/dl_comparison_unseen.png)

*Rows 1-3: the U-Net copes where the classical method fails: concentric rings, and a second
dent. Row 4: the U-Net draws the crater too small. Dundee masks and DeepLabv3+ predictions:
Mookiah et al. (2025), Forensic Science International 375, 112554; data DOI 10.15132/10000262
(CC BY 4.0).*

The code is in [`cartridge-masking/dl/`](cartridge-masking/dl/README.md). The trained weights,
training set and labels are not included: most training images are AFTE photos, which are
not redistributed.

## Repository layout

| Path | Content |
|---|---|
| `start_here.py` | one-command setup, run and check |
| `cartridge-masking/src/cartridge_mask/` | the Python package (primer detection, 3D and photo segmentation, aperture shear, composition, multi-scan fusion) |
| `cartridge-masking/scripts/` | command-line steps: normalise, colour 3D scans (`run_m2.py`) and photos (`run_m3.py`), multi-scan fusion, review sheets, evaluation, annotation tool |
| `cartridge-masking/tests/` | unit tests on synthetic data and regression tests on approved results |
| `cartridge-masking/dl/` | U-Net comparison (code only) |
| `cartridge-masking/docs/` | results, data sources with SHA-256, development log |
| `cartridge-masking/annotations/` | hand labels of the 6 NIST 3D scans |
| `cartridge-9mm-baseline/`, `cartridge-images-v2-other/` | the NIST sample files, with `inventory.csv` |
| `expected_results/` | the author's label maps for the sample files, used by `start_here.py` |
| `docs/figures/` | figures in this README; `make_layer_guide.py` draws the layer guide from a run of `start_here.py` |

## Data and licences

- **Code:** MIT licence (`LICENSE`). The licence covers the code and documentation, not the
  data files.
- **NIST Ballistics Toolmark Research Database** (NRBTD, https://tsapps.nist.gov/NRBTD/,
  DOI 10.18434/M32021). This is open-access US government data. Studies used: Fadul et al.
  (2011), Lightstone (2010), Kong ATF-SF Model 10-10 and CTS 15-526. Five sample files are
  included here.
- **AFTE Class Characteristic file** (https://afte.org/class-characteristic/). The photos
  are AFTE's content. They were used for private study and are **not** included in this
  repository; nor are the hand labels drawn on them.
- [`cartridge-masking/docs/DATA_SOURCES.md`](cartridge-masking/docs/DATA_SOURCES.md) lists the
  official download link and the SHA-256 of every file of the full data set. To run `--full`,
  download the files into the paths listed there.

## Development approach

This project was developed with the help of an AI coding assistant (Claude Code), which
wrote the code under my direction. The direction and the decisions were mine: I set the
requirements and milestones, chose the approach at each checkpoint, researched and
selected the tools (official, organisation-maintained tools only), and searched for and
collected all the images and 3D scans. I reviewed every stage visually before moving on,
and all results were checked with automated tests and a hand-labelled evaluation.

## References

- Loy & Zelinsky (2003). *Fast radial symmetry for detecting points of interest.* IEEE TPAMI.
- Zemmels, Hofmann, VanderPlas (2023). *A Study in Reproducibility: The Congruent Matching
  Cells Algorithm and cmcR Package.* The R Journal (RANSAC levelling, re-implemented).
- SAAMI Z299.3 (2015), Primers and Primer Pockets; SAAMI pistol cartridge drawings.
- NIST Ballistics Toolmark Research Database, https://doi.org/10.18434/M32021.

Author: Chenkai Lin. Licence: MIT.
