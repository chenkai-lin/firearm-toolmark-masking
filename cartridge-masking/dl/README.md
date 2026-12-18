# Deep-learning route: a U-Net that colours the primer

A segmentation model trained on the reviewed labels, as a comparison with the classical
pipeline. It takes the normalised image (canonical frame: 1280 x 1280 px, primer centred,
primer radius 400 px) and predicts one class per pixel: 0 background, 1 breech-face
impression, 2 aperture shear, 3 firing-pin shear (round crater), 4 firing-pin impression
(dragged part). The drag arrow is drawn from the crater (3) through the dragged part (4), as
in the classical pipeline.

**Code only.** The training labels, the training set, the downloaded test photos and the
trained weights are not in this repository: most training images are AFTE photos, which are
not redistributed. The results quoted below are from the author's runs.

## Steps

| Step | Command or place | Output |
|---|---|---|
| 1 Review the program's results | numbered sheets in `../dl-data/labels-reviewed/review_sheets/` | decisions in `review_index.csv` |
| 2 Correct the wrong ones | `python scripts/annotate.py --review --set <9mm/other> --samples <numbers>` | `../dl-data/labels-reviewed/labels/` |
| 3 Build the training set | `python dl/build_dl_dataset.py` | `../dl-data/cartridge-dl-dataset.zip` |
| 4 Train on Kaggle (free GPU) | notebook `dl/kaggle_train_unet.ipynb`, see below | `results.zip` |
| 5 Colour images locally | `python dl/run_dl.py --model ../dl-data/kaggle-results/final ...` | same outputs as `run_m2` / `run_m3` |
| 6 Compare with the classical program | `python dl/compare_dl.py` | `../dl-data/compare/summary.md`, `per_sample.csv`, `photo_vs_3d.csv`, `examples.png` |

## Model and training (`dl/train_unet.py`)

- **Architecture:** U-Net decoder on torchvision's ResNet-34 encoder with ImageNet weights
  (PyTorch, official). Four input channels: the grey image three times (ImageNet
  normalisation) and a radius channel (distance from the centre / primer radius). The radius
  channel tells the network where the primer edge is in the canonical frame.
- **Training:**
  - 768 px input, 80 epochs, AdamW with cosine schedule, mixed precision on the GPU.
  - Loss: cross-entropy plus soft Dice, so the small layers (green, light blue) count.
  - Augmentation: any rotation about the centre (cartridge orientation is arbitrary), ±5 %
    scale, flips, brightness / contrast / gamma, blur, JPEG compression (like the AFTE web
    photos), noise.
- **Validation:** 5 folds grouped by cartridge case, so the photos and the 3D scan of one
  case are always in the same fold. Every sample is predicted by a model that did not see it
  (out-of-fold); the summary is per scan type.
- **Final model:** trained on all samples and exported to ONNX (`final/model.onnx`, checked
  equal to PyTorch to 1e-7). `run_dl.py` runs it on the CPU with onnxruntime
  (`requirements-dl.txt`).

## Training data: how the samples differ, and the limits this sets

The author raised these questions during the review (2026-11-22). The samples differ in
firearm, calibre, clarity, file format and lighting; some are 3D height maps, others colour
photos. Is a training set this small and this mixed enough, and is the model told about these
differences? This section records the answer, so that every result is reported with these limits.

### What the model sees

- **Images:** the normalised images, not the originals. All share one canonical frame:
  1280 x 1280 px, primer centred, primer radius 400 px, 8-bit grey PNG.
  - **Photos:** grey, with uneven lighting flattened (flat field) and contrast set by CLAHE and
    a fixed mean and spread. Colour is dropped.
  - **3D scans (x3p):** the height map is levelled and drawn as a hillshade with one fixed light
    direction. The model sees the hillshade, not the heights.
- **Labels:** one class per pixel, 0-4. They look black in an image viewer because the values
  are small.
- **Network input:** the grey image (three times, for the ImageNet encoder) and the radius
  channel. Scan type, source, calibre and firearm are **not** inputs.

### How the samples differ, and what handles each difference

| Difference | Handled by | What remains |
|---|---|---|
| Calibre (primer size), position in the image | normalisation: primer centred, radius 400 px | nothing |
| File format (JPEG, PNG, TIFF, x3p) | normalisation: one 8-bit grey PNG | traces such as JPEG blocks and low resolution |
| Overall brightness, contrast, uneven lighting | normalisation (flat field, CLAHE, fixed mean and spread); augmentation: brightness, contrast, gamma | local reflections, saturated highlights |
| Orientation and light direction | augmentation: rotation by any angle about the centre, flips | nothing |
| Clarity, compression, noise | augmentation: blur, JPEG quality 30-90, noise | detail missing from a blurred photo cannot be recovered |
| Photo versus 3D hillshade | not removed: both kinds are in the training set | the model must learn both appearances |
| Firing-pin shape of each firearm (for example the rectangular Glock pin) | not removed: examples only | firearm types the model has not seen |

### Composition of the training set

Figures from `dl-data/dataset/meta.csv`, built 2026-11-22.

- **169 samples from 119 cartridge cases.** 28 cases have more than one scan (up to three:
  photos and a 3D scan).
- **By scan type:** 82 AFTE photos, 50 NIST photos (22 BF-R, 28 BF-S), 37 NIST 3D scans.
- **By calibre and scan type:**

| Calibre | 3D x3p | AFTE photo | NIST BF-R | NIST BF-S | All |
|---|---|---|---|---|---|
| .380 ACP | 0 | 2 | 0 | 0 | 2 |
| .38 Special | 12 | 0 | 12 | 12 | 36 |
| .40 S&W | 19 | 24 | 10 | 10 | 63 |
| .45 ACP | 0 | 33 | 0 | 0 | 33 |
| 9 mm | 6 | 23 | 0 | 6 | 35 |
| All | 37 | 82 | 22 | 28 | 169 |

- **By firearm:** 86 firearm models.
  - 79 have a single sample.
  - Only three have five or more: Smith & Wesson 10-10 (36), Smith & Wesson 40VE Sigma (30)
    and Ruger P95 (12). Most NIST samples come from these three.
- **By class:** share of the primer disc over all samples.

| Class | Share | Present in |
|---|---|---|
| breech face | 54.0 % | all 169 samples |
| firing-pin crater | 15.6 % | all 169 samples |
| background | 26.3 % | all 169 samples |
| aperture shear | 2.7 % | 76 samples |
| dragged part | 1.4 % | 107 samples |

  The Dice loss gives the two small classes more weight.

### Why scan type, calibre and firearm are not inputs

- The network can tell a hillshade from a photo by itself, because the textures are very
  different.
- With 169 samples, extra inputs invite shortcuts. For example, the network could remember
  the answer for one firearm instead of learning to read the surface.
- The model can then colour an image of unknown origin.

The information is used in two other places:

- **Folds:** all scans of one cartridge case are in the same fold, and each fold has a similar
  mix of scan types. A model is never tested on a case it has seen.
- **Evaluation:** the out-of-fold results are summarised per scan type (`cv_summary.csv`), so
  a weak type shows up.

### Limits to state with the results

1. **Small training set:**
   - 169 samples from 119 cases; each cross-validation model trains on about 135.
   - The per-type figures rest on 22 to 82 samples.
   - Report the spread across folds or a confidence interval, not one number.
2. **Mixed sources:** AFTE web photos, NIST lab photos and NIST 3D hillshades. A new
   microscope, lab or lighting set-up may lower the accuracy (domain shift).
3. **Uneven coverage:**
   - .380 ACP has 2 samples; .45 ACP has no 3D scans.
   - 79 of the 86 firearm models appear once.
   - Results for rare calibres and unseen firing-pin shapes are uncertain.
4. **Folds group cartridge cases, not firearms.** For the three NIST firearms, the test cases
   come from a firearm the model has seen in training, so their scores are optimistic for a
   new firearm. Most AFTE firearms appear once and are unseen. The evaluation therefore splits
   the results into seen and unseen firearms.
5. **Small classes:** aperture shear (2.7 %) and the dragged part (1.4 %) are small and missing
   in many samples, so their scores vary more than those of the large classes.
6. **Information left out:** photo colour is dropped; the 3D heights are reduced to one
   hillshade.
7. **Labels:** one reviewer, who started from the classical program's output (see Evaluation).
   There is no second reviewer, so the agreement between people is not measured.

### What to change if the per-type results show a gap

Decided on 2026-11-22: train one model as described above, then decide from the per-type
out-of-fold results. The options are:

- add a scan-type input channel (photo or 3D) if one type is clearly worse;
- show the rare types more often during training (oversampling);
- for 3D scans, give the network the levelled height, or hillshades lit from several
  directions, instead of one hillshade;
- add training data (the NIST database holds more scans of these and other firearms);
- compare with nnU-Net (planned).

### The limits in one paragraph

> The training set is small (169 samples from 119 cartridge cases) and mixed: AFTE web photos,
> NIST lab photos and NIST 3D scans, five calibres, and 86 firearm models, 79 of them with a
> single sample. Normalisation removes differences in size, position, file format and overall
> lighting; augmentation covers orientation, light direction, blur, compression and noise. One
> model is trained on all scan types without metadata inputs, and the results are reported per
> scan type, per calibre and for seen versus unseen firearms, with the spread across folds.
> Rare calibres and unseen firing-pin shapes remain the main uncertainty.

## Training on Kaggle

1. Verify the phone number once (Settings > Phone verification); GPU use needs it.
2. *Datasets* > *+ New Dataset*: upload `AMCC/dl-data/cartridge-dl-dataset.zip`, keep it **Private**.
3. *Code* > *+ New Notebook* > *File* > *Import Notebook*: `dl/kaggle_train_unet.ipynb`.
4. Right panel: *Input* > *+ Add Input* > the dataset; *Session options* > *Accelerator* >
   *GPU T4 x2* (or *P100*).
5. Quick check: `QUICK = True`, *Run All*, about 5 minutes, ends with `QUICK RUN OK`.
6. Full run: `QUICK = False`, *Save Version* > *Save & Run All (Commit)*, about 1 hour in the
   background.
7. Download *Output* > `results.zip` and unpack it to `../dl-data/kaggle-results/`.

The free GPU quota is about 30 hours per week; a full run uses about 1 hour.

## Evaluation

The labels start from the classical program's output, so agreement with them favours the
classical program. Two comparisons are reported:

`dl/compare_dl.py` scores both methods the same way:
- inside the primer, with every label map clipped to the primer as in `run_dl.py`;
- headline measures: the mean IoU over the four colours, and pixel accuracy (the share of
  primer pixels with the right colour);
- "any colour versus none" is not a headline measure, because it does not see a wrong colour.

1. **Out-of-fold vs the reviewed labels:** per layer, scan type, calibre, and seen versus
   unseen firearm model (see "Limits to state with the results"), with a 95 % interval
   (bootstrap over cartridge cases) and the spread across folds.
   - The classical program is scored on the 66 corrected samples only. The label of an
     accepted sample is the program's own output, so it would score 1 there by construction.
   - On the corrected samples the two methods are compared sample by sample.
   - On the accepted samples the U-Net is scored for agreement with the accepted output.
2. **NIST photos vs the 3D scan of the same case:** the reviewed 3D label is mapped into the
   photo with the multi-scan registration, rebuilt from `multiscan_registration.csv` (untrusted
   registrations are left out).
   - It is compared where both scans decide the labels, as in the multi-scan fusion
     (`run_multiscan.scan_coverage`).
   - The U-Net, the program and the reviewed photo labels are scored against this reference,
     which does not come from the photo.
   - This is the fairer test for photos, where the two methods differ most.
3. **NIST photos vs the Dundee masks:** manual masks from another team (Mookiah et al. 2025,
   CC BY 4.0; `dl/dundee.py`), independent of our program and our review.
   - Their firing-pin circle is scored against our round crater (class 3).
   - Their breech-face ring follows another convention (out to about 0.86 of the primer
     radius, including the aperture shear and the dragged part), so it is not scored.
   - The same masks exist for about 1,490 NIST photos of firearms outside our data.
     `dl/dundee_nist_links.py` lists their NIST download links, for a test on unseen
     firearms.

## Test on unseen firearms (NIST photos with Dundee masks)

Purpose: in our own data every unseen firearm is an AFTE photo, so firearm and photo source
cannot be separated (table 5c of `compare_dl.py`). This test uses 297 NIST photos from 10
studies that neither method saw. Their reference is the Dundee firing-pin circles; the
published UNet, Dense UNet and DeepLabv3+ predictions are scored on the same photos.

```
python dl/download_nist_photos.py          # 297 Dundee test photos, 0.9 GB (once)
python dl/nist_unseen_inventory.py         # inventory.csv: calibre and model from NIST, lighting from the name
python dl/normalize_parallel.py --input ../dl-data/external/dundee/nist_photos --out ../dl-data/external/dundee/nist_normalized --parts 4
#   (normalize_dataset.py in 4 processes, split by study so BF-S / BF-R pairs stay together;
#    close-ups centred on the concentric pocket band, --closeup-centre band, DEVLOG #67)
python scripts/normalization_sheet.py --normalized ../dl-data/external/dundee/nist_normalized --out ../dl-data/external/dundee/nist_normalized/review_sheets
#   -> checkpoint: the author checks the normalisation before any masking
python dl/normalization_change_sheet.py --old <earlier run> --new ../dl-data/external/dundee/nist_normalized --photos ../dl-data/external/dundee/nist_photos
#   (after a re-run: only the photos whose circle moved, old circle red, new green)
python scripts/run_m3.py --normalized ../dl-data/external/dundee/nist_normalized --dataset ../dl-data/external/dundee/nist_photos --m2 ../dl-data/unseen/no_3d --out ../dl-data/unseen/classical
python dl/run_dl.py --model ../dl-data/kaggle-results/final --normalized ../dl-data/external/dundee/nist_normalized --dataset ../dl-data/external/dundee/nist_photos --out ../dl-data/unseen/unet
python dl/compare_unseen.py                # -> ../dl-data/unseen/compare/summary.md, per_photo.csv,
#   examples.png and sheets/ (every photo, numbered as in the review sheets: photo | classical |
#   U-Net | published DeepLabv3+; white outline = Dundee circle; captions = crater IoU)
```

- Calibres come from the NIST firearm pages: 270 photos are 9mm; 27 Colt revolvers are NIST
  ".38/.357", scored as .38 Special (same case head and primer size).
- Lighting is read from the file names. For the two NBIDE photos ("NBIDE R BF") it was checked by eye.
- Normalisation: the first run centred 24 photos wrongly (on an off-centre firing pin, or pulled
  by a pocket band cut off at the top and bottom of the photo). Centring on the concentric pocket
  band fixed them (DEVLOG #67); the first run is kept in `nist_normalized_v1_face/`.
- Caveat: Dundee split per image, so the published models saw other photos of the same studies
  and firearms. Our methods saw none, so the comparison favours the published models.
- Our methods follow our convention (class 3 = round crater), not Dundee's circle. Their
  reference level is the agreement of our reviewed labels with the Dundee circles on our own
  NIST photos (0.865).

## Test on the held-out pack (`cartridge-test-set`, every colour)

Purpose: the Dundee circles score the crater only. The author's held-out pack (2026-11-22) gives
each of 90 NIST cases of 9 studies both photos and an x3p scan, so the photos can be scored in
every colour against the 3D scan of the same case. It also holds 123 AFTE photos of firearm
models outside the training packs.

```
python dl/testset_inventory.py         # inventory_nist.csv and inventory_afte.csv in ../cartridge-test-set
python scripts/normalize_dataset.py --input ../cartridge-test-set --inventory inventory_nist.csv --out ../dl-data/testset/nist_normalized --closeup-centre band
python scripts/normalization_sheet.py --normalized ../dl-data/testset/nist_normalized --out ../dl-data/testset/nist_normalized/review_sheets
python scripts/normalize_dataset.py --input ../cartridge-test-set --inventory inventory_afte.csv --out ../dl-data/testset/afte_normalized --corrections ../dl-data/testset/normalization_corrections.csv
python scripts/normalization_sheet.py --normalized ../dl-data/testset/afte_normalized --out ../dl-data/testset/afte_normalized/review_sheets
#   -> checkpoint: the author checks the normalisation (normalization_corrections.csv: one AFTE circle
#      set on the author's review, DEVLOG #70)
python scripts/run_m2.py --normalized ../dl-data/testset/nist_normalized --dataset ../cartridge-test-set --out ../dl-data/testset/classical/m2
python scripts/run_m3.py --normalized ../dl-data/testset/nist_normalized --dataset ../cartridge-test-set --m2 ../dl-data/testset/classical/m2 --out ../dl-data/testset/classical/m3
python scripts/run_multiscan.py --normalized ../dl-data/testset/nist_normalized --m2 ../dl-data/testset/classical/m2 --m3 ../dl-data/testset/classical/m3 --out ../dl-data/testset/multiscan
python dl/run_dl.py --model ../dl-data/kaggle-results/final --normalized ../dl-data/testset/nist_normalized --dataset ../cartridge-test-set --out ../dl-data/testset/unet
python dl/compare_testset.py           # -> ../dl-data/testset/compare: summary.md, per_photo.csv, sheets/, sheets_3d/
#   -> the author checks the 3D results (the reference, sheets_3d/); rejected ones: --exclude <numbers>
python scripts/run_m3.py --normalized ../dl-data/testset/afte_normalized --dataset ../cartridge-test-set --m2 ../dl-data/testset/no_3d --out ../dl-data/testset/afte_classical
python dl/run_dl.py --model ../dl-data/kaggle-results/final --normalized ../dl-data/testset/afte_normalized --dataset ../cartridge-test-set --out ../dl-data/testset/afte_unet
python dl/compare_testset.py --afte    # numbered sheets of the AFTE photos (no reference)
```

- **Overlap, checked file by file:**
  - None with the training packs, by bytes, image similarity, AFTE numbers or links.
  - 33 NIST photos are the same files as photos of the unseen-firearm test, and 29 of the 90 cases
    are in it. Results are given with and without those cases.
  - 25 cases are of firearm models seen in training (other guns of the same model): Cary's
    Ruger P89, Weller's Ruger P95DC, and a few PopStat Ruger and S&W.
- **Reference:**
  - It is the classical program's 3D result, mapped into the photo with the multi-scan
    registration (only trusted registrations are used).
  - It follows the classical conventions, so it favours the classical photo result, and its
    aperture shear is the weakest 3D layer.
  - The author checks it on the 3D sheets before the scores are final.
- **Left out:** the 3 Wikimedia photos (960 px thumbnails with several cases in one frame; .32 S&W
  and .223 Rem are not in the calibre registry) and NIST's 3DVM renderings.
- **Results (2026-11-23, DEVLOG #71-#72):** the author rejected 27 of the 90 classical 3D results.
  On the other 59 cases (118 photos), the U-Net agrees better with the 3D result on every colour
  (U-Net minus classical, 95 % CI):
  - red: +0.035 (+0.018 to +0.050)
  - purple: +0.048 (+0.026 to +0.074)
  - light blue: +0.081 (+0.017 to +0.141)
  - green: +0.143 (+0.050 to +0.233), but both stay below 0.2
  - The drag arrow agrees more often: within 15 deg 86 % vs 78 %.
  - Crater against the Dundee circles (151 photos): U-Net 0.900, classical 0.870.

## Colouring images with the model

The final model (`../dl-data/kaggle-results/final/model.onnx` and `config.json`) colours a **normalised**
image on the CPU in about 1.4 s. It needs only `onnxruntime` (`requirements-dl.txt`); PyTorch
and a GPU are not needed. The outputs per sample are the same as those of the classical
program: `label.png`, `overlay.png`, `side_by_side.png` and `result.json`.

```
# images the model has not seen: normalise first (normalize_dataset.py), then
python dl/run_dl.py --model ../dl-data/kaggle-results/final --normalized <normalised folder> --dataset <original folder> --out <out>
# the 169 training images, judged fairly: cross-validation colouring (each image by a model
# that never saw its cartridge case)
python dl/run_dl.py --oof ../dl-data/kaggle-results/oof --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline --out ../dl-data/colour/oof/9mm
python dl/run_dl.py --oof ../dl-data/kaggle-results/oof --normalized ../cartridge-other-normalized --dataset ../cartridge-images-v2-other --out ../dl-data/colour/oof/other
# numbered sheets with the review numbers: original | classical | U-Net
python dl/dl_sheet.py
```

On the 169 training images the final model has seen the answers, so its colouring looks better
than it would on new images. Judge the quality with the cross-validation colouring.

## Results of the first run (2026-11-22)

Kaggle, Tesla T4, 89 min. Full tables: `../dl-data/compare/summary.md` (`dl/compare_dl.py`);
details and reasoning: DEVLOG #62. Mean IoU over the four colours; 95 % intervals from a
bootstrap over cartridge cases.

| Comparison | U-Net | Classical | Reviewed labels | Difference U-Net minus classical (95 % CI) |
|---|---|---|---|---|
| Out-of-fold vs reviewed labels, all 169 | 0.758 | (scores 1 on the 103 accepted samples by construction) | reference | not comparable |
| Corrected samples only (66) | 0.704 | 0.678 | reference | +0.026 (-0.011 to +0.066) |
| NIST photos vs 3D scan of the same case (49) | **0.781** | 0.739 | 0.759 | **+0.042 (+0.017 to +0.068)** |
| NIST photos vs Dundee firing-pin circles, crater IoU (49) | 0.870 | 0.860 | 0.865 | +0.009 (-0.006 to +0.027) |
| Drag arrow more than 15° off, corrected samples | 2 of 50 | 12 of 50 | reference | |

- **Strong:**
  - The crater and the dragged part.
  - The drag direction.
  - Against the 3D scan, the U-Net beats both the program and the single reviewed photo labels.
- **Weak:** aperture shear on AFTE photos (IoU 0.21). Overall, AFTE photos score 0.677 against
  0.83 to 0.86 for the NIST photos and 3D scans.
- **Unseen firearms:** in our own data every unseen firearm is an AFTE photo, so firearm and
  photo source cannot be separated (table 5c). The NIST test below answers this.

## Results on unseen firearms (2026-11-23)

297 NIST photos (278 cartridge cases) from 10 studies that neither method saw. Crater IoU
against the Dundee firing-pin circles, in our canonical frame. Full tables:
`../dl-data/unseen/compare/summary.md`; numbered sheets: `../dl-data/unseen/compare/sheets/`;
details: DEVLOG #68.

| Method | Mean (95 % CI) | IoU >= 0.8 | IoU < 0.5 |
|---|---|---|---|
| U-Net (ours) | **0.894** (0.887-0.902) | 90 % | 0 |
| Classical program | 0.862 (0.845-0.878) | 83 % | 11 |
| DeepLabv3+ (published; trained on photos of these firearms) | 0.940 (0.936-0.944) | 99.7 % | 0 |

- **U-Net minus classical:** +0.032 (+0.017 to +0.047).
  - Ring light: -0.004 (-0.013 to +0.004), equal.
  - Side light: +0.073 (+0.046 to +0.102).
- **No drop on unseen firearms:** on our own NIST photos (seen firearms) the U-Net scored 0.870
  and our reviewed labels 0.865 against Dundee circles.
- **Classical failures:** 11 photos, 10 under side light.
  - The crater is too large on Ruger and Weller P95 photos.
  - It is too small on Colt revolver photos.
  - On one Glock photo it is in the wrong place.
  - The program flagged 9 of the 11 itself.
- **U-Net:** no miss; its lowest photo scores 0.63. Its errors are outline errors, mainly on the
  S&W and Glock photos with a rectangular flattened area.
- **Published models:** they lead by 0.046, but they were trained on other photos of the same
  firearms and in Dundee's convention, so their score is an upper reference.

## Files

| File | Purpose |
|---|---|
| `dl/train_unet.py` | training, cross-validation, ONNX export (runs on Kaggle or locally with `--quick`) |
| `dl/make_kaggle_notebook.py` → `dl/kaggle_train_unet.ipynb` | the Kaggle notebook (a thin wrapper) |
| `dl/build_dl_dataset.py` | training set from the reviewed labels, folds, weights, README |
| `scripts/annotate.py --review` | review corrections in napari |
| `dl/run_dl.py` | local inference and figures |
| `dl/compare_dl.py` | U-Net vs classical program: out-of-fold scores, NIST photos vs 3D, examples |
| `dl/dl_sheet.py` | numbered sheets: original, classical, U-Net (review numbering) |
| `dl/reviewed_sheet.py` | check sheets of the reviewed labels: original, program, reviewed, changed pixels |
| `dl/dundee.py`, `dl/dundee_nist_links.py`, `dl/download_nist_photos.py` | Dundee masks (independent reference), NIST link table, photo download |
| `dl/nist_unseen_inventory.py`, `dl/normalize_parallel.py` | inventory of the unseen-firearm photos; normalisation in parallel parts (band centring, DEVLOG #67) |
| `dl/normalization_change_sheet.py` | after a re-run: numbered sheets of the photos whose circle moved (old red, new green) |
| `dl/compare_unseen.py` | test on unseen firearms: our two methods and the published models against the Dundee circles; numbered result sheets |
| `dl/testset_inventory.py`, `dl/compare_testset.py` | held-out pack: inventories for the normalisation; every colour against the 3D scan of the same case, Dundee crater, numbered sheets |
| `dl/dl_paths.py` | every data path of the route (`AMCC/dl-data/`); a move of the data needs a change here only |

All code of the route is in `cartridge-masking/dl/`; its data lived in a `dl-data/` folder next
to the repository, which is not published. The classical program is in `cartridge-masking/src`
and `scripts/`.
