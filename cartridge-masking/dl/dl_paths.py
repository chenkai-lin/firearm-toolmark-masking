"""Where the deep-learning route keeps its data: AMCC/dl-data/, outside git (see AMCC/FOLDERS.md).

The code of the route is in this folder (cartridge-masking/dl/); the classical program is in
cartridge-masking/src and cartridge-masking/scripts. Every deep-learning script takes its default
paths from here, so a move of the data folder needs a change in this file only.
"""

from pathlib import Path

CODE = Path(__file__).resolve().parents[1]           # cartridge-masking
REPO = CODE.parent                                   # AMCC
SCRIPTS = CODE / "scripts"                           # classical program (annotate.py, run_multiscan.py, ...)

DL_DATA = REPO / "dl-data"
LABELS_REVIEWED = DL_DATA / "labels-reviewed"        # reviewed labels = training labels; review and check sheets
DATASET = DL_DATA / "dataset"                        # training set, as uploaded to Kaggle
DATASET_ZIP = DL_DATA / "cartridge-dl-dataset.zip"
RESULTS = DL_DATA / "kaggle-results"                 # unpacked results.zip of the Kaggle run (models, out-of-fold)
COLOUR = DL_DATA / "colour"                          # run_dl.py colourings and dl_sheet.py sheets
COMPARE = DL_DATA / "compare"                        # compare_dl.py report
CACHE = DL_DATA / "cache"                            # downloaded ImageNet weights
DUNDEE = DL_DATA / "external" / "dundee"             # Dundee masks, NIST link table, NIST photos
UNSEEN = DL_DATA / "unseen"                          # test on NIST photos of unseen firearms (compare_unseen.py)
TESTSET_PACK = REPO / "cartridge-test-set"           # the author's held-out test pack (source files, not tracked)
TESTSET = DL_DATA / "testset"                        # its normalisation, colourings and comparison
