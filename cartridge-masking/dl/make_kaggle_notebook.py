"""Write the Kaggle notebook (dl/kaggle_train_unet.ipynb): a thin wrapper around train_unet.py.

The training code travels inside the dataset (code/train_unet.py), so the notebook only finds the
dataset, checks the GPU, runs the script, shows the results and zips them for download.

Usage:
    python dl/make_kaggle_notebook.py
"""

import json
from pathlib import Path

INTRO = """# Cartridge-case primer masking: U-Net training (Kaggle)

This notebook trains the U-Net of `code/train_unet.py` (inside the dataset) on the reviewed labels,
with 5-fold cross-validation grouped by cartridge case, then trains a final model on all samples
and exports it to ONNX for local use.

**Before running**
1. Right panel, **Input**: *+ Add Input* > *Your Datasets* > the cartridge dataset.
2. Right panel, **Session options** > **Accelerator**: *GPU T4 x2* (or *GPU P100*). Internet is not needed.
3. Keep the notebook and the dataset **private** (the AFTE photos are for private study only).

**Running**
1. First a quick check: leave `QUICK = True` and click **Run All** (about 5 minutes).
   The last cell prints `QUICK RUN OK`.
2. Full training: set `QUICK = False`, then **Save Version** > **Save & Run All (Commit)**.
   It runs in the background (about 1 hour); the browser can be closed.
3. Open the finished version > **Output** > download **results.zip**.
"""

CELLS = [
    ("markdown", INTRO),
    ("code", """# Settings
QUICK = True      # True: 5-minute check. False: full training (5 folds + final model, about 1 hour).
EPOCHS = 80       # training epochs per model (full run)
SIZE = 768        # image size used for training (the canonical image is 1280 px)"""),
    ("code", """# Find the dataset and check the GPU
import glob
from pathlib import Path
import torch

hits = glob.glob('/kaggle/input/**/meta.csv', recursive=True)
if not hits:                                   # the upload was kept as a zip: unpack it once
    import zipfile
    for z in glob.glob('/kaggle/input/**/*.zip', recursive=True):
        zipfile.ZipFile(z).extractall('/kaggle/working/data')
    hits = glob.glob('/kaggle/working/data/**/meta.csv', recursive=True)
assert hits, 'Dataset not found: right panel > Input > + Add Input > Your Datasets > select the cartridge dataset.'
DATA = Path(hits[0]).parent
OUT = Path('/kaggle/working/results')
print('dataset :', DATA)
print('torch   :', torch.__version__)
if torch.cuda.is_available():
    print('GPU     :', torch.cuda.get_device_name(0))
else:
    print('GPU     : NONE - right panel > Session options > Accelerator > GPU T4 x2, then run again')"""),
    ("code", """# Train (the log shows every epoch)
args = f'--data {DATA} --out {OUT} --size {SIZE} --epochs {EPOCHS}' + (' --quick' if QUICK else '')
!python {DATA}/code/train_unet.py {args}"""),
    ("code", """# Results: out-of-fold IoU per layer (each sample predicted by a model that did not see it)
import json
import pandas as pd
from IPython.display import Image, display

print(pd.read_csv(OUT / 'cv_summary.csv').to_string(index=False))
if (OUT / 'examples.png').exists():
    display(Image(filename=str(OUT / 'examples.png')))   # image | label | prediction (hardest cases)
print(json.dumps(json.loads((OUT / 'run_info.json').read_text()), indent=1))"""),
    ("code", """# Pack everything into one file to download (Output > results.zip)
import shutil
shutil.make_archive('/kaggle/working/results', 'zip', OUT)
print('results.zip:', round(Path('/kaggle/working/results.zip').stat().st_size / 2**20, 1), 'MB')
print('QUICK RUN OK - now set QUICK = False and use Save Version > Save & Run All (Commit).' if QUICK
      else 'FULL RUN OK - download results.zip from the Output tab.')"""),
]


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = Path(__file__).with_name("kaggle_train_unet.ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
