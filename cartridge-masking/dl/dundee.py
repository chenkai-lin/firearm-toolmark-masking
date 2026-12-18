"""University of Dundee masks for NIST cartridge-case photos: an independent, manual reference.

Mookiah, Puch-Solis, Santo, Ajala, Nic Daeid (2025). Automated segmentation of the breech and
firing pin faces of fired cartridge case images. Forensic Science International 375, 112554.
Masks: DOI 10.15132/10000262; predicted masks of UNet / Dense UNet / DeepLabv3+: DOI
10.15132/10000268. Licence CC BY 4.0.

1,703 NIST photos (BF-R and BF-S lighting) from 12 NIST studies. Each has a breech-face and a
firing-pin mask, 512 x 512 px for the whole photo, drawn by hand as circles: a firing-pin
circle around the round crater (our class 3; the dragged part is outside it) and a breech-face
ring out to about 0.86 of the primer radius. Split 72 / 8 / 20 % into train / validate / test.
The download is kept outside git in ``AMCC/dl-data/external/dundee/`` (as unpacked from the two
zips), with the NIST link table and photos of dundee_nist_links.py and download_nist_photos.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_paths import DUNDEE as ROOT  # noqa: E402
MASKS = ROOT / "10.15132_10000262" / "10.15132_10000262"
PREDICTIONS = ROOT / "10.15132_10000268" / "10.15132_10000268" / "Segmentation-Output"
CITATION = ("Mookiah et al. (2025), Forensic Science International 375, 112554; masks DOI 10.15132/10000262 "
            "(University of Dundee), CC BY 4.0")


def name_key(name: str) -> str:
    """Key to match NIST and Dundee image names: 'HiPoint 1-2 BF R.png' and 'HiPoint-1-2-BF-R' agree."""
    stem = re.sub(r"\.(png|tif|tiff|jpg|jpeg|bmp)$", "", name.strip(), flags=re.I)
    stem = re.sub(r"^nist_fadul_", "", stem, flags=re.I)          # our 9mm copies of Fadul photos
    return re.sub(r"[^a-z0-9]", "", stem.lower())


def mask_index(root: Path = MASKS) -> dict[tuple[str, str], tuple[Path, str]]:
    """(Dundee image name, 'BreechFace' or 'FiringPin') -> (mask file, split)."""
    out = {}
    for split in ("Train", "Validate", "Test"):
        for kind in ("BreechFace", "FiringPin"):
            for f in (root / split / f"{split}_Mask_Face-{kind}").glob("*.png"):
                out[(f.name.split("_ImageName-", 1)[1][:-4], kind)] = (f, split)
    return out
