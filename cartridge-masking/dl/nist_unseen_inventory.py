"""inventory.csv for the downloaded NIST photos of unseen firearms, in the schema of normalize_dataset.py.

The photos (dl/download_nist_photos.py) come with the Dundee link table, which has no calibre,
firearm model or lighting. This script reads the public NIST firearm page of every firearm
(brand, model, calibre, firing-pin class; cached in nist_firearms.csv) and takes the lighting
from the file name:
    "... BF R", "..._BFR", "...-BF-R"  -> 2d-photo-BF-R (ring light)
    "CWRBF0005", "TWRBF01-01"          -> BF-R (Cary, Weller: R / S before "BF")
    "NBIDE R BF 045"                   -> BF-R (same pattern; checked by eye)
and the same with S for BF-S (side light). Photos whose lighting cannot be read are listed
and left out.

Usage (from cartridge-masking):
    python dl/nist_unseen_inventory.py           # -> ../dl-data/external/dundee/nist_photos/inventory.csv
    python ../cartridge-masking/scripts/normalize_dataset.py ...   (see dl/README.md)
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cartridge_mask.calibers import get_caliber  # noqa: E402
from dl_paths import DUNDEE  # noqa: E402

BASE = "https://tsapps.nist.gov/NRBTD/Studies/Firearm/Details/"
AGENT = "Mozilla/5.0 (research inventory for a cartridge-case segmentation study)"
STUDY_NAMES = {   # study key -> study name used for folders and sample names (first token = short name)
    "hamby": "Hamby_HiPoint_C9", "weller": "Weller_2012_P95", "cary": "Cary_Persistence",
    "dekinder": "DeKinder_Tulleners", "nbide": "NBIDE", "popstat-colt": "PopStat_Colt",
    "popstat-glock": "PopStat_Glock", "popstat-ruger": "PopStat_Ruger", "popstat-sw": "PopStat_SW",
    "popstat-sig": "PopStat_Sig",
}


def lighting(stem: str) -> str | None:
    """'BF-R' (ring light) or 'BF-S' (side light) from a NIST photo file name, or None."""
    s = stem.upper().strip()
    # "NBIDE R BF 045": R before BF as in Cary's CWR; checked by eye (even, bright breech face and
    # a bright ring around the crater, like the BF-R photos of Hamby and DeKinder).
    m = re.search(r"BF[ _-]?([RS])$", s) or re.match(r"^(?:CW|TW|NBIDE[ _-])([RS])[ _-]?BF", s)
    return f"BF-{m.group(1)}" if m else None


def specimen(stem: str) -> str:
    """The cartridge case without the lighting: 'HiPoint 1-2 BF R' -> 'HiPoint 1-2', 'CWRBF0005' -> 'CWBF0005'."""
    s = re.sub(r"[ _-]?BF[ _-]?[RS]$", "", stem.strip(), flags=re.I)
    s = re.sub(r"^(NBIDE[ _-])[RS][ _-]?BF", r"\1BF", s, flags=re.I)
    return re.sub(r"^(CW|TW)[RS]BF", r"\1BF", s, flags=re.I)


def firearm_page(fid: str, pause: float) -> dict:
    req = urllib.request.Request(BASE + fid, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = r.read().decode("utf-8", "replace")
    time.sleep(pause)
    fields = {}
    for dt, dd in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", page, re.S):
        key = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", dt))).strip()
        fields[key] = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", dd))).strip()
    return {"firearm_id": fid, "firearm_name": fields.get("Firearm Name", ""), "brand": fields.get("Brand", ""),
            "model": fields.get("Model", ""), "nist_caliber": fields.get("Caliber", ""),
            "firing_pin_class": fields.get("Firing Pin Class", ""),
            "breech_face_class": fields.get("Breech Face Class", ""), "page": BASE + fid}


# NIST groups some calibres. ".38/.357": .357 Magnum has the case head and the (magnum) small pistol
# primer of the .38 Special, so the primer looks the same in a photo; the registry's .38 Special fits.
NIST_CALIBER_GROUPS = {"38/357": "38special"}


def caliber_key(text: str) -> str:
    text = NIST_CALIBER_GROUPS.get(str(text).strip(), text)
    try:
        return get_caliber(text).key
    except KeyError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", type=Path, default=DUNDEE / "nist_links.csv")
    ap.add_argument("--photos", type=Path, default=DUNDEE / "nist_photos")
    ap.add_argument("--firearms", type=Path, default=DUNDEE / "nist_firearms.csv", help="cache of the firearm pages")
    ap.add_argument("--pause", type=float, default=0.3)
    args = ap.parse_args()
    links = pd.read_csv(args.links)
    links = links[[(args.photos / r.study_key / r.file).is_file() for r in links.itertuples()]].copy()
    if links.empty:
        raise SystemExit(f"no downloaded photos in {args.photos}: run dl/download_nist_photos.py first")

    cache = pd.read_csv(args.firearms) if args.firearms.is_file() else pd.DataFrame(columns=["firearm_id"])
    todo = sorted(set(links.firearm_id) - set(cache.firearm_id))
    if todo:
        print(f"reading {len(todo)} NIST firearm pages ...", flush=True)
        cache = pd.concat([cache, pd.DataFrame([firearm_page(f, args.pause) for f in todo])], ignore_index=True)
        cache.to_csv(args.firearms, index=False)
    fa = cache.set_index("firearm_id")

    rows, skipped = [], []
    for r in links.itertuples():
        stem = Path(r.file).stem
        light = lighting(stem)
        f = fa.loc[r.firearm_id]
        cal = caliber_key(f.nist_caliber)
        if light is None or not cal:
            skipped.append((r.study_key, r.file, "lighting not in the file name" if light is None
                            else f"calibre {f.nist_caliber!r} not in calibers.CALIBERS"))
            continue
        img = cv2.imread(str(args.photos / r.study_key / r.file), cv2.IMREAD_UNCHANGED)
        rows.append({"source": "nist_nrbtd", "study": STUDY_NAMES[r.study_key], "caliber": cal,
                     "firearm_model": f"{f.brand} {f.model}".strip(), "specimen": specimen(stem),
                     "photo_category": f"2d-photo-{light}", "filename": r.file, "path": f"{r.study_key}/{r.file}",
                     "source_url": r.url, "width": img.shape[1], "height": img.shape[0],
                     "size_kb": round((args.photos / r.study_key / r.file).stat().st_size / 1024),
                     "study_key": r.study_key, "dundee_name": r.dundee_name, "dundee_split": r.dundee_split,
                     "cartridge_id": r.cartridge_id, "firearm_id": r.firearm_id, "firearm_name": f.firearm_name,
                     "nist_caliber": f.nist_caliber, "firing_pin_class": f.firing_pin_class,
                     "breech_face_class": f.breech_face_class})
    inv = pd.DataFrame(rows)
    clash = inv.groupby(["study", "specimen"]).cartridge_id.nunique()
    if (clash > 1).any():
        raise SystemExit(f"specimen names shared by different cartridge cases: {list(clash[clash > 1].index)[:5]}")
    inv.to_csv(args.photos / "inventory.csv", index=False)
    print(f"{len(inv)} photos -> {args.photos / 'inventory.csv'}; {len(skipped)} left out")
    print(inv.groupby(["study_key", "caliber", "photo_category"]).size().to_string())
    for s in skipped:
        print("  left out:", *s)


if __name__ == "__main__":
    main()
