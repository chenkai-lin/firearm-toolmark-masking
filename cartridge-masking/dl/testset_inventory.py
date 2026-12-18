"""Inventories of the author's held-out test pack (AMCC/cartridge-test-set) for normalize_dataset.py.

The pack (built by the author on 2026-11-22; see its README.md and SOURCES.md) holds:
  - 123 AFTE photos: 9mm 54, .40 S&W 33, .45 ACP 36, firearm models not in the training packs;
  - 90 NIST cartridge cases from 9 studies, each with a BF-S photo, a BF-R photo and an x3p scan
    (Hamby also has NIST's 3DVM renderings, which are not measurements);
  - 3 Wikimedia photos.

This script writes two inventories next to the pack's own inventory.csv, in the schema of
normalize_dataset.py (paths relative to the pack):
  inventory_nist.csv   NIST photos and x3p scans;
  inventory_afte.csv   AFTE photos.
Left out: the Wikimedia photos (960 px thumbnails, several cases in one frame, two calibres not in
calibers.CALIBERS) and the 3DVM renderings.

NIST cases: the study and the firearm name follow dl/nist_unseen_inventory.py, so sample names
read like those of the unseen-firearm test. The case and firearm ids come from the cached
NIST measurement table of the 10 Dundee studies (nist_measurements.csv); brand, model and
firing-pin class come from the NIST firearm pages (cache nist_firearms.csv; missing pages are
read once).

Columns added for the analysis:
  study_key, cartridge_id, firearm_id, firing_pin_class, dundee_name and dundee_split (Dundee
  masks exist for that photo), in_unseen_test (the same file is one of the 297 photos of
  dl/compare_unseen.py), case_in_unseen_test (another photo of the case is), model_in_training
  (the firearm model appears in the training packs: physically different guns, same model).

Usage (from cartridge-masking):
    python dl/testset_inventory.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_paths import DUNDEE, REPO, TESTSET_PACK  # noqa: E402
from nist_unseen_inventory import STUDY_NAMES, firearm_page  # noqa: E402

STUDY_KEYS = {"Cary-Persistence": "cary", "DeKinder-Tulleners": "dekinder", "Hamby-Hi-Point-C9": "hamby",
              "NBIDE": "nbide", "PopStat-Glock": "popstat-glock", "PopStat-Ruger": "popstat-ruger",
              "PopStat-S&W": "popstat-sw", "PopStat-Sig-Sauer": "popstat-sig", "Weller-2012-P95": "weller"}
NIST_CATEGORIES = ("2d-photo-BF-S", "2d-photo-BF-R", "3d-topography-x3p")
TRAINING_PACKS = ("cartridge-9mm-baseline", "cartridge-images-v2-other")


BRAND_ALIASES = ((r"SMITH\s*&\s*WESSON|S\s*&\s*W", "SW"), (r"SIG\s*SAUER|SIG\s*ARMS", "SIG"),
                 (r"HECKLER\s*&\s*KOCH|H\s*&\s*K", "HK"))


def model_key(text) -> str:
    """'Ruger P95DC', 'RUGER_P95DC', 'Ruger P95 DC' -> 'RUGERP95DC'; 'Smith & Wesson 39-2', 'S&W 39-2' -> 'SW392'."""
    s = str(text).upper()
    for pattern, short in BRAND_ALIASES:
        s = re.sub(pattern, short, s)
    return re.sub(r"[^A-Z0-9]", "", s)


def training_models(repo: Path) -> set[str]:
    return {model_key(m) for p in TRAINING_PACKS for m in pd.read_csv(repo / p / "inventory.csv").firearm_model.dropna()}


def nist_inventory(pack: pd.DataFrame, measurements: pd.DataFrame, firearms: pd.DataFrame,
                   unseen: pd.DataFrame, links: pd.DataFrame, seen_models: set[str]) -> pd.DataFrame:
    n = pack[(pack.source == "nist_nrbtd") & pack.photo_category.isin(NIST_CATEGORIES)].copy()
    n["study_key"] = n.study.map(STUDY_KEYS)
    if n.study_key.isna().any():
        raise SystemExit(f"unknown NIST studies: {sorted(n[n.study_key.isna()].study.unique())}")
    ids = n.merge(measurements[["study_key", "file", "cartridge_id", "firearm_id"]],
                  left_on=["study_key", "filename"], right_on=["study_key", "file"], how="left")
    case = ids.dropna(subset=["cartridge_id"]).groupby(["study_key", "specimen"])[["cartridge_id", "firearm_id"]].first()
    if (ids.dropna(subset=["cartridge_id"]).groupby(["study_key", "specimen"]).cartridge_id.nunique() > 1).any():
        raise SystemExit("a specimen folder holds files of different NIST cartridge cases")
    n = n.join(case, on=["study_key", "specimen"])
    if n.cartridge_id.isna().any():
        raise SystemExit(f"cases without a NIST id: {sorted(n[n.cartridge_id.isna()].specimen.unique())}")
    fa = firearms.set_index("firearm_id")
    n["brand_model"] = n.firearm_id.map(lambda f: f"{fa.loc[f, 'brand']} {fa.loc[f, 'model']}".strip())
    n["firing_pin_class"] = n.firearm_id.map(fa.firing_pin_class)
    n["nist_caliber"] = n.firearm_id.map(fa.nist_caliber)
    n["firearm_folder"] = n.firearm_model                       # the pack's firearm folder, kept for reference
    n["firearm_model"] = n.brand_model
    n["study"] = n.study_key.map(STUDY_NAMES)
    dundee = {(r.study_key, r.file): (r.dundee_name, r.dundee_split) for r in links.itertuples()}
    key = list(zip(n.study_key, n.filename))
    n["dundee_name"] = [dundee.get(k, ("", ""))[0] for k in key]
    n["dundee_split"] = [dundee.get(k, ("", ""))[1] for k in key]
    unseen_paths = set(unseen.path)
    n["in_unseen_test"] = [f"{s}/{f}" in unseen_paths for s, f in key]
    n["case_in_unseen_test"] = n.cartridge_id.isin(set(unseen.cartridge_id))
    n["model_in_training"] = n.brand_model.map(model_key).isin(seen_models)
    return n.drop(columns=["brand_model"])


def afte_inventory(pack: pd.DataFrame, seen_models: set[str]) -> pd.DataFrame:
    a = pack[pack.source == "afte"].copy()
    a["model_in_training"] = a.firearm_model.map(model_key).isin(seen_models)
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, default=TESTSET_PACK)
    ap.add_argument("--firearms", type=Path, default=DUNDEE / "nist_firearms.csv", help="cache of the firearm pages")
    ap.add_argument("--pause", type=float, default=0.3)
    args = ap.parse_args()
    pack = pd.read_csv(args.pack / "inventory.csv")
    measurements = pd.read_csv(DUNDEE / "nist_measurements.csv")
    links = pd.read_csv(DUNDEE / "nist_links.csv")
    unseen = pd.read_csv(DUNDEE / "nist_photos" / "inventory.csv")
    seen_models = training_models(REPO)

    cache = pd.read_csv(args.firearms) if args.firearms.is_file() else pd.DataFrame(columns=["firearm_id"])
    keys = pack[pack.source == "nist_nrbtd"].assign(study_key=lambda d: d.study.map(STUDY_KEYS))
    needed = set(keys.merge(measurements, left_on=["study_key", "filename"], right_on=["study_key", "file"]).firearm_id)
    todo = sorted(needed - set(cache.firearm_id))
    if todo:
        print(f"reading {len(todo)} NIST firearm pages ...", flush=True)
        cache = pd.concat([cache, pd.DataFrame([firearm_page(f, args.pause) for f in todo])], ignore_index=True)
        cache.to_csv(args.firearms, index=False)

    nist = nist_inventory(pack, measurements, cache, unseen, links, seen_models)
    nist.to_csv(args.pack / "inventory_nist.csv", index=False)
    afte = afte_inventory(pack, seen_models)
    afte.to_csv(args.pack / "inventory_afte.csv", index=False)
    left = pack[~pack.path.isin(set(nist.path) | set(afte.path))]

    cases = nist.drop_duplicates("cartridge_id")
    print(f"inventory_nist.csv: {len(nist)} files, {len(cases)} cases "
          f"({nist.photo_category.value_counts().to_dict()})")
    print(f"  photos with a Dundee mask: {(nist.dundee_name != '').sum()}; the same file in the unseen test: "
          f"{int(nist.in_unseen_test.sum())}; cases in the unseen test: {int(cases.case_in_unseen_test.sum())}; "
          f"cases of a model seen in training: {int(cases.model_in_training.sum())}")
    print(cases.groupby(["study_key", "firearm_model"]).size().to_string())
    print(f"inventory_afte.csv: {len(afte)} photos {afte.caliber.value_counts().to_dict()}; "
          f"model seen in training: {int(afte.model_in_training.sum())}")
    print(f"left out: {len(left)} ({left.groupby(['source', 'photo_category']).size().to_dict()})")


if __name__ == "__main__":
    main()
