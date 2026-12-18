"""Link table for the NIST photos behind the Dundee masks, for the studies we never trained on.

Walks the public NIST Ballistics Toolmark Research Database (NRBTD, no login needed): study page
-> firearms -> cartridge cases -> measurement files. It keeps the 2D photos that have a Dundee
mask, with their direct download link. The 10 studies are the NIST photo studies in the Dundee
set that are not in our training data (Fadul, Kong and Lightstone are).

The script downloads web pages and reads the headers of a few files for their size. It does not
download any image.

Usage (from cartridge-masking):
    python dl/dundee_nist_links.py                       # -> ../dl-data/external/dundee/nist_links.csv
    python dl/dundee_nist_links.py --studies hamby,weller

Outputs (in --out):
    nist_measurements.csv  every measurement file of the walked studies
    nist_links.csv         the photos with a Dundee mask: study, file, Dundee name and split, link
    nist_links_summary.csv per study: photos, Dundee test photos, estimated size
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dundee import ROOT, mask_index, name_key  # noqa: E402

BASE = "https://tsapps.nist.gov"
STUDIES = {   # NRBTD study id (from the NRBTD "Search & Download" results for photo images, 2026-11-22)
    "hamby": ("Hamby Hi-Point C9 Slides", "4908a64a-702c-4203-a945-6279df3acf3f"),
    "weller": ("Weller (2012) P95", "f52f4ab2-43f4-4ad2-8ea1-d42a8d1d80aa"),
    "cary": ("Cary Persistence", "abffbbda-497e-45d2-9b61-f82140ec620a"),
    "dekinder": ("DeKinder/Tulleners", "88b25e85-7b5c-4f2b-921c-05bf47b4b5f9"),
    "nbide": ("NBIDE", "f978e3ab-09bd-439d-82c0-ad72c6593d1d"),
    "popstat-colt": ("PopStat Colt", "d3434466-d7e9-4140-81ef-48162d94d2c6"),
    "popstat-glock": ("PopStat Glock", "8757505a-9075-4e6b-9a9f-acddf6cec951"),
    "popstat-ruger": ("PopStat Ruger", "3778c0e7-4fd3-40d0-8e15-bc85aed07237"),
    "popstat-sw": ("PopStat S&W", "46169efb-47f8-46b9-82ec-8d2551ba9863"),
    "popstat-sig": ("PopStat Sig Sauer", "ae1f263b-8df8-4808-95dc-6459d3616ccc"),
}
UUID = r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
AGENT = "Mozilla/5.0 (research link list for a cartridge-case segmentation study)"


def get(url: str, pause: float, head: bool = False, tries: int = 3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT}, method="HEAD" if head else "GET")
            with urllib.request.urlopen(req, timeout=60) as r:
                out = dict(r.headers) if head else r.read().decode("utf-8", "replace")
            time.sleep(pause)
            return out
        except Exception as e:                                    # network hiccup: wait and retry
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))


def ids(page: str, kind: str) -> list[str]:
    return list(dict.fromkeys(re.findall(rf"/NRBTD/Studies/{kind}/Details/{UUID}", page)))


def measurements(page: str) -> list[dict]:
    """Rows of the 'Cartridge Case Measurements' table: id, file name, type, measurand."""
    table = page[page.find("Uploaded file name") - 2000:] if "Uploaded file name" in page else page
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
        found = re.findall(rf"CartridgeMeasurement/Details/{UUID}", tr)
        cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        name = next((c for c in cells if re.search(r"\.(png|tif|tiff|jpg|jpeg|bmp|x3p|csv|txt)$", c, re.I)), "")
        if found and name:
            kinds = [c for c in cells if c in ("Reflectance Microscopy", "3D Rendering", "Disc Scanning Confocal",
                                               "Focus Variation", "Photometric Stereo", "Laser Scanning Confocal",
                                               "Interferometry", "Other")]
            measurand = next((c for c in cells if c in ("Photo Image", "3D Topography", "2D Profile")), "")
            rows.append({"measurement_id": found[0], "file": name, "meas_type": kinds[0] if kinds else "",
                         "measurand": measurand})
    return rows


def dedupe(links: list[dict]) -> list[dict]:
    """One row per Dundee image: NIST files the 16 NBIDE photos under NBIDE and PopStat Ruger too."""
    seen, out = set(), []
    for r in links:                                    # STUDIES order: NBIDE comes before PopStat Ruger
        if r["dundee_name"] not in seen:
            seen.add(r["dundee_name"])
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--studies", default=",".join(STUDIES), help="comma-separated keys: " + ", ".join(STUDIES))
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--pause", type=float, default=0.3, help="seconds between requests (be polite to NIST)")
    args = ap.parse_args()
    dundee = {}
    for (name, kind), (_, split) in mask_index().items():
        if kind == "BreechFace":
            dundee[name_key(name)] = (name, split)
    if not dundee:
        raise SystemExit(f"no Dundee masks found: unpack 10.15132_10000262.zip into {ROOT} first")

    all_rows, links = [], []
    for key in [k.strip() for k in args.studies.split(",") if k.strip()]:
        title, sid = STUDIES[key]
        study_url = f"{BASE}/NRBTD/Studies/Studies/Details/{sid}"
        firearms = ids(get(study_url, args.pause), "Firearm")
        n_cases = 0
        for fid in firearms:
            for cid in ids(get(f"{BASE}/NRBTD/Studies/Firearm/Details/{fid}", args.pause), "Cartridge"):
                n_cases += 1
                for m in measurements(get(f"{BASE}/NRBTD/Studies/Cartridge/Details/{cid}", args.pause)):
                    url = f"{BASE}/NRBTD/Studies/CartridgeMeasurement/DownloadMeasurement/{m['measurement_id']}"
                    row = {"study_key": key, "study": title, "study_url": study_url, "firearm_id": fid,
                           "cartridge_id": cid, **m, "url": url}
                    all_rows.append(row)
                    hit = dundee.get(name_key(m["file"]))
                    if hit and m["measurand"] == "Photo Image" and m["meas_type"] == "Reflectance Microscopy":
                        links.append({**row, "dundee_name": hit[0], "dundee_split": hit[1]})
        print(f"{title:28s} firearms {len(firearms):3d}  cartridge cases {n_cases:4d}  "
              f"photos with a Dundee mask {sum(1 for r in links if r['study_key'] == key):4d}", flush=True)

    links = dedupe(links)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("nist_measurements.csv", all_rows), ("nist_links.csv", links)):
        with open(args.out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
            w.writeheader()
            w.writerows(rows)

    summary = []
    for key in dict.fromkeys(r["study_key"] for r in links):
        rows = [r for r in links if r["study_key"] == key]
        sizes = []
        for r in rows[:4]:                                         # sizes from the headers of a few files
            headers = get(r["url"], args.pause, head=True)
            length = next((v for k, v in headers.items() if k.lower() == "content-length"), None)
            if length:
                sizes.append(int(length))
        mean = sum(sizes) / len(sizes) if sizes else float("nan")
        test = [r for r in rows if r["dundee_split"] == "Test"]
        summary.append({"study_key": key, "study": rows[0]["study"], "study_url": rows[0]["study_url"],
                        "photos_with_mask": len(rows), "test_photos": len(test),
                        "mean_photo_mb": round(mean / 2**20, 2),
                        "all_photos_mb": round(len(rows) * mean / 2**20),
                        "test_photos_mb": round(len(test) * mean / 2**20)})
    with open(args.out / "nist_links_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else ["empty"])
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['study']:28s} {s['photos_with_mask']:4d} photos ({s['all_photos_mb']} MB), "
              f"{s['test_photos']:3d} in the Dundee test set ({s['test_photos_mb']} MB)")
    print(f"-> {args.out / 'nist_links.csv'}")


if __name__ == "__main__":
    main()
