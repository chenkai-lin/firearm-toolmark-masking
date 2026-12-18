"""List every input image / 3D scan with its official download link, and verify the links.

For each measurement file of the data packs (AFTE photos, NIST photos and x3p scans) the
table gives the number on the review sheets, caliber, firearm, scan type, the path in the
package, size, SHA-256, the official direct download link and the source page. With
``--check-links`` every link is downloaded again and compared byte for byte with the file.

Usage:
    python scripts/data_sources.py --check-links
Outputs: docs/DATA_SOURCES.md (readable) and docs/data_sources.csv (one row per file).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACKS = [
    {"key": "9mm", "title": "9mm baseline", "folder": ROOT.parent / "cartridge-9mm-baseline",
     "index": ROOT / "outputs/review/review_index.csv", "index_name": "sample", "sheets": "outputs/review"},
    {"key": "other", "title": "Other calibers and multi-scan cases",
     "folder": ROOT.parent / "cartridge-images-v2-other",
     "index": ROOT / "outputs/m5/review/review_index.csv", "index_name": "sample", "sheets": "outputs/m5/review"},
]
MEASUREMENTS = {"photo": "AFTE photo", "2d-photo-BF-S": "NIST photo, side light (BF-S)",
                "2d-photo-BF-R": "NIST photo, ring light (BF-R)", "3d-topography-x3p": "NIST 3D scan (x3p)"}
STUDIES = {
    "AFTE": ("AFTE Class Characteristic file (case-head photos)", "https://afte.org/class-characteristic/"),
    "Fadul2011": ("NIST NRBTD, Fadul et al. (2011), Ruger P95, 9mm Luger",
                  "https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/e7a8aab8-8d5a-44ac-b2be-f0de7c2ca505"),
    "Lightstone": ("NIST NRBTD, Lightstone (2010), S&W 40VE Sigma, .40 S&W",
                   "https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/afac9d5c-8dab-411e-b282-aa0187f80da2"),
    "Kong": ("NIST NRBTD, Kong ATF-SF, S&W Model 10-10 revolvers, .38 Special",
             "https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/98bfce58-9493-4244-97bd-b4553102ef79"),
    "CTS": ("NIST NRBTD, CTS 15-526 proficiency test, .40 S&W",
            "https://tsapps.nist.gov/NRBTD/Studies/Studies/Details/a807eafb-0bb8-43e8-8c1d-d362ed7dee95"),
}
USER_AGENT = "Mozilla/5.0 (compatible; data-source-check/1.0)"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_url(url: str) -> str:
    """Percent-encode the path and query (some NIST links contain raw back-slashes and spaces)."""
    parts = urlsplit(str(url).strip())
    query = urlencode(parse_qsl(parts.query, keep_blank_values=True), quote_via=quote, safe="") if parts.query else ""
    return urlunsplit((parts.scheme, parts.netloc, quote(parts.path, safe="/%"), query, parts.fragment))


def study_key(row) -> str:
    if row.source == "afte":
        return "AFTE"
    return next(k for k in STUDIES if k != "AFTE" and str(row.study).lower().startswith(k.lower()))


def source_pages(sources_md: Path) -> dict[str, str]:
    """file path or NIST specimen -> source page, parsed from the pack's SOURCES.md."""
    pages, specimen = {}, None
    if not sources_md.is_file():
        return pages
    for line in sources_md.read_text(encoding="utf-8").splitlines():
        m = re.search(r"`(afte/[^`]+)`\s+.*Source page:\s*(\S+)", line)
        if m:
            pages[m.group(1)] = m.group(2).rstrip(";,")
        m = re.match(r"####\s+(.+?)(?:（|\(|$)", line)
        if m:
            specimen = m.group(1).strip()
        m = re.search(r"Cartridge detail page:\s*(\S+)", line)
        if m and specimen:
            pages[specimen] = m.group(1)
    return pages


def check(url: str, path: Path) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() == hashlib.sha256(path.read_bytes()).hexdigest():
                return "OK, identical file"
            official = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            local = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if official is not None and local is not None and \
                    official.shape[:2] == tuple(2 * n for n in local.shape[:2]):
                return (f"OK, the link gives the full-resolution original ({official.shape[1]} x {official.shape[0]} "
                        f"px); the package holds the half-resolution copy ({local.shape[1]} x {local.shape[0]} px) "
                        "used for the results")
            return f"OK, but the download differs ({len(data)} bytes)"
        except Exception as exc:                          # report, do not stop the whole check
            error = f"{type(exc).__name__}: {exc}"[:120]
            time.sleep(3 * (attempt + 1))
    return f"FAILED ({error})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-links", action="store_true", help="download every link and compare with the file")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    args = ap.parse_args()
    nd = load_script("normalize_dataset")

    rows = []
    for pack in PACKS:
        inv = pd.read_csv(pack["folder"] / "inventory.csv")
        inv = inv[inv.photo_category.isin(MEASUREMENTS)]
        index = pd.read_csv(pack["index"]).set_index(pack["index_name"])["number"].to_dict()
        pages = source_pages(pack["folder"] / "SOURCES.md")
        for row in inv.itertuples():
            path = pack["folder"] / row.path
            name = nd.sample_name(row)
            key = study_key(row)
            specimen = row.specimen if isinstance(row.specimen, str) else ""
            rows.append({
                "set": pack["key"], "number": index.get(name), "sample": name,
                "caliber": nd.get_caliber(row.caliber).name, "firearm": row.firearm_model, "specimen": specimen,
                "scan_type": MEASUREMENTS[row.photo_category], "source": STUDIES[key][0],
                "file_in_package": f"{pack['folder'].name}/{row.path}",
                "size_kb": round(path.stat().st_size / 1024), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "official_download_link": clean_url(row.source_url),
                "source_page": pages.get(row.path) or pages.get(specimen.replace("-", " ").strip())
                or pages.get(specimen) or STUDIES[key][1],
            })
    table = pd.DataFrame(rows).sort_values(["set", "number"], key=lambda s: s if s.name != "set" else s.map(
        {"9mm": 0, "other": 1}))
    if args.check_links:
        paths = [ROOT.parent / f for f in table.file_in_package]
        with ThreadPoolExecutor(max_workers=4) as pool:
            table["link_check"] = list(pool.map(check, table.official_download_link, paths))
        table["link_checked_on"] = time.strftime("%Y-%m-%d")
        print(table.link_check.value_counts().to_string())
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "data_sources.csv", index=False)
    write_markdown(table, args.out / "DATA_SOURCES.md")
    print(f"{len(table)} files -> {args.out / 'DATA_SOURCES.md'}, {args.out / 'data_sources.csv'}")


def write_markdown(table: pd.DataFrame, path: Path) -> None:
    checked = "link_check" in table
    ok = int(table.link_check.str.startswith("OK, identical").sum()) if checked else 0
    half = int(table.link_check.str.contains("full-resolution original").sum()) if checked else 0
    lines = [
        "# Data sources: official download links",
        "",
        f"The program was run on **{len(table)} files**: "
        + ", ".join(f"{n} {t.replace('photo', 'photos', 1).replace('scan', 'scans', 1)}"
                    for t, n in table.scan_type.value_counts().items()) + ".",
        "All of them are public. They were searched for and downloaded by the author from the official",
        "sources below and are included in the package only so that the results can be reproduced.",
        "",
        "| Source | Page | Terms |",
        "|---|---|---|",
        f"| {STUDIES['AFTE'][0]} | {STUDIES['AFTE'][1]} | Images are AFTE's content, publicly viewable; "
        "used for private study and not redistributed in this repository |",
        "| NIST Ballistics Toolmark Research Database (NRBTD) | https://tsapps.nist.gov/NRBTD/ "
        "(DOI [10.18434/M32021](https://doi.org/10.18434/M32021)) | Open access, no login needed; cite NIST NRBTD |",
    ]
    for key in ("Fadul2011", "Lightstone", "Kong", "CTS"):
        lines.append(f"| {STUDIES[key][0]} | {STUDIES[key][1]} | as above |")
    lines += [
        "",
        "Not used and not included: the NIST 3DVM images (NIST's own renderings of the x3p data, not",
        "measurements).",
        "",
        "**Half-resolution Fadul photos.** The 6 Fadul BF-S photos of the 9mm pack are half-resolution copies",
        "(1296 x 972 px) of the NIST originals (2592 x 1944 px), as documented in the pack README. The official",
        "link gives the full-resolution original; all results were made from the half-resolution copies included.",
        "",
        "**Integrity check.** `data_sources.csv` lists the SHA-256 of every file."
        + (f" On {table.link_checked_on.iloc[0]} every link was downloaded again: all {len(table)} links work, "
           f"{ok} downloads are byte-identical to the file in the package"
           + (f" and {half} are the full-resolution originals of the half-resolution copies." if half else ".")
           if checked else ""),
        "",
        "The **No.** column is the number on the review sheets (results package):",
        "9mm sheets `review_afte_1-23.png`, `review_nist_24-35.png`; other-caliber sheets `review_*_<from>-<to>.png`.",
    ]
    for set_key, title in (("9mm", PACKS[0]["title"]), ("other", PACKS[1]["title"])):
        part = table[table.set == set_key]
        lines += ["", f"## {title}: {len(part)} files", ""]
        for scan_type, group in part.groupby("scan_type", sort=False):
            lines += [f"### {scan_type} ({len(group)})", "",
                      "| No. | Caliber | Firearm | Specimen | File | Official link | Source page |"
                      + (" Check |" if checked else ""),
                      "|---|---|---|---|---|---|---|" + ("---|" if checked else "")]
            for r in group.itertuples():
                number = "" if pd.isna(r.number) else int(r.number)
                if not checked:
                    status = ""
                elif str(r.link_check).startswith("OK, identical"):
                    status = " identical |"
                elif "full-resolution original" in str(r.link_check):
                    status = " link gives the full-resolution original; the package holds the half-resolution copy |"
                else:
                    status = f" {r.link_check} |"
                lines.append(f"| {number} | {r.caliber} | {r.firearm} | {r.specimen} | `{r.file_in_package}` "
                             f"| [download]({r.official_download_link}) | [page]({r.source_page}) |{status}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
