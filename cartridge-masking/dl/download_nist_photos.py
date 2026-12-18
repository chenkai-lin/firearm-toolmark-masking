"""Download the NIST photos listed in dl-data/external/dundee/nist_links.csv (dl/dundee_nist_links.py).

The photos come straight from the public NIST Ballistics Toolmark Research Database (no login).
Only the Python standard library is used. Run it again to resume: finished files are skipped.

Usage (from cartridge-masking):
    python dl/download_nist_photos.py --dry-run          # list what would be downloaded, and the size
    python dl/download_nist_photos.py                    # the Dundee test photos (297, about 0.9 GB)
    python dl/download_nist_photos.py --split all        # all 1,491 photos (about 4.4 GB)
    python dl/download_nist_photos.py --studies hamby,popstat-glock

Files: ../dl-data/external/dundee/nist_photos/<study>/<NIST file name>, plus download_log.csv there.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_paths import DUNDEE as ROOT  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"
AGENT = "Mozilla/5.0 (research download for a cartridge-case segmentation study)"


def is_png(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(8) == PNG
    except OSError:
        return False


def fetch(url: str, dest: Path, tries: int = 3) -> int:
    """Download ``url`` to ``dest`` through a .part file; return the bytes written."""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if not is_png(part):
                raise ValueError("not a PNG file (the server may have sent an error page)")
            part.replace(dest)
            return dest.stat().st_size
        except Exception as e:                                       # retry, then give up on this file
            part.unlink(missing_ok=True)
            if attempt == tries - 1:
                raise RuntimeError(str(e)) from e
            time.sleep(5 * (attempt + 1))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", type=Path, default=ROOT / "nist_links.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "nist_photos")
    ap.add_argument("--split", default="Test", help="Dundee split: Test (default), Validate, Train or all")
    ap.add_argument("--studies", default="", help="comma-separated study keys (default: all in the table)")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between downloads (be polite to NIST)")
    ap.add_argument("--dry-run", action="store_true", help="only list the files and the estimated size")
    args = ap.parse_args()
    if not args.links.is_file():
        raise SystemExit(f"{args.links} not found: run dl/dundee_nist_links.py first")
    rows = list(csv.DictReader(open(args.links, encoding="utf-8")))
    if args.split.lower() != "all":
        rows = [r for r in rows if r["dundee_split"].lower() == args.split.lower()]
    if args.studies:
        keep = {s.strip() for s in args.studies.split(",")}
        rows = [r for r in rows if r["study_key"] in keep]
    if not rows:
        raise SystemExit("nothing selected: check --split and --studies")

    todo = [r for r in rows if not is_png(args.out / r["study_key"] / r["file"])]
    per_study = {}
    for r in rows:
        per_study[r["study_key"]] = per_study.get(r["study_key"], 0) + 1
    print(f"{len(rows)} photos selected ({args.split}); {len(rows) - len(todo)} already here, {len(todo)} to download")
    print("  " + ", ".join(f"{k} {n}" for k, n in per_study.items()))
    print(f"  estimated size to download: about {len(todo) * 3.0 / 1024:.1f} GB (photos are 2.5-3.3 MB each)")
    if args.dry_run:
        return

    log_path = args.out / "download_log.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists()
    done = failed = 0
    total = 0
    t0 = time.time()
    with open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["time", "study_key", "file", "dundee_name", "dundee_split", "bytes", "status", "url"])
        for i, r in enumerate(todo, 1):
            dest = args.out / r["study_key"] / r["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                n = fetch(r["url"], dest)
                total += n
                done += 1
                status = "ok"
            except Exception as e:
                n, status = 0, f"failed: {e}"
                failed += 1
            log.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), r["study_key"], r["file"], r["dundee_name"],
                          r["dundee_split"], n, status, r["url"]])
            logf.flush()
            rate = total / 2**20 / max(time.time() - t0, 1e-6)
            print(f"[{i}/{len(todo)}] {r['study_key']}/{r['file']}  {status}  "
                  f"({total / 2**20:.0f} MB, {rate:.1f} MB/s)", flush=True)
            time.sleep(args.pause)
    print(f"done: {done} downloaded, {failed} failed, {len(rows) - len(todo)} were already here; "
          f"{total / 2**30:.2f} GB in {(time.time() - t0) / 60:.1f} min -> {args.out}")
    if failed:
        print("Run the same command again to retry the failed files.")
        sys.exit(1)


if __name__ == "__main__":
    main()
