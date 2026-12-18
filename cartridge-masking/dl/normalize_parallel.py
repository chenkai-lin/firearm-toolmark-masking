"""Run scripts/normalize_dataset.py on several CPU cores: one process per group of studies, then merge.

normalize_dataset.py works one sample at a time (about 10 s per full-size NIST photo). The BF-S
and BF-R photos of one cartridge case must be in the same run, because the run cross-checks
the two primer circles (DEVLOG #42). So the inventory is split by study into balanced parts.
Each part runs in its own process, and the parts are merged into one normalised folder:
- image folders are moved;
- normalization_log.csv, needs_review.csv and failures.csv are concatenated;
- each part keeps its contact sheet (contact_sheet_part<k>.png).

Usage (from cartridge-masking):
    python dl/normalize_parallel.py --input ../dl-data/external/dundee/nist_photos \\
        --out ../dl-data/external/dundee/nist_normalized --parts 4 --closeup-centre band
    python dl/normalize_parallel.py --input ... --out ... --merge-only    # merge finished parts
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LOGS = ("normalization_log.csv", "needs_review.csv", "failures.csv")


def split(inv: pd.DataFrame, parts: int) -> list[list[str]]:
    """Studies in ``parts`` groups of similar size (largest study first into the smallest group)."""
    groups: list[list[str]] = [[] for _ in range(parts)]
    sizes = [0] * parts
    for study, n in inv.groupby("study").size().sort_values(ascending=False).items():
        k = sizes.index(min(sizes))
        groups[k].append(study)
        sizes[k] += n
    return [g for g in groups if g]


def merge(parts_dir: Path, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    logs = {name: [] for name in LOGS}
    for part in sorted(p for p in parts_dir.iterdir() if p.is_dir()):
        if not (part / "normalization_log.csv").is_file():
            raise SystemExit(f"{part} is not finished (no normalization_log.csv)")
        for item in part.iterdir():
            if item.name in LOGS:
                if item.stat().st_size > 0:
                    logs[item.name].append(pd.read_csv(item))
            elif item.is_dir():
                for f in item.rglob("*"):
                    if f.is_file():
                        dest = out / f.relative_to(part)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(f), str(dest))
            elif item.suffix == ".png":
                shutil.move(str(item), str(out / f"{item.stem.replace('_original_vs_normalized', '')}_{part.name}.png"))
            elif item.name == "README.md":
                shutil.move(str(item), str(out / item.name))
    log = pd.concat(logs["normalization_log.csv"], ignore_index=True)
    if log.name.duplicated().any():
        raise SystemExit(f"sample names in more than one part: {log.name[log.name.duplicated()].tolist()[:5]}")
    for name, frames in logs.items():
        (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()).to_csv(out / name, index=False)
    shutil.rmtree(parts_dir)
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="folder with inventory.csv and the images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--nist-photo-scale", choices=("use", "ignore"), default="use")
    ap.add_argument("--closeup-centre", choices=("face", "band"), default="band",
                    help="centring of the NIST close-ups (see normalize_dataset.py); 'band' since DEVLOG #67")
    ap.add_argument("--merge-only", action="store_true", help="only merge the finished parts in <out>_parts")
    args = ap.parse_args()
    parts_dir = args.out.with_name(args.out.name + "_parts")
    if not args.merge_only:
        inv = pd.read_csv(args.input / "inventory.csv")
        procs = []
        for k, studies in enumerate(split(inv, args.parts), 1):
            name = f"inventory_part{k}.csv"
            inv[inv.study.isin(studies)].to_csv(args.input / name, index=False)
            cmd = [sys.executable, str(SCRIPTS / "normalize_dataset.py"), "--input", str(args.input),
                   "--inventory", name, "--out", str(parts_dir / f"part{k}"),
                   "--nist-photo-scale", args.nist_photo_scale, "--closeup-centre", args.closeup_centre]
            log_file = open(args.input / f"normalize_part{k}.log", "w", encoding="utf-8")
            procs.append((k, studies, subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT), log_file))
            print(f"part {k}: {', '.join(studies)}", flush=True)
        for k, _, p, log_file in procs:
            p.wait()
            log_file.close()
            if p.returncode:
                raise SystemExit(f"part {k} failed (exit {p.returncode}); see {args.input / f'normalize_part{k}.log'}")
    log = merge(parts_dir, args.out)
    print(f"{len(log)} samples -> {args.out}; {int(log.needs_review.sum())} flagged for review")


if __name__ == "__main__":
    main()
