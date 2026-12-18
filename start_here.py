#!/usr/bin/env python3
"""START HERE: set up and run the cartridge-case masking program, then check the results.

Windows:        double-click this file, or open a terminal in this folder and type   py start_here.py
macOS / Linux:  open a terminal in this folder and type   python3 start_here.py

What it does (only Python itself is needed to start):
  1. creates a private Python environment in the folder ".venv" (nothing is installed system-wide);
  2. installs the exact library versions listed in cartridge-masking/requirements.txt, from the
     folder "wheels" when it is present (no internet needed), otherwise from pypi.org;
  3. runs the masking program on the sample files in this repository (5 files, 2 cases);
  4. compares every result with the author's results and prints IDENTICAL / PASS / DIFFERENT;
  5. opens the folder "my_results" with the coloured masks.

Options:
  --full       process every sample (35 x 9mm + 134 other calibers); needs the full data set
  --tests      also run the automated tests
  --no-pause   do not wait for Enter at the end
  --only PACK  process only one data pack: 9mm or other
  --no-open    do not open the results folder at the end
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "cartridge-masking"
REQUIREMENTS = CODE / "requirements.txt"
WHEELS = ROOT / "wheels"
VENV_DIR = ROOT / ".venv"
OUT = ROOT / "my_results"
EXPECTED = ROOT / "expected_results"
TESTED_PYTHON = (3, 13)
MEASUREMENTS = {"photo", "2d-photo-BF-S", "2d-photo-BF-R", "3d-topography-x3p"}

# Data packs. "photo_scale" is the normalisation setting the author's results were made with
# (cartridge-masking/docs/DEVLOG.md #55). "dev" is where the author's results live in the
# development repository, used when the folder "expected_results" is not present.
PACKS = [
    {"key": "9mm", "folder": "cartridge-9mm-baseline", "photo_scale": "ignore", "evaluate": True,
     "dev": {"m2": "outputs/m2", "m3": "outputs/m3", "m4": "outputs/m4", "multiscan": "outputs/multiscan/9mm"}},
    {"key": "other", "folder": "cartridge-images-v2-other", "photo_scale": "use", "evaluate": False,
     "dev": {"m2": "outputs/m5/m2", "m3": "outputs/m5/m3", "multiscan": "outputs/multiscan/other"}},
]
# Quick run: the NIST sample files in this repository. Fadul 4-2 (9mm): 3D scan and side-light
# photo. Lightstone SW 4-1 (.40 S&W): 3D scan, side-light and ring-light photo.
QUICK_FILES = {
    "9mm": ["nist_fadul_Fadul_4_2.x3p", "nist_fadul_Fadul_4_2_BF_S.png"],
    "other": ["Lightstone SW 4-1.x3p", "Lightstone SW 4-1 BF S.png", "Lightstone SW 4-1 BF R.png"],
}


class StepFailed(Exception):
    pass


class Log:
    """Print to the screen and to my_results/run_log.txt."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = open(path, "a", encoding="utf-8")

    def __call__(self, message: str = "") -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list, log: Log, title: str, cwd: Path = CODE) -> None:
    log(f"\n>>> {title}")
    env = dict(os.environ, PYTHONPATH=str(CODE / "src"), PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               MPLBACKEND="Agg")
    t0 = time.time()
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        log("    " + line.rstrip())
    proc.wait()
    log(f"    ({time.time() - t0:.0f} s)")
    if proc.returncode != 0:
        raise StepFailed(f"{title} (exit code {proc.returncode})")


def check_python(log: Log) -> None:
    version = sys.version_info[:2]
    log(f"Python {platform.python_version()} ({sys.executable}) on {platform.system()} {platform.release()}")
    if version < (3, 11):
        raise StepFailed("Python 3.11 or newer is needed. Please install Python 3.13 (see README.md).")
    if version != TESTED_PYTHON:
        log(f"Note: this package was tested with Python 3.13; you are using {version[0]}.{version[1]}.\n"
            f"      If installing the libraries fails, install Python 3.13 and run:  py -3.13 start_here.py")
    if os.name == "nt" and len(str(ROOT)) > 70:
        log(f"Note: this folder has a long path ({len(str(ROOT))} characters). If Windows reports a path\n"
            f"      problem, move the folder to a short path such as C:\\work and run again.")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def offline_wheels_usable() -> bool:
    """The bundled wheels are for 64-bit Windows and Python 3.13 only."""
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return (os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
            and any(tag in w.name for w in WHEELS.glob("numpy-*.whl")))


def setup_environment(log: Log) -> Path:
    py = venv_python()
    if not py.exists():
        log("\n>>> Creating a private Python environment in the folder .venv")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    stamp = VENV_DIR / "installed.json"
    wanted = {"requirements": sha256(REQUIREMENTS), "python": platform.python_version()}
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) == wanted:
        log("\nLibraries already installed (delete the folder .venv to reinstall).")
        return py
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQUIREMENTS]
    if offline_wheels_usable():
        cmd += ["--no-index", "--find-links", WHEELS]
        source = "offline, from the folder 'wheels'"
    else:
        source = "from pypi.org, needs internet; about 150 MB, first run only"
    run(cmd, log, f"Installing the libraries ({source})", cwd=ROOT)
    stamp.write_text(json.dumps(wanted), encoding="utf-8")
    return py


def inventory(folder: Path) -> list[dict]:
    with open(folder / "inventory.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["photo_category"] in MEASUREMENTS]


def expected_dir(pack: dict, step: str) -> Path | None:
    for candidate in (EXPECTED / pack["key"] / step, CODE / pack["dev"].get(step, "-")):
        if candidate.is_dir():
            return candidate
    return None


def process_pack(py: Path, pack: dict, full: bool, log: Log) -> Path | None:
    data = ROOT / pack["folder"]
    if not (data / "inventory.csv").is_file():
        return None
    rows = inventory(data)
    missing = [r["path"] for r in rows if not (data / r["path"]).is_file()]
    if full and missing:
        raise StepFailed(f"--full needs all images, but {len(missing)} of {len(rows)} files of {pack['folder']} "
                         "are missing. This repository holds only the sample files: download the others from the "
                         "links in cartridge-masking/docs/DATA_SOURCES.md, or run without --full.")
    files = None if full else [f for f in QUICK_FILES[pack["key"]] if f in {r["filename"] for r in rows}]
    if files == []:
        return None
    out = OUT / pack["key"]
    norm, m2, m3 = out / "normalized", out / "m2", out / "m3"
    k = pack["key"]
    cmd = [py, "scripts/normalize_dataset.py", "--input", data, "--out", norm,
           "--nist-photo-scale", pack["photo_scale"]]
    run(cmd + (["--files", *files] if files else []), log,
        f"[{k}] Step 1: normalise ({'all images' if full else str(len(files)) + (' image' if len(files) == 1 else ' images')}: find the primer, centre and scale)")
    with open(norm / "normalization_log.csv", encoding="utf-8", newline="") as f:
        modalities = {r["modality"] for r in csv.DictReader(f)}
    if "x3p" in modalities:
        run([py, "scripts/run_m2.py", "--normalized", norm, "--dataset", data, "--out", m2], log,
            f"[{k}] Step 2: colour the 3D scans")
    if "photo" in modalities:
        run([py, "scripts/run_m3.py", "--normalized", norm, "--dataset", data, "--m2", m2, "--out", m3], log,
            f"[{k}] Step 3: colour the photos")
    if full:
        index = []
        if k == "other":
            run([py, "scripts/normalization_sheet.py", "--normalized", norm, "--out", norm / "review_sheets"], log,
                f"[{k}] numbered overview sheets")
            index = ["--index", norm / "review_sheets" / "index.csv"]
        run([py, "scripts/review_sheet.py", "--normalized", norm, "--dataset", data, "--m2", m2, "--m3", m3,
             "--out", out / "review", *index], log, f"[{k}] Step 4: review sheets (before / after)")
        if pack["evaluate"]:
            run([py, "scripts/evaluate.py", "--annotations", "annotations", "--normalized", norm, "--dataset", data,
                 "--results", out, "--out", out / "m4"], log, f"[{k}] Step 5: evaluation against the hand labels")
        run([py, "scripts/run_multiscan.py", "--normalized", norm, "--m2", m2, "--m3", m3, "--out",
             out / "multiscan"], log, f"[{k}] Step 6: one case, several scans (multi-scan fusion)")
    cmd = [py, "scripts/compare_results.py", "--actual", out, "--out", out / "comparison.csv"]
    for step in ("m2", "m3", "m4", "multiscan"):
        d = expected_dir(pack, step)
        if d is not None and (full or step in ("m2", "m3")):
            cmd += [f"--expected-{step}", d]
    try:
        run(cmd, log, f"[{k}] Check: compare with the author's results")
    except StepFailed as exc:                                # the results exist; only the check failed
        log(f"WARNING: the comparison could not be completed ({exc}); the results are in {out}")
    return out


def open_folder(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(path)                                  # noqa: S606 - opens Explorer
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="process every sample (needs the full data set)")
    ap.add_argument("--tests", action="store_true", help="also run the automated tests")
    ap.add_argument("--no-pause", action="store_true", help="do not wait for Enter at the end")
    ap.add_argument("--only", choices=[p["key"] for p in PACKS], help="process only this data pack")
    ap.add_argument("--no-open", action="store_true", help="do not open the results folder at the end")
    args = ap.parse_args()

    log = Log(OUT / "run_log.txt")
    log("=" * 78)
    log(f"Cartridge-case masking - {'full run' if args.full else 'quick run (sample files)'} - "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 78)
    t0, code = time.time(), 0
    try:
        check_python(log)
        py = setup_environment(log)
        packs = [p for p in PACKS if args.only in (None, p["key"])]
        done = [p for p in (process_pack(py, pack, args.full, log) for pack in packs) if p is not None]
        if not done:
            raise StepFailed("No images found: the folders cartridge-9mm-baseline / cartridge-images-v2-other "
                             "must be next to this file.")
        if args.tests:
            run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider"], log, "Automated tests (pytest)")
        log("\n" + "=" * 78)
        log(f"FINISHED in {(time.time() - t0) / 60:.1f} min.")
        log(f"Coloured masks:  my_results\\<pack>\\m2 (3D) and m3 (photos)\\<sample>\\side_by_side.png")
        log("Comparison with the author's results:  my_results\\<pack>\\comparison.csv (see SUMMARY above)")
        if not args.full:
            log("To process every sample:  py start_here.py --full   (macOS / Linux: python3 start_here.py --full)")
        log("=" * 78)
        if not args.no_open:
            open_folder(OUT)
    except StepFailed as exc:
        code = 1
        log(f"\nSTOPPED: {exc}")
        log(f"The full output is in {OUT / 'run_log.txt'}. See 'If something goes wrong' in README.md.")
    except Exception:
        code = 1
        log("\nUNEXPECTED ERROR:\n" + traceback.format_exc())
        log(f"The full output is in {OUT / 'run_log.txt'}.")
    if not args.no_pause:
        try:
            input("\nPress Enter to close this window ...")
        except EOFError:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
