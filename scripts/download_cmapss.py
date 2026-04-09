"""
Download NASA CMAPSS FD001 files.

Supports:
- Kaggle API dataset (preferred if available)
- Public GitHub mirrors (fallback)

Usage:
    python scripts/download_cmapss.py
    python scripts/download_cmapss.py --source kaggle
    python scripts/download_cmapss.py --source mirrors
"""

import argparse
from pathlib import Path
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve


RAW_DIR = Path("data/raw")

TARGET_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")

# Public mirrors because NASA links occasionally change.
MIRRORS = [
    "https://raw.githubusercontent.com/mapr-demos/predictive-maintenance/master/notebooks/jupyter/Dataset/CMAPSSData/{name}",
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/{name}",
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/{name}",
]


def _kaggle_available() -> bool:
    try:
        proc = subprocess.run(
            ["kaggle", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0
    except FileNotFoundError:
        return False


def _download_from_kaggle() -> bool:
    """
    Download dataset zip using Kaggle CLI.
    Requires:
    - pip install kaggle
    - configured API credentials (~/.kaggle/kaggle.json)
    """
    if not _kaggle_available():
        print("Kaggle CLI not found; skipping Kaggle source.")
        return False

    dataset = "bishals098/nasa-turbofan-engine-degradation-simulation"
    print(f"Trying Kaggle dataset: {dataset}")
    proc = subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            dataset,
            "-p",
            str(RAW_DIR),
            "--unzip",
            "--force",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("Kaggle download failed.")
        if proc.stderr.strip():
            print(proc.stderr.strip())
        return False

    # Normalize expected files to data/raw root.
    for name in TARGET_FILES:
        path = RAW_DIR / name
        if path.exists() and path.stat().st_size > 0:
            continue
        nested = list(RAW_DIR.rglob(name))
        if nested:
            src = nested[0]
            if src != path:
                path.write_bytes(src.read_bytes())

    ok = all((RAW_DIR / name).exists() and (RAW_DIR / name).stat().st_size > 0 for name in TARGET_FILES)
    if ok:
        print("Kaggle source download complete.")
    return ok


def _download_one(name: str, dst: Path) -> bool:
    for template in MIRRORS:
        url = template.format(name=name)
        try:
            print(f"Trying: {url}")
            urlretrieve(url, dst)
            # Guard against empty/bad downloads. RUL files can be small.
            if dst.exists() and dst.stat().st_size > 0:
                print(f"Saved: {dst}")
                return True
            if dst.exists():
                dst.unlink()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            print(f"  Failed: {exc}")
    return False


def _missing_files() -> list[str]:
    missing = []
    for name in TARGET_FILES:
        path = RAW_DIR / name
        if not (path.exists() and path.stat().st_size > 0):
            missing.append(name)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CMAPSS FD001 files.")
    parser.add_argument(
        "--source",
        choices=("auto", "kaggle", "mirrors"),
        default="auto",
        help="Download source preference.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.source in ("auto", "kaggle"):
        if _download_from_kaggle():
            print("\nDone. Files available in data/raw:")
            for name in TARGET_FILES:
                print(f"- {name}")
            return
        if args.source == "kaggle":
            print("Kaggle-only mode failed.")
            raise SystemExit(1)

    for name in _missing_files():
        path = RAW_DIR / name
        if path.exists():
            path.unlink()
        _download_one(name, path)

    missing = _missing_files()
    if missing:
        print("\nCould not download all required files.")
        print("Missing:")
        for name in missing:
            print(f"- {name}")
        print("\nPlease manually place them in data/raw and rerun main.py.")
        raise SystemExit(1)

    print("\nDone. Files available in data/raw:")
    for name in TARGET_FILES:
        print(f"- {name}")


if __name__ == "__main__":
    main()
