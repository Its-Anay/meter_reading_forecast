"""Selectively download the needed files from Kaggle into data/raw/.

Files keep their Kaggle-relative path, e.g. data/raw/halfhourly_dataset/halfhourly_dataset/block_0.csv.
"""

import subprocess
import sys
import zipfile

from meter_analysis.config import BLOCKS, KAGGLE_DATASET, RAW_DIR

FILES = [f"halfhourly_dataset/halfhourly_dataset/block_{n}.csv" for n in BLOCKS] + [
    "weather_hourly_darksky.csv",
    "uk_bank_holidays.csv",
    "informations_households.csv",
]


def fetch(remote: str) -> None:
    """Download one file unless present; unzip it if Kaggle delivered a zip."""
    local = RAW_DIR / remote
    if local.exists():
        print(f"skip   {remote}")
        return
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", KAGGLE_DATASET]
    subprocess.run([*cmd, "-f", remote, "-p", str(RAW_DIR), "-q"], check=True)
    zipped = local.with_name(local.name + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as zf:
            zf.extract(local.name, local.parent)
        zipped.unlink()
    print(f"fetch  {remote} ({local.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    for remote in FILES:
        fetch(remote)
    total = sum(p.stat().st_size for p in RAW_DIR.rglob("*") if p.is_file())
    print(f"raw total: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
