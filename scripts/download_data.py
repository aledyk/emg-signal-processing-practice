"""
download_data.py - download the two public EMG datasets used in this repo.

Run it from the repository's main folder:

    python scripts/download_data.py            # both datasets
    python scripts/download_data.py physionet  # only the needle EMG examples
    python scripts/download_data.py uci        # only the gesture dataset

The files go into the data/ folder, which git ignores (data is never
committed; anyone can download it again with this script).

Datasets and licenses
---------------------
1. PhysioNet "Examples of Electromyograms" (emgdb 1.0.0)
   License: Open Data Commons Attribution License v1.0
   https://physionet.org/content/emgdb/1.0.0/
2. UCI Machine Learning Repository "EMG data for gestures"
   (Krilova et al., 2018, DOI 10.24432/C5ZP5C)
   License: CC BY 4.0
   https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

PHYSIONET_URL = "https://physionet.org/files/emgdb/1.0.0/"
PHYSIONET_RECORDS = ["emg_healthy", "emg_myopathy", "emg_neuropathy"]

UCI_URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"


def download(url, destination):
    """Download one file, unless it is already there."""
    destination = Path(destination)
    if destination.exists():
        print(f"  already have {destination.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, destination)


def get_physionet():
    print("PhysioNet: Examples of Electromyograms")
    out = DATA_DIR / "physionet_emgdb"
    for record in PHYSIONET_RECORDS:
        for ext in (".hea", ".dat"):
            download(PHYSIONET_URL + record + ext, out / (record + ext))


def safe_extract(zip_path, out_dir):
    """Unzip, refusing any file that would land outside out_dir."""
    out_dir = Path(out_dir).resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (out_dir / member).resolve()
            if not str(target).startswith(str(out_dir)):
                raise ValueError(f"Unsafe path in zip file: {member}")
        zf.extractall(out_dir)


def get_uci():
    print("UCI: EMG data for gestures")
    out = DATA_DIR / "uci_emg_gestures"
    zip_path = out / "emg_data_for_gestures.zip"
    download(UCI_URL, zip_path)
    # The zip may contain another zip inside; unzip until only .txt files remain.
    safe_extract(zip_path, out)
    for inner in out.rglob("*.zip"):
        if inner != zip_path:
            safe_extract(inner, inner.parent)
    n_files = len([p for p in out.rglob("*.txt") if "readme" not in p.name.lower()])
    print(f"  {n_files} recording files ready in {out}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["physionet", "uci"]
    if "physionet" in which:
        get_physionet()
    if "uci" in which:
        get_uci()
    print("Done.")
