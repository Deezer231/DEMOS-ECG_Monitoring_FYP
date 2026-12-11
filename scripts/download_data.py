#!/usr/bin/env python3
"""
download_data.py - download the three PhysioNet databases for the Dual-Mode ECG project.

    mitdb  MIT-BIH Arrhythmia Database                 (~100 MB)
    afdb   MIT-BIH Atrial Fibrillation Database        (~600 MB)
    vfdb   MIT-BIH Malignant Ventricular Ectopy DB     (~35 MB)

Files go to data/raw/<db>/ in the project folder. Only the header (.hea), signal (.dat)
and reference annotation (.atr) files are fetched. Re-running skips files that are
already complete, so an interrupted download can simply be started again.

Usage (from anywhere):
    pip install wfdb
    python scripts/download_data.py              # all three
    python scripts/download_data.py mitdb        # just one
"""

import argparse
from pathlib import Path

import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DBS = ["mitdb", "afdb", "vfdb"]

# afdb records 00735 and 03665 have annotation files only (no signals), so skip them.
SKIP = {"afdb": {"00735", "03665"}}


def list_records(db):
    # wfdb 6.x renamed get_record_list -> list_records; support both.
    if hasattr(wfdb, "list_records"):
        return wfdb.list_records(db)
    return wfdb.get_record_list(db)


def download(db, dest, records):
    # wfdb 6.x renamed dl_database -> download_records; support both.
    if hasattr(wfdb, "download_records"):
        wfdb.download_records(db, dest, records=records, annotators=["atr"], verbose=True)
    else:
        wfdb.dl_database(db, dl_dir=str(dest), records=records, annotators=["atr"])


def main():
    ap = argparse.ArgumentParser(description="Download mitdb, afdb and vfdb from PhysioNet.")
    ap.add_argument("databases", nargs="*", default=DEFAULT_DBS,
                    help="databases to download (default: mitdb afdb vfdb)")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "raw",
                    help="parent folder for the downloads (default: data/raw)")
    args = ap.parse_args()

    for db in args.databases:
        dest = args.out / db
        dest.mkdir(parents=True, exist_ok=True)
        records = [r for r in list_records(db) if r not in SKIP.get(db, set())]
        print(f"\n{db}: downloading {len(records)} records to {dest}")
        download(db, dest, records)

    print("\nDone. Next: python scripts/split_records.py")


if __name__ == "__main__":
    main()
