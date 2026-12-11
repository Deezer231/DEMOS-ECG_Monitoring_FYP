#!/usr/bin/env python3
"""
split_records.py - patient-level train / val / test split for the Dual-Mode ECG project.

What it does
  1. Reads the rhythm annotations (.atr) of every record in data/raw/mitdb, afdb, vfdb.
  2. Adds up how many minutes of each rhythm class (NORMAL, AF, VF, VT, OTHER, NOISY)
     each patient has.
  3. For each database separately, tries many random patient-level splits and keeps the
     one whose class proportions are closest to 70 / 15 / 15, with the rule that any class
     held by 3 or more patients must appear in train, val AND test.

Whole patients go to exactly one split, so nobody appears in both train and test.
Same data + same seed = same split, every time.

Usage (from anywhere):
    python scripts/split_records.py                # writes splits/
    python scripts/split_records.py --force        # overwrite an existing split

Outputs (in splits/):
    train.txt, val.txt, test.txt   one "database/record" per line
    record_rhythms.csv             minutes of each class per record + its split
    split_summary.csv              minutes of each class per database and split
    split_info.json                settings used (seed, fractions, exclusions, label map)

Once you have trained anything on this split, do not regenerate it.
"""

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASES = ["mitdb", "afdb", "vfdb"]
SPLITS = ["train", "val", "test"]

# Final classes for the project. To change them, edit CLASS_MAP below.
CLASSES = ["NORMAL", "AF", "VF", "VT", "OTHER", "NOISY"]

# Rhythm label (the aux_note of a rhythm annotation, e.g. "(AFIB") -> class, per database.
# Any label not listed here is counted as UNMAPPED, left out of the split balancing,
# and reported at the end so you can add it.
CLASS_MAP = {
    "mitdb": {
        "(N": "NORMAL",
        "(AFIB": "AF", "(AFL": "AF",
        "(VFL": "VF",
        "(VT": "VT",
        "(AB": "OTHER", "(B": "OTHER", "(BII": "OTHER", "(IVR": "OTHER",
        "(NOD": "OTHER", "(P": "OTHER", "(PREX": "OTHER", "(SBR": "OTHER",
        "(SVTA": "OTHER", "(T": "OTHER",
    },
    # NOTE: in afdb, "(N" means "any rhythm other than AFIB, AFL or J" (mostly sinus
    # rhythm). Change it to "OTHER" if Normal should only come from verified sinus rhythm.
    "afdb": {
        "(N": "NORMAL",
        "(AFIB": "AF", "(AFL": "AF",
        "(J": "OTHER",
    },
    "vfdb": {
        "(N": "NORMAL", "(NSR": "NORMAL",
        "(AFIB": "AF", "(AF": "AF", "(AFL": "AF",
        "(VF": "VF", "(VFIB": "VF", "(VFL": "VF",
        "(VT": "VT",
        "(NOISE": "NOISY",
        "(ASYS": "OTHER", "(B": "OTHER", "(BI": "OTHER", "(BII": "OTHER",
        "(HGEA": "OTHER", "(NOD": "OTHER", "(PM": "OTHER", "(SBR": "OTHER",
        "(SVTA": "OTHER", "(VER": "OTHER",
    },
}

# Records left out of the project.
EXCLUDE = {
    "mitdb": {"102", "104", "107", "217"},  # paced records (standard practice)
    "afdb": {"00735", "03665"},             # annotation files only, no signals
    "vfdb": set(),
}

# Records from the same person, which must stay in the same split.
PATIENT_GROUPS = {
    "mitdb": [{"201", "202"}],
}

MISSING_CLASS_PENALTY = 10.0  # score penalty per (split, class) that is missing a class


# --------------------------------------------------------------------------- reading

def clean_label(note):
    return (note or "").replace("\x00", "").strip()


def read_atr(path):
    # wfdb 6.x renamed rdann -> read_annotations; support both.
    if hasattr(wfdb, "read_annotations"):
        return wfdb.read_annotations(path, annotator="atr")
    return wfdb.rdann(path, "atr")


def read_record(db, db_dir, rec):
    """Return dict with fs, duration and minutes per class for one record, or None + reason."""
    path = db_dir / rec
    try:
        hdr = wfdb.rdheader(str(path))
    except Exception as e:  # noqa: BLE001
        return None, f"header unreadable ({e})"

    if not hdr.n_sig or not hdr.sig_len:
        return None, "no signals in header"
    sig_files = set(hdr.file_name or [])
    missing = [f for f in sig_files if not (db_dir / f).exists()]
    if missing:
        return None, f"signal file(s) missing: {', '.join(sorted(missing))}"
    if not (db_dir / f"{rec}.atr").exists():
        return None, "no .atr annotation file"

    fs = float(hdr.fs)
    n = int(hdr.sig_len)
    ann = read_atr(str(path))
    notes = ann.aux_note if ann.aux_note is not None else [""] * len(ann.sample)

    changes = sorted(
        (int(s), clean_label(a)) for s, a in zip(ann.sample, notes)
        if clean_label(a).startswith("(")
    )

    minutes = defaultdict(float)
    unmapped = defaultdict(float)
    first = changes[0][0] if changes else n
    if first > 0:
        minutes["UNLABELLED"] += min(first, n) / fs / 60

    for i, (start, label) in enumerate(changes):
        end = changes[i + 1][0] if i + 1 < len(changes) else n
        start, end = min(max(start, 0), n), min(max(end, 0), n)
        if end <= start:
            continue
        dur = (end - start) / fs / 60
        cls = CLASS_MAP[db].get(label)
        if cls is None:
            minutes["UNMAPPED"] += dur
            unmapped[label] += dur
        else:
            minutes[cls] += dur

    return {"fs": fs, "duration_min": n / fs / 60, "minutes": minutes, "unmapped": unmapped}, None


def patient_id(db, rec):
    for group in PATIENT_GROUPS.get(db, []):
        if rec in group:
            return "+".join(sorted(group))
    return rec


# --------------------------------------------------------------------------- splitting

def choose_split(M, fractions, trials, min_minutes, rng):
    """
    M: (patients x classes) minutes. Returns (assignment array 0/1/2, score, must-have mask).
    0 = train, 1 = val, 2 = test.
    """
    G, C = M.shape
    totals = M.sum(axis=0)
    active = totals > 0
    S = np.zeros_like(M)
    S[:, active] = M[:, active] / totals[active]  # share of each class held by each patient

    target = np.array([1 - fractions["val"] - fractions["test"], fractions["val"], fractions["test"]])
    if G < 3:
        return np.zeros(G, dtype=np.int8), float("nan"), np.zeros(C, dtype=bool)

    n_val = max(1, round(fractions["val"] * G))
    n_test = max(1, round(fractions["test"] * G))

    # Classes that 3+ patients have (at least min_minutes each) must reach every split.
    must = (M >= min_minutes).sum(axis=0) >= 3

    best_score, best_assign = np.inf, None
    chunk = 5000
    for start in range(0, trials, chunk):
        t = min(chunk, trials - start)
        rank = rng.random((t, G)).argsort(axis=1).argsort(axis=1)
        assign = np.zeros((t, G), dtype=np.int8)
        assign[rank < n_test] = 2
        assign[(rank >= n_test) & (rank < n_test + n_val)] = 1

        onehot = np.stack([assign == s for s in range(3)], axis=1).astype(float)  # t x 3 x G
        share = onehot @ S  # t x 3 x C
        mins = onehot @ M   # t x 3 x C

        score = ((share[:, :, active] - target[None, :, None]) ** 2).sum(axis=(1, 2))
        missing = ((mins < min_minutes) & must[None, None, :]).sum(axis=(1, 2))
        score = score + MISSING_CLASS_PENALTY * missing

        i = int(score.argmin())
        if score[i] < best_score:
            best_score, best_assign = float(score[i]), assign[i].copy()

    return best_assign, best_score, must


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Patient-level stratified train/val/test split.")
    ap.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "splits")
    ap.add_argument("--val", type=float, default=0.15, help="fraction of patients for validation")
    ap.add_argument("--test", type=float, default=0.15, help="fraction of patients for test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=50000, help="random splits tried per database")
    ap.add_argument("--min-minutes", type=float, default=1.0,
                    help="minutes of a class a split needs to count as 'having' it")
    ap.add_argument("--keep-paced", action="store_true", help="keep mitdb paced records")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args()

    if (args.out / "train.txt").exists() and not args.force:
        sys.exit(f"A split already exists in {args.out}. Keep it fixed once you've used it. "
                 "Use --force only if you really mean to replace it.")

    exclude = {db: set(s) for db, s in EXCLUDE.items()}
    if args.keep_paced:
        exclude["mitdb"] -= {"102", "104", "107", "217"}

    fractions = {"val": args.val, "test": args.test}
    rng = np.random.default_rng(args.seed)

    rows, unmapped_all, skipped = [], defaultdict(float), []
    for db in DATABASES:
        db_dir = args.data / db
        if not db_dir.is_dir():
            print(f"[{db}] folder not found ({db_dir}) - skipping. Run download_data.py first.")
            continue
        recs = sorted(p.stem for p in db_dir.glob("*.hea"))
        for rec in recs:
            if rec in exclude.get(db, set()):
                skipped.append((db, rec, "excluded"))
                continue
            info, reason = read_record(db, db_dir, rec)
            if info is None:
                skipped.append((db, rec, reason))
                continue
            for label, m in info["unmapped"].items():
                unmapped_all[(db, label)] += m
            row = {"database": db, "record": rec, "patient": patient_id(db, rec),
                   "fs": info["fs"], "duration_min": round(info["duration_min"], 2)}
            for c in CLASSES + ["UNLABELLED", "UNMAPPED"]:
                row[c] = info["minutes"].get(c, 0.0)
            rows.append(row)

    if not rows:
        sys.exit("No usable records found. Run scripts/download_data.py first.")

    df = pd.DataFrame(rows)
    df["split"] = ""
    scores, warnings = {}, []

    for db in DATABASES:
        sub = df[df.database == db]
        if sub.empty:
            continue
        pat = sub.groupby("patient")[CLASSES].sum()
        assign, score, must = choose_split(pat.to_numpy(float), fractions,
                                           args.trials, args.min_minutes, rng)
        scores[db] = score
        pat_split = {p: SPLITS[a] for p, a in zip(pat.index, assign)}
        df.loc[sub.index, "split"] = sub["patient"].map(pat_split)

        # Report classes that could not be spread across all three splits.
        held_by = (pat >= args.min_minutes).sum(axis=0)
        for c in CLASSES:
            if 0 < held_by[c] < 3:
                where = sorted(set(df.loc[sub.index][df.loc[sub.index, c] >= args.min_minutes]["split"]))
                warnings.append(f"[{db}] {c} is held by only {held_by[c]} patient(s), "
                                f"so it only appears in: {', '.join(where)}")
        for c, needed in zip(CLASSES, must):
            if needed:
                per = df.loc[sub.index].groupby("split")[c].sum()
                for s in SPLITS:
                    if per.get(s, 0.0) < args.min_minutes:
                        warnings.append(f"[{db}] {c} is missing from {s} despite 3+ patients having it")

    # ---- write outputs
    args.out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        recs = df[df.split == s].sort_values(["database", "record"])
        (args.out / f"{s}.txt").write_text(
            "".join(f"{d}/{r}\n" for d, r in zip(recs.database, recs.record)))

    out_cols = ["database", "record", "patient", "split", "fs", "duration_min"] + CLASSES + ["UNLABELLED", "UNMAPPED"]
    df[out_cols].round(2).sort_values(["database", "record"]).to_csv(args.out / "record_rhythms.csv", index=False)

    summary = []
    for db in DATABASES + ["ALL"]:
        sub = df if db == "ALL" else df[df.database == db]
        if sub.empty:
            continue
        totals = sub[CLASSES].sum()
        for s in SPLITS:
            part = sub[sub.split == s]
            row = {"database": db, "split": s, "records": len(part), "patients": part.patient.nunique()}
            for c in CLASSES:
                m = part[c].sum()
                row[f"{c}_min"] = round(m, 1)
                row[f"{c}_%"] = round(100 * m / totals[c], 1) if totals[c] > 0 else None
            summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / "split_summary.csv", index=False)

    info = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed, "fractions": {"train": 1 - args.val - args.test, **fractions},
        "trials": args.trials, "min_minutes": args.min_minutes,
        "excluded": {db: sorted(s) for db, s in exclude.items()},
        "patient_groups": {db: [sorted(g) for g in gs] for db, gs in PATIENT_GROUPS.items()},
        "class_map": CLASS_MAP, "scores": scores, "wfdb_version": wfdb.__version__,
    }
    (args.out / "split_info.json").write_text(json.dumps(info, indent=2))

    # ---- console report
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("\nMinutes of each class per split (and % of that database's total):\n")
    show = summary[["database", "split", "records"] + [f"{c}_min" for c in CLASSES]].copy()
    for c in CLASSES:
        pct = summary[f"{c}_%"].map(lambda v: "" if pd.isna(v) else f" ({v:.0f}%)")
        show[c] = summary[f"{c}_min"].map(lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}") + pct
        show = show.drop(columns=f"{c}_min")
    print(show.to_string(index=False))

    if skipped:
        print("\nSkipped records:")
        for db, rec, why in skipped:
            print(f"  {db}/{rec}: {why}")
    if unmapped_all:
        print("\n*** UNMAPPED rhythm labels (not counted in any class). Add them to CLASS_MAP "
              "and re-run with --force: ***")
        for (db, label), m in sorted(unmapped_all.items()):
            print(f"  {db}: {label!r}  {m:.1f} min")
    if warnings:
        print("\nNotes:")
        for w in warnings:
            print("  " + w)

    print(f"\nWrote {args.out}/train.txt, val.txt, test.txt, record_rhythms.csv, "
          f"split_summary.csv, split_info.json")


if __name__ == "__main__":
    main()
