"""
Look at atrial fibrillation (AF) in the MIT-BIH Atrial Fibrillation Database (afdb).

What it does
  1. Streams one record from PhysioNet with the wfdb library (nothing big is saved).
  2. Finds a stretch the doctors labelled AF "(AFIB", and a stretch labelled normal "(N".
  3. Plots a strip of each, with the R-peaks marked and the gaps between beats (R-R intervals).
  4. Zooms in on ONE beat from the AF stretch and saves it as a picture and a CSV.
  5. Prints simple numbers: heart rate and how irregular the gaps are, AF versus normal.

Run:   python view_af_beat.py
Other: python view_af_beat.py --record 04015 --seconds 10 --outdir pictures

Notes
  * The R-peak positions come from the database's ".qrs" file, which is NOT hand-checked.
    The script nudges each one to the nearest peak in the signal, but look at the plots.
  * You cannot "see AF" in one beat. AF shows up as (a) gaps between beats that are
    irregular and (b) no clear P wave before each QRS. The single-beat plot lets you look
    for (b); the strip shows (a).
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

import wfdb

DB = "afdb"
CHANNEL = 0  # first ECG channel (afdb has two leads)


def bandpass(x, fs, lo=0.5, hi=40.0):
    sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def rhythm_segments(ann, n_samples):
    """Turn the '+' rhythm annotations into (start, end, label) segments."""
    segs = []
    marks = [(s, (a or "").strip("\x00").strip())
             for s, sym, a in zip(ann.sample, ann.symbol, ann.aux_note) if sym == "+"]
    for i, (start, label) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else n_samples
        segs.append((int(start), int(end), label))
    return segs


def find_segment(segs, label, min_len):
    for start, end, lab in segs:
        if lab == label and end - start >= min_len:
            return start, end
    return None


def snap_to_peaks(sig, peaks, fs, half_window_s=0.05):
    """Move each annotated beat to the same part of the QRS every time.

    The QRS can point up or down (or both). We find which direction dominates
    in this stretch, then put every marker on the top (or bottom) of that
    direction, so the gaps between beats are measured consistently."""
    base = np.median(sig)
    w = int(half_window_s * fs)
    spans = [(max(0, p - w), min(len(sig), p + w + 1)) for p in peaks]
    signs = []
    for lo, hi in spans:
        seg = sig[lo:hi] - base
        signs.append(np.sign(seg[np.argmax(np.abs(seg))]))
    polarity = 1.0 if np.sum(signs) >= 0 else -1.0
    out = [lo + int(np.argmax(polarity * (sig[lo:hi] - base))) for lo, hi in spans]
    return np.array(sorted(set(out)))


def rr_stats(peaks, fs):
    rr = np.diff(peaks) / fs
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    blocks = [rr[i:i + 30] for i in range(0, len(rr) - 29, 30)]
    short = float(np.median([b.std() / b.mean() for b in blocks])) if blocks else float("nan")
    return {
        "beats": len(peaks),
        "mean heart rate (beats/min)": 60.0 / rr.mean(),
        "R-R mean (s)": rr.mean(),
        "R-R std over whole stretch / mean": rr.std() / rr.mean(),
        "R-R std per 30 beats / mean (median)": short,
        "beat-to-beat change (RMSSD) / mean": rmssd / rr.mean(),
    }


def calmest_window(peaks, n_win, fs):
    """Start sample of the n_win-sample window whose R-R gaps change least from beat to beat."""
    best, best_score = 0, None
    for start in range(0, max(1, peaks.max() - n_win), int(fs)):
        p = peaks[(peaks >= start) & (peaks < start + n_win)]
        if len(p) < 6:
            continue
        rr = np.diff(p) / fs
        score = float(np.sqrt(np.mean(np.diff(rr) ** 2)) / rr.mean())
        if best_score is None or score < best_score:
            best, best_score = start, score
    return best


def plot_strip(t, sig, peaks_in, fs, title, path, colour):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    ax1.plot(t, sig, color=colour, lw=1)
    ax1.plot(t[peaks_in], sig[peaks_in], "v", color="black", ms=6, label="R-peaks")
    ax1.set_ylabel("ECG (mV, filtered)")
    ax1.set_title(title)
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)
    rr = np.diff(peaks_in) / fs
    mid = (t[peaks_in][1:] + t[peaks_in][:-1]) / 2
    ax2.bar(mid, rr, width=np.minimum(rr * 0.8, 0.5), color=colour, alpha=0.8)
    for x, y in zip(mid, rr):
        ax2.text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("gap between beats (s)")
    ax2.set_xlabel("time (s)")
    ax2.set_ylim(0, max(rr.max() * 1.3, 1.0))
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_single_beat(t_beat, beat, fs, r_index, path, csv_path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_beat, beat, color="crimson", lw=1.5)
    ax.plot(t_beat[r_index], beat[r_index], "v", color="black", ms=8, label="R-peak")
    # Rough place where a P wave sits in a normal beat (about 0.25 to 0.08 s before the R-peak).
    ax.axvspan(-0.25, -0.08, color="gold", alpha=0.25,
               label="where a P wave would normally be")
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("time relative to the R-peak (s)")
    ax.set_ylabel("ECG (mV, filtered)")
    ax.set_title("One beat from AF (long gap before it): clear bump in the yellow area?", fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    np.savetxt(csv_path, np.column_stack([t_beat, beat]), delimiter=",",
               header="time_s_from_R_peak,ecg_mV_filtered", comments="")


def read_window(name, a, b):
    """Read samples a..b of one record (raw, first lead). Raises if the record has no signal."""
    rec = wfdb.rdrecord(name, pn_dir=DB, sampfrom=a, sampto=b)
    return rec.p_signal[:, CHANNEL], rec.sig_name[CHANNEL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", help="record name, for example 04015 (default: search for one with AF)")
    ap.add_argument("--seconds", type=float, default=10.0, help="strip length in seconds")
    ap.add_argument("--analysis-seconds", type=float, default=300.0,
                    help="how much of each stretch to use for the numbers (default 300 s)")
    ap.add_argument("--outdir", default="afdb_pictures")
    ap.add_argument("--show", action="store_true", help="also open the plots on screen")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.outdir, exist_ok=True)

    records = [args.record] if args.record else wfdb.get_record_list(DB)
    pad_s, margin_s = 2.0, 4.0
    loaded = None
    for name in records:
        try:
            ann = wfdb.rdann(name, "atr", pn_dir=DB)
            hdr = wfdb.rdheader(name, pn_dir=DB)
            fs = hdr.fs
            n_total = hdr.sig_len
            if not n_total:
                print(f"  skipping {name}: no signal file in the database (annotations only)")
                continue
            segs = rhythm_segments(ann, n_total)
            need = int((args.seconds + 2 * margin_s) * fs)
            af = find_segment(segs, "(AFIB", need)
            nm = find_segment(segs, "(N", need)
            if not (af and nm):
                continue
            qrs_all = wfdb.rdann(name, "qrs", pn_dir=DB).sample
            windows = {}
            for label, (start, end) in (("AF", af), ("Normal", nm)):
                a0 = start + int(margin_s * fs)
                a1 = min(end - int(margin_s * fs), a0 + int(args.analysis_seconds * fs))
                pad = int(pad_s * fs)
                raw, lead = read_window(name, a0 - pad, a1 + pad)
                filt = bandpass(raw, fs)[pad:-pad]
                windows[label] = (a0, a1, filt, lead)
            loaded = (name, fs, segs, qrs_all, windows)
            break
        except Exception as e:
            print(f"  skipping {name}: {type(e).__name__}: {e}")
            continue
    if not loaded:
        sys.exit("Could not find a readable record with both a long AF stretch and a long normal stretch.")

    name, fs, segs, qrs_all, windows = loaded
    lead = windows["AF"][3]
    print(f"Using record {name}  (sampling rate {fs} Hz, lead {lead})")
    print("Rhythm labels in this record:", sorted({lab for _, _, lab in segs}))
    print("Beat positions come from the '.qrs' file (not hand-checked), nudged to the nearest peak.")

    n_win = int(args.seconds * fs)
    results, peaks_by, starts = {}, {}, {}
    for label, colour, fname in [("AF", "crimson", "01_AF_strip.png"),
                                 ("Normal", "tab:blue", "02_normal_strip.png")]:
        a0, a1, sig, _ = windows[label]
        q = qrs_all[(qrs_all >= a0) & (qrs_all < a1)] - a0
        peaks = snap_to_peaks(sig, q, fs)
        peaks_by[label] = peaks
        results[label] = rr_stats(peaks, fs)
        off = calmest_window(peaks, n_win, fs) if label == "Normal" else 0
        starts[label] = off
        t = (a0 + off + np.arange(n_win)) / fs
        in_win = peaks[(peaks >= off) & (peaks < off + n_win)] - off
        plot_strip(t, sig[off:off + n_win], in_win, fs,
                   f"Record {name}: {label} rhythm ({args.seconds:.0f} s, lead {lead})",
                   os.path.join(args.outdir, fname), colour)

    # One beat from the AF stretch: pick the beat in the strip with the calmest baseline.
    a0, a1, sig, _ = windows["AF"]
    pre, post = int(0.35 * fs), int(0.55 * fs)
    allp = peaks_by["AF"]
    cand = []
    for i in range(1, len(allp)):
        p = allp[i]
        if p < n_win and p - pre >= 0 and p + post < len(sig):
            cand.append((p, (allp[i] - allp[i - 1]) / fs))
    long_gap = [c for c in cand if c[1] >= 0.45]
    pool = long_gap if long_gap else sorted(cand, key=lambda c: -c[1])[:3]
    best, best_noise = None, None
    for p, _ in pool:
        quiet = sig[p + int(0.25 * fs): p + post]     # between the T wave and the next beat
        noise = float(np.std(np.diff(quiet))) if len(quiet) > 3 else 1e9
        if best is None or noise < best_noise:
            best, best_noise = p, noise
    if best is None:
        sys.exit("No complete beat found in the AF strip. Try a longer --seconds value.")
    beat = sig[best - pre: best + post + 1]
    t_beat = (np.arange(-pre, post + 1)) / fs
    plot_single_beat(t_beat, beat, fs, pre,
                     os.path.join(args.outdir, "03_single_beat_AF.png"),
                     os.path.join(args.outdir, "03_single_beat_AF.csv"))

    print(f"\nNumbers (up to the first {args.analysis_seconds:.0f} s of each stretch, minus a {margin_s:.0f} s margin;")
    print("an AF stretch can be shorter than that, so check the 'beats' row):")
    keys = list(results["AF"].keys())
    print(f"{'':32s}{'AF':>10s}{'Normal':>10s}")
    for k in keys:
        print(f"{k:32s}{results['AF'][k]:10.2f}{results['Normal'][k]:10.2f}")
    print(f"\nPictures saved in: {os.path.abspath(args.outdir)}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
