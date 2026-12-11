"""
Pull one AF episode (and some non-AF stretches) out of the MIT-BIH Atrial Fibrillation
Database, and turn them into files you can reuse.

Run:   python extract_af_episode.py
Other: python extract_af_episode.py --record 04015 --window-seconds 10 --outdir af_episode

What you get in the output folder
  04_AF_episode_overview.png   the whole AF episode with R-peaks and the gaps between beats
  05_beat_overlay.png          many beats lined up on the R-peak: AF versus non-AF
  af_episode.csv               the AF episode: time, filtered ECG, raw ECG, label
  af_episode_beats.csv         R-peak times and the gap before each beat
  windows_features.csv         one row per window: label + simple features (for a decision tree)
  windows_signals.npz          the same windows as raw signal arrays (for a neural network later)

Notes
  * Labels come from the doctors' rhythm annotations. "(AFIB" = atrial fibrillation.
    "(N" in this database means ALL OTHER rhythms, not only normal sinus rhythm.
  * R-peak positions come from the ".qrs" file, which is not hand-checked.
    Each is nudged to the same point of the QRS so the gaps are measured consistently.
  * Windows overlap only if you ask for it (--step-seconds smaller than --window-seconds).
    Overlapping windows from the same patient must stay on the SAME side of any train/test split.
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import wfdb

DB = "afdb"
CHANNEL = 0
MARGIN_S = 4.0    # stay this far from a rhythm label change
PAD_S = 2.0       # extra signal read each side so the filter has no edge effects


def bandpass(x, fs, lo=0.5, hi=40.0):
    sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def rhythm_segments(ann, n_samples):
    marks = [(int(s), (a or "").strip("\x00").strip())
             for s, sym, a in zip(ann.sample, ann.symbol, ann.aux_note) if sym == "+"]
    segs = []
    for i, (start, label) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else int(n_samples)
        segs.append((start, end, label))
    return segs


def snap_to_peaks(sig, peaks, fs, half_window_s=0.05):
    """Put every beat marker on the same part of the QRS (the dominant direction)."""
    if len(peaks) == 0:
        return np.array([], dtype=int)
    base = np.median(sig)
    w = int(half_window_s * fs)
    spans = [(max(0, p - w), min(len(sig), p + w + 1)) for p in peaks]
    signs = []
    for lo, hi in spans:
        seg = sig[lo:hi] - base
        signs.append(np.sign(seg[np.argmax(np.abs(seg))]))
    polarity = 1.0 if np.sum(signs) >= 0 else -1.0
    out = [lo + int(np.argmax(polarity * (sig[lo:hi] - base))) for lo, hi in spans]
    return np.array(sorted(set(out)), dtype=int)


def window_features(peaks_in_window, fs):
    rr = np.diff(peaks_in_window) / fs
    if len(rr) < 5:
        return None
    d = np.diff(rr)
    return {
        "n_beats": len(peaks_in_window),
        "mean_hr_bpm": 60.0 / rr.mean(),
        "rr_mean_s": rr.mean(),
        "rr_std_over_mean": rr.std() / rr.mean(),
        "rmssd_over_mean": float(np.sqrt(np.mean(d ** 2)) / rr.mean()),
        "rr_range_s": float(rr.max() - rr.min()),
        "frac_gaps_change_over_50ms": float(np.mean(np.abs(d) > 0.05)),
    }


def read_stretch(record, a0, a1, fs):
    """Filtered and raw signal for samples a0..a1 (first lead). Raises if no signal exists."""
    pad = int(PAD_S * fs)
    rec = wfdb.rdrecord(record, pn_dir=DB, sampfrom=max(0, a0 - pad), sampto=a1 + pad)
    raw = rec.p_signal[:, CHANNEL]
    lead = rec.sig_name[CHANNEL]
    lo_pad = a0 - max(0, a0 - pad)
    filt = bandpass(raw, fs)
    return filt[lo_pad:lo_pad + (a1 - a0)], raw[lo_pad:lo_pad + (a1 - a0)], lead


def collect(record, segs, qrs_all, fs, wanted, win_s, step_s, max_windows, max_stretch_s):
    """Cut windows of one rhythm label out of the record. Returns windows plus the first stretch."""
    n_win, n_step = int(win_s * fs), int(step_s * fs)
    windows, first = [], None
    for start, end, lab in segs:
        if lab != wanted or len(windows) >= max_windows:
            continue
        a0 = start + int(MARGIN_S * fs)
        a1 = min(end - int(MARGIN_S * fs), a0 + int(max_stretch_s * fs))
        if a1 - a0 < n_win:
            continue
        filt, raw, lead = read_stretch(record, a0, a1, fs)
        peaks = snap_to_peaks(filt, qrs_all[(qrs_all >= a0) & (qrs_all < a1)] - a0, fs)
        if first is None:
            first = dict(a0=a0, a1=a1, filt=filt, raw=raw, peaks=peaks, lead=lead)
        for s in range(0, len(filt) - n_win + 1, n_step):
            if len(windows) >= max_windows:
                break
            p = peaks[(peaks >= s) & (peaks < s + n_win)] - s
            feats = window_features(p, fs)
            if feats is None:
                continue
            windows.append(dict(label=lab, start_s=(a0 + s) / fs, end_s=(a0 + s + n_win) / fs,
                                signal=filt[s:s + n_win].astype(np.float32), **feats))
    return windows, first


def plot_overview(ep, fs, path, max_s=60.0):
    n = int(min(len(ep["filt"]), max_s * fs))
    t = (ep["a0"] + np.arange(n)) / fs
    pk = ep["peaks"][ep["peaks"] < n]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.4]})
    a1.plot(t, ep["filt"][:n], color="crimson", lw=0.8)
    a1.plot(t[pk], ep["filt"][pk], "v", color="black", ms=4)
    a1.set_ylabel("ECG (mV, filtered)")
    a1.set_title(f"AF episode, first {n / fs:.0f} s (doctors' label: AFIB). Triangles = R-peaks")
    a1.grid(alpha=0.3)
    rr = np.diff(pk) / fs
    a2.plot(t[pk][1:], rr, "o-", color="crimson", ms=3, lw=1)
    a2.set_ylabel("gap between beats (s)")
    a2.set_xlabel("time in the recording (s)")
    a2.set_ylim(0, max(1.0, rr.max() * 1.2) if len(rr) else 1.0)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def beat_stack(st, fs, min_gap_s, pre_s=0.30, post_s=0.50, max_beats=40):
    pre, post = int(pre_s * fs), int(post_s * fs)
    pk, sig = st["peaks"], st["filt"]
    beats = []
    for i in range(1, len(pk)):
        p = pk[i]
        if (pk[i] - pk[i - 1]) / fs >= min_gap_s and p - pre >= 0 and p + post < len(sig):
            b = sig[p - pre:p + post + 1]
            beats.append(b - np.median(b))
        if len(beats) >= max_beats:
            break
    return np.array(beats), np.arange(-pre, post + 1) / fs


def plot_overlay(af, nm, fs, path, min_gap_s):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, st, name, col in [(axes[0], af, "AF (doctors' label)", "crimson"),
                              (axes[1], nm, "other rhythm '(N' (doctors' label)", "tab:blue")]:
        stack, t = beat_stack(st, fs, min_gap_s)
        for b in stack:
            ax.plot(t, b, color=col, alpha=0.25, lw=0.8)
        if len(stack):
            ax.plot(t, np.median(stack, axis=0), color="black", lw=2, label="median beat")
            ax.legend(loc="upper right")
        ax.axvspan(-0.25, -0.08, color="gold", alpha=0.2)
        ax.set_title(f"{name}: {len(stack)} beats lined up on the R-peak")
        ax.set_xlabel("time relative to the R-peak (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ECG (mV, filtered, centred)")
    fig.suptitle(f"Yellow = where a P wave would normally be. Only beats with at least {min_gap_s:.2f} s "
                 f"since the previous beat are used.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="04015", help="afdb record name (default 04015)")
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--step-seconds", type=float, default=None,
                    help="gap between window starts (default = window length, so no overlap)")
    ap.add_argument("--max-windows", type=int, default=60, help="windows kept per label")
    ap.add_argument("--max-stretch-seconds", type=float, default=300.0,
                    help="most signal read from any single stretch")
    ap.add_argument("--min-gap", type=float, default=0.40,
                    help="overlay only beats this many seconds after the previous beat")
    ap.add_argument("--outdir", default="af_episode")
    args = ap.parse_args()
    matplotlib.use("Agg")
    os.makedirs(args.outdir, exist_ok=True)
    step = args.step_seconds or args.window_seconds

    name = args.record
    hdr = wfdb.rdheader(name, pn_dir=DB)
    fs = hdr.fs
    if not hdr.sig_len:
        sys.exit(f"Record {name} has no signal in the database (annotations only). Try another, e.g. 04015.")
    ann = wfdb.rdann(name, "atr", pn_dir=DB)
    qrs_all = wfdb.rdann(name, "qrs", pn_dir=DB).sample
    segs = rhythm_segments(ann, hdr.sig_len)
    print(f"Record {name}, {fs} Hz. Rhythm stretches (label, minutes):")
    for s, e, lab in segs:
        print(f"   {lab:8s} {(e - s) / fs / 60:6.1f} min   (starts at {s / fs:8.1f} s)")

    af_w, af = collect(name, segs, qrs_all, fs, "(AFIB", args.window_seconds, step,
                       args.max_windows, args.max_stretch_seconds)
    nm_w, nm = collect(name, segs, qrs_all, fs, "(N", args.window_seconds, step,
                       args.max_windows, args.max_stretch_seconds)
    if af is None or nm is None:
        sys.exit("Need at least one AFIB and one (N stretch long enough for a window. "
                 "Try a shorter --window-seconds.")

    print(f"\nAF episode: {len(af['filt']) / fs:.0f} s used, {len(af['peaks'])} beats, lead {af['lead']}")

    # --- the AF episode as files
    out = args.outdir
    with open(os.path.join(out, "af_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "ecg_filtered_mV", "ecg_raw_mV", "label"])
        for i in range(len(af["filt"])):
            w.writerow([f"{(af['a0'] + i) / fs:.3f}", f"{af['filt'][i]:.5f}", f"{af['raw'][i]:.5f}", "AFIB"])
    with open(os.path.join(out, "af_episode_beats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r_peak_time_s", "gap_since_previous_beat_s"])
        pk = af["peaks"]
        for i, p in enumerate(pk):
            gap = "" if i == 0 else f"{(p - pk[i - 1]) / fs:.3f}"
            w.writerow([f"{(af['a0'] + p) / fs:.3f}", gap])

    # --- windows
    allw = af_w + nm_w
    cols = ["record", "label", "start_s", "end_s", "n_beats", "mean_hr_bpm", "rr_mean_s",
            "rr_std_over_mean", "rmssd_over_mean", "rr_range_s", "frac_gaps_change_over_50ms"]
    with open(os.path.join(out, "windows_features.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in allw:
            w.writerow([name] + [r[c] if isinstance(r[c], str) else (str(int(r[c])) if c == "n_beats" else f"{r[c]:.4f}")
                                 for c in cols[1:]])
    np.savez_compressed(os.path.join(out, "windows_signals.npz"),
                        signals=np.stack([r["signal"] for r in allw]),
                        labels=np.array([r["label"] for r in allw]),
                        start_s=np.array([r["start_s"] for r in allw]),
                        record=np.array([name] * len(allw)), fs=fs)

    # --- pictures
    plot_overview(af, fs, os.path.join(out, "04_AF_episode_overview.png"))
    plot_overlay(af, nm, fs, os.path.join(out, "05_beat_overlay.png"), args.min_gap)

    print(f"\nWindows of {args.window_seconds:.0f} s (step {step:.0f} s): "
          f"{len(af_w)} AF, {len(nm_w)} (N")
    print("Median of each feature per label (windows, not beats):")
    print(f"   {'feature':30s}{'AFIB':>10s}{'(N':>10s}")
    for c in cols[4:]:
        a = np.median([r[c] for r in af_w]) if af_w else float("nan")
        b = np.median([r[c] for r in nm_w]) if nm_w else float("nan")
        print(f"   {c:30s}{a:10.3f}{b:10.3f}")
    print(f"\nFiles saved in: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
