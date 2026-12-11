"""
One picture: a normal rhythm next to atrial fibrillation (AF), from real data.

Run:   python make_normal_vs_af.py
Other: python make_normal_vs_af.py --record 04015 --seconds 10 --out normal_vs_AF.png

Data: MIT-BIH Atrial Fibrillation Database (afdb), streamed from PhysioNet, lead ECG1.
Both strips come from the SAME person. The labels are the doctors' rhythm labels:
"(N" (a rhythm that is not AF; the calmest 10 s of it is shown) and "(AFIB".
The signal is filtered (0.5-40 Hz). R-peak positions come from the database's .qrs file
(not hand-checked) and are placed consistently on the QRS.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import wfdb

DB = "afdb"
CH = 0
MARGIN_S, PAD_S = 4.0, 2.0
BLUE, RED = "#1f77b4", "#d6204b"


def bandpass(x, fs, lo=0.5, hi=40.0):
    sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def segments(ann, n):
    marks = [(int(s), (a or "").strip("\x00").strip())
             for s, sym, a in zip(ann.sample, ann.symbol, ann.aux_note) if sym == "+"]
    return [(st, marks[i + 1][0] if i + 1 < len(marks) else int(n), lab)
            for i, (st, lab) in enumerate(marks)]


def first_segment(segs, label, min_len):
    for st, en, lab in segs:
        if lab == label and en - st >= min_len:
            return st, en
    return None


def snap(sig, peaks, fs, half=0.05):
    if len(peaks) == 0:
        return np.array([], dtype=int)
    base, w = np.median(sig), int(half * fs)
    spans = [(max(0, p - w), min(len(sig), p + w + 1)) for p in peaks]
    signs = [np.sign((sig[a:b] - base)[np.argmax(np.abs(sig[a:b] - base))]) for a, b in spans]
    pol = 1.0 if np.sum(signs) >= 0 else -1.0
    return np.array(sorted({a + int(np.argmax(pol * (sig[a:b] - base))) for a, b in spans}), dtype=int)


def calmest(peaks, n_win, fs):
    best, score = 0, None
    for s in range(0, max(1, int(peaks.max()) - n_win), int(fs)):
        p = peaks[(peaks >= s) & (peaks < s + n_win)]
        if len(p) < 6:
            continue
        rr = np.diff(p) / fs
        sc = float(np.sqrt(np.mean(np.diff(rr) ** 2)) / rr.mean())
        if score is None or sc < score:
            best, score = s, sc
    return best


def read(record, a0, a1, fs):
    pad = int(PAD_S * fs)
    rec = wfdb.rdrecord(record, pn_dir=DB, sampfrom=max(0, a0 - pad), sampto=a1 + pad)
    lo = a0 - max(0, a0 - pad)
    return bandpass(rec.p_signal[:, CH], fs)[lo:lo + (a1 - a0)]


def panel(ax_ecg, ax_gap, t0, sig, peaks, fs, colour, title, blurb):
    n = len(sig)
    t = t0 + np.arange(n) / fs
    ax_ecg.plot(t, sig, color=colour, lw=1.3)
    ax_ecg.plot(t[peaks], sig[peaks], "v", color="black", ms=6)
    ax_ecg.set_title(title, fontsize=16, fontweight="bold", color=colour, pad=38)
    ax_ecg.text(0.5, 1.03, blurb, transform=ax_ecg.transAxes, ha="center", va="bottom", fontsize=12.5)
    ax_ecg.set_ylabel("ECG (mV)", fontsize=12)
    ax_ecg.grid(alpha=0.25)
    ax_ecg.tick_params(labelsize=11)
    rr = np.diff(peaks) / fs
    mid = (t[peaks][1:] + t[peaks][:-1]) / 2
    ax_gap.bar(mid, rr, width=np.minimum(rr * 0.75, 0.45), color=colour, alpha=0.85)
    if len(rr) <= 14:
        for x, y in zip(mid, rr):
            ax_gap.text(x, y + 0.02, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
    ax_gap.set_ylim(0, 1.15)
    ax_gap.set_xlim(t[0], t[-1])
    ax_ecg.set_xlim(t[0], t[-1])
    ax_gap.set_ylabel("gap between\nbeats (s)", fontsize=12)
    ax_gap.set_xlabel("time in the recording (s)", fontsize=12)
    ax_gap.grid(alpha=0.25)
    ax_gap.tick_params(labelsize=11)


def save(fig, path):
    try:
        fig.savefig(path, dpi=200)
        return path
    except OSError as e:
        base, ext = os.path.splitext(path)
        for i in range(1, 20):
            alt = f"{base}_new{i}{ext}"
            try:
                fig.savefig(alt, dpi=200)
                print(f"(could not write {os.path.basename(path)}: {e}. Saved as {os.path.basename(alt)}.)")
                return alt
            except OSError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="04015")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default="normal_vs_AF.png")
    args = ap.parse_args()

    hdr = wfdb.rdheader(args.record, pn_dir=DB)
    fs = hdr.fs
    if not hdr.sig_len:
        sys.exit(f"Record {args.record} has no signal. Try 04015.")
    ann = wfdb.rdann(args.record, "atr", pn_dir=DB)
    qrs = wfdb.rdann(args.record, "qrs", pn_dir=DB).sample
    segs = segments(ann, hdr.sig_len)
    n_win = int(args.seconds * fs)
    need = n_win + int(2 * MARGIN_S * fs)
    af, nm = first_segment(segs, "(AFIB", need), first_segment(segs, "(N", need)
    if not (af and nm):
        sys.exit("Could not find long enough AF and non-AF stretches in this record.")

    # AF: the first 10 s after a margin
    a0 = af[0] + int(MARGIN_S * fs)
    sig_af = read(args.record, a0, a0 + n_win, fs)
    pk_af = snap(sig_af, qrs[(qrs >= a0) & (qrs < a0 + n_win)] - a0, fs)

    # Non-AF: the calmest 10 s within the first 5 minutes of the stretch
    b0 = nm[0] + int(MARGIN_S * fs)
    b1 = min(nm[1] - int(MARGIN_S * fs), b0 + int(300 * fs))
    sig_big = read(args.record, b0, b1, fs)
    pk_big = snap(sig_big, qrs[(qrs >= b0) & (qrs < b1)] - b0, fs)
    off = calmest(pk_big, n_win, fs)
    sig_nm = sig_big[off:off + n_win]
    pk_nm = pk_big[(pk_big >= off) & (pk_big < off + n_win)] - off

    def blurb(pk, label):
        rr = np.diff(pk) / fs
        return (f"{label}: {60 / rr.mean():.0f} beats/min, gaps from {rr.min():.2f} to {rr.max():.2f} s")

    fig, axes = plt.subplots(2, 2, figsize=(15, 7.8), gridspec_kw={"height_ratios": [3, 1.3]})
    ylim = (min(sig_af.min(), sig_nm.min()) * 1.1, max(sig_af.max(), sig_nm.max()) * 1.1)
    panel(axes[0, 0], axes[1, 0], (b0 + off) / fs, sig_nm, pk_nm, fs, BLUE,
          'Non-AF rhythm (labelled "N")', blurb(pk_nm, "Even gaps between beats"))
    panel(axes[0, 1], axes[1, 1], a0 / fs, sig_af, pk_af, fs, RED,
          'AF rhythm (labelled "AFIB")', blurb(pk_af, "Uneven gaps between beats"))
    axes[0, 0].set_ylim(*ylim)
    axes[0, 1].set_ylim(*ylim)
    fig.suptitle(f"Same patient, two rhythms. Triangles mark each heartbeat (at the downward spike of the QRS). "
                 f"(MIT-BIH Atrial Fibrillation Database, record {args.record}, doctors' labels)",
                 fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = save(fig, args.out)
    plt.close(fig)
    print(f"Saved: {os.path.abspath(path) if path else 'FAILED'}")


if __name__ == "__main__":
    main()
