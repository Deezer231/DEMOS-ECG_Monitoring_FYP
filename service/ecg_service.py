"""
ecg_service.py - the AF check as a small web service (one file).

Send it ONE 10-second ECG window. It answers "AF" or "not AF" (or "unclear" if it cannot find enough beats).
It uses the same clues and the same model that train_afdb.py measured, so what you measured is what it does.

Set up (once):   pip install fastapi uvicorn numpy scipy wfdb
The model:       train_afdb.py saves it as <its output folder>/model/forest_nohr.npz.
                 Copy that file to  model/forest_nohr.npz  next to this script (or set ECG_MODEL=<path>).

Run the service: python ecg_service.py --serve            then open http://127.0.0.1:8000/docs
Check the plumbing, no server needed:
                 python ecg_service.py --replay afdb_xqrs_9clues/afdb_signals.npz
Ask a running service about window 100 of a saved file (needs the service running in another window):
                 python ecg_service.py --post 100 --npz afdb_xqrs_9clues/afdb_signals.npz

A 30 s spot-check: POST /predict30 takes 30 s (three windows), runs each window on its own and lets them vote.
                 python ecg_service.py --post 100 --windows 3 --npz afdb_xqrs-window_9clues/afdb_signals.npz
What goes in:   JSON {"samples": [2500 numbers], "fs": 250, "mv_per_unit": 1.0}
                samples are the raw ECG, exactly 10 s long, in millivolts. If you send raw ADC counts instead,
                set mv_per_unit to millivolts-per-count. Any fs works: it is resampled to 250 Hz first.
What comes out: verdict, p_af (the forest's vote, 0 to 1; AF at 0.5 or more), rule_says (the one-threshold rule),
                the clues, the heart rate (shown, not used), and the beat times.

For the best match with this service train with --beats xqrs-window. The feature code below is copied from train_afdb.py. --replay proves the copies agree: it recomputes every
clue from the saved beats and compares with afdb_features.csv.
"""
import argparse
import json
import os
import sys
from functools import lru_cache
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 250            # the model was trained at 250 Hz
WINDOW_S = 10       # ... on 10-second windows
MIN_BEATS = 6       # window_features needs at least 5 gaps
MODEL_PATH = os.environ.get("ECG_MODEL") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model", "forest_nohr.npz")


class BadInput(ValueError):
    """The caller sent something we cannot use (becomes HTTP 422)."""


# ---------------------------------------------------------------- copied from train_afdb.py
def bandpass(x, fs, lo=0.5, hi=40.0):
    sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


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


def robust_features(peaks_in_window, fs):
    """Two clues that ignore the odd beats (premature beats), unlike a standard deviation."""
    rr = np.diff(peaks_in_window) / fs
    med = np.median(rr)
    dev = np.abs(rr - med)
    return {"rr_mad_over_median": float(np.median(dev) / med),
            "frac_rr_within_10pct": float(np.mean(dev < 0.10 * med))}


# ---------------------------------------------------------------- the model (numpy only, no pickle)
class Model:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        if self.meta["window_seconds"] != WINDOW_S or self.meta["fs"] != FS:
            raise RuntimeError(f"model was trained on {self.meta['window_seconds']} s windows at "
                               f"{self.meta['fs']} Hz, this service expects {WINDOW_S} s at {FS} Hz")
        self.clues = self.meta["clues"]
        self.threshold_p = self.meta["threshold_p_af"]
        self.rule = self.meta["rule"]
        self.feature, self.threshold = d["feature"], d["threshold"]
        self.left, self.right, self.leaf_p, self.roots = d["left"], d["right"], d["leaf_p"], d["roots"]
        self.check_X, self.check_p = d["check_X"], d["check_p"]

    def forest_p_af(self, x):
        """Average of every tree's AF share at the leaf this window lands in. x: the clues, in self.clues order."""
        x = np.asarray(x, dtype=np.float32)
        node = self.roots.copy()
        while True:
            f = self.feature[node]
            inner = f >= 0
            if not inner.any():
                return float(self.leaf_p[node].mean())
            go_left = x[np.where(inner, f, 0)] <= self.threshold[node]
            node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)

    def selftest(self):
        """The saved file carries sklearn's own answers for a few rows. We must reproduce them."""
        err = max(abs(self.forest_p_af(x) - p) for x, p in zip(self.check_X, self.check_p))
        if err > 1e-9:
            raise RuntimeError(f"model file loads but does not reproduce sklearn (max difference {err:.2e})")
        return err

    def rule_says_af(self, feats):
        above = feats[self.rule["clue"]] > self.rule["threshold"]
        return bool(above if self.rule["af_if_above"] else not above)


@lru_cache(maxsize=1)
def get_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"model file not found: {MODEL_PATH}. Copy train_afdb.py's model/forest_nohr.npz there.")
    m = Model(MODEL_PATH)
    m.selftest()
    return m


# ---------------------------------------------------------------- one window in, one answer out
def prepare(samples, fs_in, mv_per_unit=1.0, prefiltered=False):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1:
        raise BadInput("samples must be a flat list of numbers")
    if fs_in < 100:
        raise BadInput(f"fs {fs_in} Hz is too low for an ECG (need at least 100)")
    want = int(round(fs_in * WINDOW_S))
    if len(x) != want:
        raise BadInput(f"need exactly {want} samples ({WINDOW_S} s at {fs_in} Hz), got {len(x)}")
    if not np.isfinite(x).all():
        raise BadInput("samples contain NaN or infinity")
    x = x * mv_per_unit
    if fs_in != FS:
        g = gcd(FS, int(fs_in))
        x = resample_poly(x, FS // g, int(fs_in) // g)
    return x if prefiltered else bandpass(x, FS)


def beats_in_window(filt):
    """Find the beats in one filtered window with wfdb's xqrs, then snap them like training did."""
    try:
        from wfdb.processing import xqrs_detect
    except ImportError:
        raise RuntimeError("wfdb is not installed: pip install wfdb")
    try:
        idx = xqrs_detect(sig=filt, fs=FS, verbose=False)
    except Exception:                       # too little signal for xqrs to learn from
        idx = []
    return snap_to_peaks(filt, np.asarray(idx, dtype=int), FS)


def answer(peaks, model):
    """The part after beat finding: clues, forest, rule. peaks are sample positions inside the 10 s window."""
    out = {"n_beats": int(len(peaks)), "beats_s": [round(float(p) / FS, 3) for p in peaks]}
    feats = window_features(peaks, FS) if len(peaks) >= MIN_BEATS else None
    if feats is None:
        out.update(verdict="unclear", reason=f"found {len(peaks)} beats, need at least {MIN_BEATS}")
        return out
    feats.update(robust_features(peaks, FS))
    p = model.forest_p_af([feats[c] for c in model.clues])
    out.update(verdict="AF" if p >= model.threshold_p else "not AF", p_af=round(p, 4),
               rule_says="AF" if model.rule_says_af(feats) else "not AF",
               heart_rate_bpm=round(feats["mean_hr_bpm"], 1),
               clues={c: round(float(feats[c]), 4) for c in model.clues})
    return out


def analyse(samples, fs_in=FS, model=None, mv_per_unit=1.0, prefiltered=False):
    model = model or get_model()
    filt = prepare(samples, fs_in, mv_per_unit, prefiltered)
    if filt.std() < 1e-9:
        return {"verdict": "unclear", "reason": "flat line: no signal", "n_beats": 0, "beats_s": []}
    return answer(beats_in_window(filt), model)


N_SPOT = 3          # a 30 s spot-check is three 10 s windows


def vote_verdict(verdicts, vote):
    """AF if at least `vote` windows say AF. 'unclear' windows do not vote, but if they could have tipped it, say unclear."""
    af, unclear = verdicts.count("AF"), verdicts.count("unclear")
    if af >= vote:
        return "AF"
    if af + unclear >= vote:
        return "unclear"
    return "not AF"


def analyse30(samples, fs_in=FS, model=None, mv_per_unit=1.0, vote=2, prefiltered=False):
    """30 s in, split into three 10 s windows, each judged on its own, then a vote."""
    if not 1 <= vote <= N_SPOT:
        raise BadInput(f"vote must be 1 to {N_SPOT}")
    x = np.asarray(samples, dtype=float)
    per = int(round(fs_in * WINDOW_S))
    if x.ndim != 1 or len(x) != per * N_SPOT:
        raise BadInput(f"need exactly {per * N_SPOT} samples ({WINDOW_S * N_SPOT} s at {fs_in} Hz), got {len(x)}")
    model = model or get_model()
    wins = [analyse(x[k * per:(k + 1) * per], fs_in, model, mv_per_unit, prefiltered) for k in range(N_SPOT)]
    verdicts = [w["verdict"] for w in wins]
    keep = ("verdict", "p_af", "rule_says", "heart_rate_bpm", "n_beats", "reason")
    return {"verdict": vote_verdict(verdicts, vote),
            "rule": f"AF if at least {vote} of {N_SPOT} windows say AF",
            "votes": {v: verdicts.count(v) for v in ("AF", "not AF", "unclear")},
            "windows": [{k: w[k] for k in keep if k in w} for w in wins]}


# ---------------------------------------------------------------- the web service
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError:
    FastAPI = None

if FastAPI is not None:
    class Window(BaseModel):
        samples: list[float] = Field(description="the raw ECG, exactly 10 s, in millivolts (see mv_per_unit)")
        fs: int = Field(250, description="samples per second")
        mv_per_unit: float = Field(1.0, description="millivolts per unit of samples; 1.0 if already millivolts")

    class Window30(BaseModel):
        samples: list[float] = Field(description="the raw ECG, exactly 30 s, in millivolts (see mv_per_unit)")
        fs: int = Field(250, description="samples per second")
        mv_per_unit: float = Field(1.0, description="millivolts per unit of samples; 1.0 if already millivolts")
        vote: int = Field(2, ge=1, le=3, description="AF if at least this many of the 3 windows say AF")

    app = FastAPI(title="Dual-Mode ECG: AF check", version="0.2")

    @app.get("/health")
    def health():
        m = get_model()
        return {"status": "ok", "clues": m.clues, "trained_on_patients": len(m.meta["trained_on"]),
                "saved": m.meta["saved"], "beats_at_training": m.meta["beats"]}

    @app.post("/predict")
    def predict(w: Window):
        try:
            return analyse(w.samples, w.fs, get_model(), w.mv_per_unit)
        except BadInput as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.post("/predict30")
    def predict30(w: Window30):
        try:
            return analyse30(w.samples, w.fs, get_model(), w.mv_per_unit, w.vote)
        except BadInput as e:
            raise HTTPException(status_code=422, detail=str(e))
else:
    app = None


# ---------------------------------------------------------------- checking it
def _rates(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp, tn = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 0)).sum())
    n_af, n_non = int((y == 1).sum()), int((y == 0).sum())
    return (f"acc {100 * (tp + tn) / max(1, len(y)):.1f}   AF recall {100 * tp / max(1, n_af):.1f}   "
            f"not-AF specificity {100 * tn / max(1, n_non):.1f}   ({n_af} AF / {n_non} not-AF windows)")


def replay(npz_path):
    global MODEL_PATH
    beside = os.path.join(os.path.dirname(os.path.abspath(npz_path)), "model", "forest_nohr.npz")
    if not os.path.exists(MODEL_PATH) and os.path.exists(beside):     # the model train_afdb.py saved next to the windows
        MODEL_PATH = beside
        get_model.cache_clear()
    m = get_model()
    print(f"Model loaded and reproduces sklearn on its {len(m.check_p)} saved check rows. Clues: {', '.join(m.clues)}")
    d = np.load(npz_path)
    sig, y, rec = d["signals"], d["labels"], d["record"]
    off, idx = d["peak_off"], d["peak_idx"]
    saved = [idx[off[i]:off[i + 1]].astype(int) for i in range(len(y))]

    # 1. do the clues computed here equal the clues train_afdb.py wrote to the CSV?
    csv_path = os.path.join(os.path.dirname(os.path.abspath(npz_path)), "afdb_features.csv")
    if os.path.exists(csv_path):
        import csv
        rows = list(csv.DictReader(open(csv_path)))
        worst = 0.0
        for i, r in enumerate(rows):
            f = window_features(saved[i], FS)
            f.update(robust_features(saved[i], FS))
            worst = max(worst, max(abs(f[c] - float(r[c])) for c in m.clues))
        print(f"\n1. Clues recomputed from the saved beats vs afdb_features.csv ({len(rows)} windows): "
              f"largest difference {worst:.5f} (the CSV is rounded to 4 decimals, so up to 0.00005 is a match)")

    # 2. the model on the patients it never saw, using the saved beats (what train_afdb.py measured)
    held = np.isin(rec, m.meta["not_seen"])
    print(f"\nPatients this model never saw: {' '.join(m.meta['not_seen'])} ({int(held.sum())} windows)")
    pred_saved = np.array([answer(saved[i], m)["verdict"] == "AF" for i in np.flatnonzero(held)]).astype(int)
    print(f"2. With the beats saved during training:\n   {_rates(y[held], pred_saved)}")

    # 3. the same windows through the service path: xqrs on the 10 s window alone
    try:
        import wfdb.processing  # noqa: F401
    except ImportError:
        print("\n3. Skipped: wfdb is not installed here (pip install wfdb), so beats cannot be found per window.")
        return
    exact = m.meta["beats"] == "xqrs-window"
    n = int(held.sum())
    verdicts = {}
    print("3. Through the service path (each 10 s window on its own, beats found by xqrs on that window):")
    for label, pre in (("a. saved windows filtered AGAIN (they were already filtered when saved)", False),
                       ("b. saved windows used as they are, no second filter" +
                        ("  <- exactly what the service does with this model" if exact else ""), True)):
        same = near = unclear = 0
        pred_svc = []
        verdicts[pre] = {}
        for i in np.flatnonzero(held):
            out = analyse(sig[i], FS, m, prefiltered=pre)
            verdicts[pre][i] = out["verdict"]
            same += out["n_beats"] == len(saved[i])
            near += abs(out["n_beats"] - len(saved[i])) <= 1
            unclear += out["verdict"] == "unclear"
            pred_svc.append(int(out["verdict"] == "AF"))
        print(f"   {label}\n   {_rates(y[held], pred_svc)}")
        print(f"   beat count equals the training one in {100 * same / n:.0f}% of windows, within one beat in "
              f"{100 * near / n:.0f}%; {unclear} came back 'unclear'")
    # 4. a 30 s spot-check is three windows in a row: does a vote help?
    v, t0 = verdicts[True], d["start_s"]
    groups = []
    for r in m.meta["not_seen"]:
        ii = np.flatnonzero(rec == r)
        k = 0
        while k + N_SPOT <= len(ii):
            g = ii[k:k + N_SPOT]
            if len(set(y[g])) == 1 and np.allclose(np.diff(t0[g]), WINDOW_S, atol=0.01):
                groups.append((int(y[g[0]]), [v[i] for i in g]))
                k += N_SPOT
            else:
                k += 1
    if groups:
        yg = [g[0] for g in groups]
        print(f"4. A 30 s spot-check = three windows in a row. {len(groups)} groups of three adjacent windows "
              f"({sum(yg)} AF / {len(yg) - sum(yg)} not-AF), service path, 'unclear' counted as not AF:")
        one = np.array([[x == "AF" for x in g[1]] for g in groups]).astype(int)
        print(f"   one window at a time    {_rates(np.repeat(yg, N_SPOT), one.ravel())}")
        for need in (2, 3):
            pg = [int(vote_verdict(g[1], need) == "AF") for g in groups]
            print(f"   AF if {need} of 3 agree      {_rates(yg, pg)}")
    if not exact:
        print("   (this model was trained on beats found stretch by stretch; --beats xqrs-window in train_afdb.py "
              "trains on what the service sees)")


def post_window(npz_path, i, windows=1, vote=2, base="http://127.0.0.1:8000"):
    import urllib.request
    d = np.load(npz_path)
    if windows == 1:
        url, body = base + "/predict", {"samples": [float(v) for v in d["signals"][i]], "fs": FS}
    else:       # three saved windows glued together; each is judged on its own, so a join between them does not matter
        url = base + "/predict30"
        body = {"samples": [float(v) for v in np.concatenate(d["signals"][i:i + N_SPOT])], "fs": FS, "vote": vote}
    body = json.dumps(body).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print(json.dumps(json.loads(r.read()), indent=2))
    labs = ", ".join("AF" if d["labels"][j] else "not AF" for j in range(i, i + max(windows, 1)))
    print(f"(the doctors' label for window{'s' if windows > 1 else ''} {i}{'-' + str(i + windows - 1) if windows > 1 else ''} "
          f"of {d['record'][i]}: {labs})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="run the web service on http://127.0.0.1:8000")
    ap.add_argument("--replay", metavar="NPZ", help="check the model and feature code against a saved afdb_signals.npz")
    ap.add_argument("--post", type=int, metavar="N", help="send window N of --npz to the running service")
    ap.add_argument("--npz", default="afdb_signals.npz")
    ap.add_argument("--windows", type=int, choices=[1, 3], default=1, help="with --post: 3 sends windows N..N+2 as a 30 s spot-check")
    ap.add_argument("--vote", type=int, choices=[1, 2, 3], default=2, help="with --windows 3: AF if this many of 3 say AF")
    a = ap.parse_args()
    if a.replay:
        replay(a.replay)
    elif a.post is not None:
        post_window(a.npz, a.post, a.windows, a.vote)
    elif a.serve:
        if app is None:
            sys.exit("FastAPI is not installed: pip install fastapi uvicorn")
        get_model()                         # fail now, not on the first request
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
