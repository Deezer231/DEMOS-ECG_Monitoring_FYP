"""
Smoke test for the built container. Waits for /health, then sends one synthetic 10 s window to /predict.
GitHub Actions runs it (standard library only):   python service/smoke_test.py http://localhost:8000
It checks that the model loads and that a window can go all the way through, not that the answer is right.
"""
import json
import sys
import time
import urllib.error
import urllib.request

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


for _ in range(45):                                    # up to 90 s for the container to start
    try:
        health = call("/health")
        break
    except (urllib.error.URLError, ConnectionError, OSError):
        time.sleep(2)
else:
    sys.exit("The service did not come up within 90 s (is model/forest_nohr.npz in service/model/?)")
print("health:", health)

fs = 250
x = [0.0] * (fs * 10)
for beat in range(1, 12):                              # a narrow bump every 0.8 s: ECG-like enough to run xqrs on
    centre = int(beat * 0.8 * fs)
    for k in range(-6, 7):
        if 0 <= centre + k < len(x):
            x[centre + k] += 2.718281828 ** (-((k / 2.5) ** 2))
out = call("/predict", {"samples": x, "fs": fs})
print("predict:", out["verdict"], "| beats found:", out["n_beats"])
if out["verdict"] not in ("AF", "not AF", "unclear"):
    sys.exit(f"unexpected answer: {out}")
print("smoke test passed")
