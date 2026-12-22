# Is the in-lane time wobble of the tone sheet left after the clocks' retime, and is it above noise?
#   python jitter.py <dir> scans...
import json, os, sys
import numpy as np
D = sys.argv[1]
sys.path.insert(0, os.path.join(D, "..", "..", "paper-sound"))
from paper_sound import load_ink, pilot_retime, read_curves_page
P = json.load(open(os.path.join(D, "tone_plan.json"))); plan = P["plan"]
WIN = 16

def track(x, f_lane):
    """phase per window (rad, linear trend removed), and per-window noise phase if x had no tone."""
    t = np.arange(len(x)) / len(x)
    z = (x * np.exp(-2j * np.pi * f_lane * t))[:len(x) // WIN * WIN].reshape(WIN, -1).mean(1)
    ph = np.unwrap(np.angle(z)); i = np.arange(WIN)
    return ph - np.polyval(np.polyfit(i, ph, 1), i), np.abs(z)

for path in sys.argv[2:]:
    raw, sr, n = read_curves_page(load_ink(path))
    timed, _, js, turned, rows = pilot_retime(raw, sr, n)
    if turned:
        raw = -raw[::-1]
    L = len(timed) // len(plan)
    views = {"raw": [raw[k * sr:(k + 1) * sr] for k in range(1, n - 1)],
             "timed": [timed[k * L:(k + 1) * L] for k in range(len(plan))]}
    print(f"{os.path.basename(path)}  lane {sr} rows / {L} samples")
    for f in (1000, 2000):
        line = []
        for name, lanes in views.items():
            silent = [k for k, p in enumerate(plan) if p[0] == 0 and p[2] is None]
            for a in (1.0, 2.0):
                ks = [k for k, p in enumerate(plan) if p[0] == f and p[1] == a and p[2] is None]
                res = [track(lanes[k], f / 2) for k in ks]
                sd = np.median([np.std(r) for r, _ in res])
                amp = np.median([m.mean() for _, m in res])
                nz = np.median([np.abs(track(lanes[k], f / 2)[1]).mean() for k in silent])  # noise |z| per window
                floor = nz / amp / np.sqrt(2)               # phase sd that noise alone would give
                to_s = 1 / (2 * np.pi * f) * 6780
                line.append(f"{name} {a:.0f}px {sd * to_s:4.2f} (noise {floor * to_s:4.2f})")
        print(f"  {f} Hz, samples rms per 1/32 s:  " + "   ".join(line))
