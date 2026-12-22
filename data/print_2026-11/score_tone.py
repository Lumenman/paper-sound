# Read the pendulum test sheet (build_tone.py): how much of each tone came back, how well its
# phase tells time, and what the 4200 Hz tone cost the audio printed beside it.
#   python score_tone.py tone.png [scan.png ...]
import json, os, sys
import numpy as np
import warnings; warnings.filterwarnings("ignore")   # silent lanes correlate as NaN
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "paper-sound"))
from bench import score
from paper_sound import (BASELINE, DECLICK, declick, highpass, load_ink,
                         pilot_retime, read_curves_page)

P = json.load(open(os.path.join(HERE, "tone_plan.json")))
plan, SR = P["plan"], P["row_rate"] // 2
WIN = 16                                    # phase windows per lane, ~1/32 s each
db = lambda r: 10 * np.log10(r * r / (1 - r * r))

def demod(x, cycles):
    """Amplitude (px) and phase per window of a tone of `cycles` per lane."""
    t = np.arange(len(x)) / len(x)
    z = x * np.exp(-2j * np.pi * cycles * t)
    w = z[:len(z) // WIN * WIN].reshape(WIN, -1).mean(1)
    return 2 * np.abs(z.mean()), np.unwrap(np.angle(w))

for path in sys.argv[1:]:
    raw, sr, n = read_curves_page(load_ink(path))
    timed, _, js, turned, rows = pilot_retime(raw, sr, n)
    if turned:
        raw = -raw[::-1]
    lanes = [raw[k * sr:(k + 1) * sr] for k in range(1, n - 1)]   # clocks off both ends
    assert len(lanes) == len(plan), f"{len(lanes)} lanes, plan has {len(plan)}"
    print(f"{os.path.basename(path)}: {sr} rows a lane, {len(js)} clocks, turned={turned}")
    print("  Hz of rows  came back (of printed)       noise px   time sd, samples per 1/32 s   stretch")
    print("                 0.5px  1px   2px                       0.5px  1px   2px             2px")
    for f in sorted({p[0] for p in plan if p[0] and p[2] is None}):
        noise = np.median([demod(lanes[k][:], f / 2)[0] for k, p in enumerate(plan)
                           if p[0] == 0 and p[2] is None])
        back, sd, st = [], [], []
        for a in (0.5, 1.0, 2.0):
            ks = [k for k, p in enumerate(plan) if p[0] == f and p[1] == a and p[2] is None]
            got = [demod(lanes[k], f / 2) for k in ks]
            back.append(np.median([g[0] for g in got]) / a)
            res = []
            for _, ph in got:
                i = np.arange(len(ph)); fit = np.polyval(np.polyfit(i, ph, 1), i)
                res.append(np.std(ph - fit))
                if a == 2.0:
                    st.append((ph[-1] - ph[0]) / (2 * np.pi * f) * SR * WIN / (WIN - 1))
            # phase (rad) -> time: one cycle of f Hz is SR / f audio samples
            sd.append(np.median(res) / (2 * np.pi * f) * SR)
        print(f"  {f:5d}       " + " ".join(f"{b:5.2f}" for b in back) +
              f"      {noise:6.3f}     " + " ".join(f"{s:5.2f}" for s in sd) +
              f"          {np.median(st):+5.1f}")
    # The audio half: seconds 30-60, 5 s plain then the same 5 s with the tone.
    L = sr // rows
    joins = np.arange(1, round(len(timed) / L)) * L
    _, per = score(declick(highpass(timed, BASELINE), joins, DECLICK), L * rows, os.path.join(HERE, "tone.wav"))
    per = db(np.clip(per, -0.9999, 0.9999))
    out = []
    for piece in range(3):
        s0 = 30 + piece * 10
        a, b = np.nanmedian(per[s0:s0 + 5]), np.nanmedian(per[s0 + 5:s0 + 10])
        out.append(f"piece {piece}: plain {a:5.2f}  with tone {b:5.2f} ({b - a:+.2f})")
    print("  audio, dB:  " + "   ".join(out))
