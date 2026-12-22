# Old against new interpolation on the same print (LAB 31): median dB of the
# per-second r, per recording, each half against its own seconds of sinc.wav.
#   python score_sinc.py sinc_A_1.png ... sinc_B_3.png
# A name containing "sinc_B" is the sheet with the new interpolation on the LEFT.
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper-sound"))
from bench import score
from paper_sound import (BASELINE, DECLICK, declick, highpass, load_ink,
                         pilot_retime, read_curves_page)

TRUTH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sinc.wav")
PIECES = (("voice", 0, 10), ("voice002", 10, 20), ("harpsi", 20, 30), ("all", 0, 30))
db = lambda r: 10 * np.log10(r * r / (1 - r * r))

rows_out = []
for path in sys.argv[1:]:
    song, sr, n = read_curves_page(load_ink(path))
    song, n, js, turned, rows = pilot_retime(song, sr, n)
    sr = (sr // rows) * rows
    joins = np.arange(1, round(len(song) / (sr // rows))) * (sr // rows)
    _, lanes = score(declick(highpass(song, BASELINE), joins, DECLICK), sr, TRUTH)
    lanes = np.pad(lanes, (0, max(0, 60 - len(lanes))), constant_values=np.nan)
    new_left = "sinc_B" in os.path.basename(path)
    halves = {"old": lanes[30:60] if new_left else lanes[:30],
              "new": lanes[:30] if new_left else lanes[30:60]}
    line = []
    for _, a, b in PIECES:
        o, w = (np.nanmedian(db(np.clip(halves[k][a:b], -0.9999, 0.9999))) for k in ("old", "new"))
        line.append((o, w))
    rows_out.append(line)
    print(f"{os.path.basename(path):18s} {len(js)} clocks  " + "  ".join(
        f"{name} {o:5.2f}->{w:5.2f} ({w - o:+.2f})" for (name, _, _), (o, w) in zip(PIECES, line)))
if len(rows_out) > 1:
    d = np.array([[w - o for o, w in line] for line in rows_out])
    print("median new-old       " + "  ".join(
        f"{name} {v:+.2f}" for (name, _, _), v in zip(PIECES, np.median(d, 0))))
