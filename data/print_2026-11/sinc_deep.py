# Deeper look at the sinc sheets: per-second paired diffs, per-band SNR by half, breaks in the stroke
# (a dash on the laser, LAB 30.1: rows of a lane with no ink above ink_level, counted as gap starts).
#   python sinc_deep.py <dir> scans...
import os, sys
import numpy as np
from scipy.signal import coherence
D = sys.argv[1]
sys.path.insert(0, os.path.join(D, "..", "..", "paper-sound"))
from paper_sound import (BASELINE, DECLICK, declick, highpass, load_ink, pilot_retime,
                         read_curves_page, align, read_wav, to_rate, trim_paper)
from read_tracks import find_tracks, ink_level

TRUTH = os.path.join(D, "sinc.wav")
db = lambda r: 10 * np.log10(r * r / (1 - r * r))
BANDS = ((100, 1000), (1000, 2000), (2000, 2700), (2700, 3300))

def gaps(ink, turned, new_left):
    """Breaks in the stroke per 1000 rows, old half and new half, on the reader's own lanes."""
    ink = trim_paper(ink)
    lanes = find_tracks(ink)
    lvl = ink_level(ink, float(np.median(ink[::16, ::16])))
    body = ink[50:-50]
    br = []
    for a, b in lanes[1:-1]:                      # clocks off
        gap = body[:, a:b].max(1) < lvl
        br.append(np.count_nonzero(np.diff(gap.astype(int)) == 1) / len(gap) * 1000)
    h = len(br) // 2
    left, right = np.mean(br[:h]), np.mean(br[h:])
    if turned:
        left, right = right, left
    old, new = (right, left) if new_left else (left, right)
    return len(lanes), old, new

ref, rate = read_wav(TRUTH)
out = []
for path in sys.argv[2:]:
    ink = load_ink(path)
    song, sr, n = read_curves_page(ink)
    song, n, js, turned, rows = pilot_retime(song, sr, n)
    sr = (sr // rows) * rows
    joins = np.arange(1, round(len(song) / (sr // rows))) * (sr // rows)
    song = declick(highpass(song, BASELINE), joins, DECLICK)
    _, a, b = align(highpass(song, BASELINE), highpass(to_rate(ref, rate, sr), BASELINE), 8)
    sec = [np.corrcoef(a[i:i + sr], b[i:i + sr])[0, 1] for i in range(0, len(b) - sr + 1, sr)]
    sec = db(np.clip(np.array(sec + [np.nan] * (60 - len(sec)))[:60], -0.9999, 0.9999))
    new_left = "sinc_B" in os.path.basename(path)
    o, w = (sec[30:60], sec[:30]) if new_left else (sec[:30], sec[30:60])
    snr = {}
    for k, (i0, i1) in (("new", (0, 30)) if new_left else ("old", (0, 30)),
                        ("old", (30, 60)) if new_left else ("new", (30, 60))):
        x, y = a[i0 * sr:min(i1 * sr, len(a))], b[i0 * sr:min(i1 * sr, len(b))]
        f, c = coherence(x, y, sr, nperseg=1024)
        snr[k] = [10 * np.log10(np.mean(c[(f >= lo) & (f < hi)] / (1 - c[(f >= lo) & (f < hi)])))
                  for lo, hi in BANDS]
    nl, go, gn = gaps(ink, turned, new_left)
    out.append((os.path.basename(path), w - o, snr, go, gn))
    print(f"{os.path.basename(path):20s} turned={turned} lanes={nl}  per-sec new-old: median {np.nanmedian(w - o):+.2f}"
          f"  breaks/1000 rows old {go:.2f} new {gn:.2f}")
    print("   band SNR dB  " + "  ".join(f"{lo}-{hi}: {so:5.1f}->{sn:5.1f} ({sn - so:+.1f})"
                                       for (lo, hi), so, sn in zip(BANDS, snr["old"], snr["new"])))

if len(out) > 1:
    A = np.concatenate([d for nme, d, *_ in out if "sinc_A" in nme])
    B = np.concatenate([d for nme, d, *_ in out if "sinc_B" in nme])
    rng = np.random.default_rng(0)
    # sheet-balanced: mean over A seconds and over B seconds, averaged -> the place on the sheet cancels
    est = lambda A, B: (np.nanmean(A) + np.nanmean(B)) / 2
    boot = [est(rng.choice(A, len(A)), rng.choice(B, len(B))) for _ in range(4000)]
    print(f"sheet-balanced mean new-old {est(A, B):+.2f} dB, 95% {np.percentile(boot, 2.5):+.2f}..{np.percentile(boot, 97.5):+.2f}"
          f"  (place on sheet, new right minus new left: {np.nanmean(A) - np.nanmean(B):+.2f})")
    for i, (lo, hi) in enumerate(BANDS):
        d = [s["new"][i] - s["old"][i] for _, _, s, _, _ in out]
        print(f"   band {lo}-{hi}: median SNR change {np.median(d):+.2f} dB, old SNR {np.median([s['old'][i] for _, _, s, _, _ in out]):.1f}")
    A = [(o[3], o[4]) for o in out if "sinc_A" in o[0]]; B = [(o[3], o[4]) for o in out if "sinc_B" in o[0]]
    old = (np.mean([a for a, _ in A]) + np.mean([a for a, _ in B])) / 2
    new = (np.mean([b for _, b in A]) + np.mean([b for _, b in B])) / 2
    print(f"breaks per 1000 rows, sheet-balanced: old {old:.2f}  new {new:.2f}")
