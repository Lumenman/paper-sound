#!/usr/bin/env python3
"""Compare clock corrections on exactly the same pixels of real scans.

Usage: python diagnose_timing.py SCAN... TRUTH.wav [ROWS]
One row and two are read off the clocks. ROWS is needed for a sheet printed with
three or four rows a sample, or with two and damaged clocks.
"""
import sys

import numpy as np

from bench import score
from paper_sound import (BASELINE, DECLICK, declick, highpass, load_ink,
                         pilot_retime, pilot_timebase, read_curves_page, retime,
                         thin)


def db(r):
    return 10 * np.log10(r * r / max(1 - r * r, 1e-30))


def main(paths):
    if len(paths) < 2:
        raise SystemExit("usage: diagnose_timing.py SCAN... TRUTH.wav [ROWS]")
    rows_arg = None
    if paths[-1].isdigit():
        rows_arg = int(paths.pop())
    *scans, truth = paths
    for path in scans:
        raw, sr, n = read_curves_page(load_ink(path))
        timed, _, js, turned, rows = pilot_retime(raw, sr, n, rows=rows_arg)
        if turned:
            raw = -raw[::-1]
        variants = [("two clocks", timed)]
        # All variants use both outer lanes as clocks and remove both, so only
        # the time correction differs. This is unlike --no-pilot, which plays
        # the clock lanes as audio and therefore needs a different reference.
        plain = raw[sr:-sr]
        variants.append(("no correction", thin(plain, sr, rows)))
        ends = [pilot_timebase(raw[k * sr:(k + 1) * sr], rows=rows_arg)
                for k in (0, n - 1)]
        for label, got in zip(("left only", "right only"), ends):
            if got is not None:
                j = got[0]
                corrected = retime(raw, sr, j)[sr:-sr]
                variants.append((label, thin(corrected, sr, rows)))
        results = []
        for label, song in variants:
            lane = sr // rows
            rate = lane * rows
            joins = np.arange(1, round(len(song) / lane)) * lane
            song = declick(highpass(song, BASELINE), joins, DECLICK)
            r, per_lane = score(song, rate, truth)
            results.append((label, r, np.nanmedian(per_lane)))
        print(f"{path}: rows={rows}, turned={turned}")
        if len(js) == 2:
            t = np.arange(sr)
            difference = js[0] - js[1]
            lean = np.polyval(np.polyfit(t, difference, 1), t)
            print(f"  clock disagreement: lean={np.ptp(lean):.2f} samples, "
                  f"nonlinear rms={np.std(difference - lean):.2f}")
        for label, r, med in results:
            print(f"  {label:14s} r={r:.4f}  {db(r):7.2f} dB  "
                  f"lane median={med:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
