# Sheets for LAB 31: the old row interpolation (np.interp) against the new one
# (upsample_rows) on ONE print, so the printer and the paper cancel out.
# sinc.wav = seconds 0-30 of l100_rows2.wav (the prep.bat block) twice.
#   sinc_A.png: seconds 0-30 old, 30-60 new;  sinc_B.png: the other way round.
#   python build_sinc.py      (from data/sinc_2026-10, with the sinc-rows branch checked out)
import os, sys, wave
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper-sound"))
import paper_sound as ps

SR = 6780
w = wave.open("../laser100_2026-10/l100_rows2.wav")
assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
x = np.frombuffer(w.readframes(w.getnframes()), np.int16)[:30 * SR]
w = wave.open("sinc.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(np.concatenate([x, x]).tobytes()); w.close()

new = ps.upsample_rows
old = lambda s, rows: np.interp(np.arange(len(s) * rows) / rows, np.arange(len(s)), s)
for name, up in (("old", old), ("new", new)):
    ps.upsample_rows = up
    sys.argv = ["paper_sound.py", "print", "sinc.wav", "--rows", "2", "-o", f"_{name}.png"]
    ps.main()
o = np.asarray(Image.open("_old.png")); n = np.asarray(Image.open("_new.png"))
assert o.shape == n.shape
# Cut in the white gap between the two halves' lanes: lanes 0..60 are the left
# clock and seconds 0-30, so the gap nearest the middle of the ink is the join.
white = np.flatnonzero((o.min(0) == 255) & (n.min(0) == 255))
ink = np.flatnonzero(o.min(0) < 255)
cut = white[np.argmin(np.abs(white - (ink[0] + ink[-1]) / 2))]
assert np.array_equal(o[:, :ink[0] + 40], n[:, :ink[0] + 40]), "left clocks differ"
for name, left, right in (("A", o, n), ("B", n, o)):
    page = np.concatenate([left[:, :cut], right[:, cut:]], 1)
    Image.fromarray(page).save(f"sinc_{name}.png", dpi=(600, 600))
os.remove("_old.png"); os.remove("_new.png")
print("cut at column", cut, "of", o.shape[1])
