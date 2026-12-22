# prep.bat against prep5.bat, 120 s: every 10 s piece twice, the order swapped in
# the second minute, so --rows 2 (two pages) puts each chain in both places.
#   python build_ab.py        (from anywhere; needs ..\..\sox and mpg123 for the mp3)
import os, subprocess, tempfile, wave
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SR, N = 6780, 10 * 6780
PIECES = ("input", "002", "001")              # voice, voice 002, harpsichord
ENV = {**os.environ, "PATH": f"{ROOT / 'sox'}{os.pathsep}{os.environ['PATH']}"}


def rd(f):
    with wave.open(str(f)) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2, f
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return x.reshape(-1, w.getnchannels()).astype(float).mean(1)[:N]


def wr(f, x):
    assert np.abs(x).max() <= 32767, f"{f} clips"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(np.round(x).astype(np.int16).tobytes())


p999 = lambda x: np.percentile(np.abs(x), 99.9)

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    subprocess.run(["mpg123", "-q", "-w", "001.wav", str(ROOT / "data/001.mp3")], cwd=t, check=True)
    src = {"input": ROOT / "data/input.wav", "002": ROOT / "data/002.wav", "001": t / "001.wav"}
    # The reference is prep.bat itself with its equaliser line taken out.
    bat = (ROOT / "paper-sound/prep.bat").read_bytes()
    lines = bat.split(b"\r\n")
    flat = [l for l in lines if not l.startswith(b" equalizer")]
    assert len(flat) == len(lines) - 1
    (t / "flat.bat").write_bytes(b"\r\n".join(flat))
    out = {}
    for chain, b in (("prep", ROOT / "paper-sound/prep.bat"), ("prep5", ROOT / "paper-sound/prep5.bat"), ("flat", t / "flat.bat")):
        for k in PIECES:
            w = t / f"{chain}_{k}.wav"
            subprocess.run(["cmd", "/c", str(b), str(src[k]), str(w)], env=ENV, check=True,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            out[chain, k] = rd(w)
            assert len(out[chain, k]) == N, w

# Print scales a sheet by its 99.9th percentile: level each piece to its prep.bat twin there.
for (chain, k), x in out.items():
    out[chain, k] = x * p999(out["prep", k]) / p999(x)
order = [(c, k) for pair in (("prep", "prep5"), ("prep5", "prep")) for k in PIECES for c in pair]
sheet = np.concatenate([out[c] for c in order])
ref = np.concatenate([out["flat", k] for _, k in order])
g = min(1.0, 32000 / max(np.abs(sheet).max(), np.abs(ref).max()))
wr(HERE / "ab.wav", g * sheet)
wr(HERE / "ab_flat.wav", g * ref)
for i, (c, k) in enumerate(order):
    x = sheet[i * N:(i + 1) * N]
    print(f"{i * 10:3d}-{i * 10 + 10:3d} s  {c:5s} {k:5s}  p99.9 {p999(x):6.0f}  RMS {20 * np.log10(x.std() / 32768):6.2f} dB")
