# sheet audio for l100_rows2p4: the old rows2 block + prep4 pieces at their twins' p99.9 (build_l100.py with g = 1)
# each piece at the 99.9th percentile its prep.bat twin has (what print normalises by)
#   python build_l100.py scratchpad outdir
import sys, numpy as np, wave
S, O = sys.argv[1:]
SR = 6780
def rd(f):
    w = wave.open(f); assert w.getframerate() == SR, f
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).astype(float).mean(1)
def wr(f, x):
    w = wave.open(f, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(np.round(x).astype(np.int16).tobytes()); w.close()
s = lambda x, a, b: x[a * SR:b * SR]
p = lambda x: np.percentile(np.abs(x), 99.9)
rms = lambda x: np.sqrt(np.mean(x * x))
inp, v2, hp = rd(f"{S}/p4_input.wav"), rd(f"{S}/p4_002.wav"), rd(f"{S}/p4_001.wav")
for k in ("rows2",):
    old = rd(f"rows_2026-10/{k}.wav"); head = old[:30 * SR]; target = p(old)
    src = (s(inp, 0, 10), s(v2, 0, 10), s(hp, 0, 10))
    m = [p(s(head, 10 * i, 10 * i + 10)) / p(x) for i, x in enumerate(src)]
    tail = [g * x for g, x in zip(m, src)] + ([m[0] * s(inp, 10, 70)] if k == "rows1" else [])
    tail = np.concatenate(tail)
    g = 1.0                                   # pieces at their prep.bat twins' level; print rescales the whole sheet
    x = np.concatenate([head, g * tail]); n = int((np.abs(x) > 32767).sum()); x = np.clip(x, -32767, 32767)
    wr(f"{O}/l100_{k}p4.wav", x)
    print(k, "common %.2f dB" % (20 * np.log10(g)), "clipped", n,
          "prep4 vs prep, p99.9 dB", ["%.2f" % (20 * np.log10(p(s(x, 30 + 10 * i, 40 + 10 * i)) / p(s(x, 10 * i, 10 * i + 10)))) for i in range(3)],
          "RMS dB", ["%.2f" % (20 * np.log10(rms(s(x, 30 + 10 * i, 40 + 10 * i)) / rms(s(x, 10 * i, 10 * i + 10)))) for i in range(3)])
