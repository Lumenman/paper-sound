# Test sheet for an in-lane "pendulum": does a tone ABOVE the audio band of a rows 2 sheet
# (3.4-6.8 kHz of rows, which thin() throws away) survive print and scan, and how well does
# its phase tell time? rows 2, 120 lanes = 60 s at 6780 Hz, 13560 rows a second.
#   lanes   0-59  no audio: tones at 1000..6000 Hz (of rows) x 0.5/1/2 px, each combination
#                 twice in different places, a silent lane after every four
#   lanes  60-119 seconds 0-15 of l100_rows2.wav (prep.bat block) in 5 s pieces, each piece
#                 once plain and once with a 4200 Hz 1 px tone, side by side
#   python build_tone.py      (from data/tone_2026-10, sinc-rows branch)
import json, os, sys, wave
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper-sound"))
import paper_sound as ps

SR, ROWS = 6780, 2
LANE = SR                     # rows per lane; a lane is half a second of audio at rows 2
AMP = (38.7 - ps.STROKE) / 2 - ps.MARGIN   # px of excursion at full scale, as lay_out() has it
FREQS = (1000, 2000, 3000, 3600, 4200, 4800, 5400, 6000)
AMPS = (0.5, 1.0, 2.0)
combos = [(f, a) for f in FREQS for a in AMPS]
plan = []                     # one entry per lane: (tone Hz of rows or 0, px, audio piece or None)
for order in (combos, combos[::-1]):
    for i, c in enumerate(order):
        plan.append((*c, None))
        if i % 4 == 3:
            plan.append((0, 0.0, None))
for piece in range(3):
    plan += [(0, 0.0, piece)] * 10 + [(4200, 1.0, piece)] * 10
assert len(plan) == 120

w = wave.open("../laser100_2026-10/l100_rows2.wav")
assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
src = np.frombuffer(w.readframes(w.getnframes()), np.int16)
audio = np.zeros(60 * SR, np.int16)            # samples; a lane holds LANE / ROWS of them
half = LANE // ROWS
for k, (_, _, piece) in enumerate(plan):
    if piece is not None:
        j = (k - 60) % 10                          # lane within its 5 s piece
        audio[k * half:(k + 1) * half] = src[(piece * 10 + j) * half:(piece * 10 + j + 1) * half]
w = wave.open("tone.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(audio.tobytes()); w.close()

new = ps.upsample_rows
def with_tone(s, rows):
    up = new(s, rows)
    r = np.arange(LANE)
    for k, (f, a, _) in enumerate(plan):
        if f and (k + 1) * LANE <= len(up):
            up[k * LANE:(k + 1) * LANE] += a / AMP * np.sin(2 * np.pi * f * r / (SR * ROWS))
    return up
ps.upsample_rows = with_tone
sys.argv = ["paper_sound.py", "print", "tone.wav", "--rows", "2", "-o", "tone.png"]
ps.main()
json.dump({"amp_px": AMP, "lane_rows": LANE, "row_rate": SR * ROWS, "plan": plan},
          open("tone_plan.json", "w"), indent=0)
