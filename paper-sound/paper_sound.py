#!/usr/bin/env python3
"""Print audio onto paper as curves, and read a scan of that paper back.

The format is its own documentation: **one lane is one second, one row is one
sample**, so the sheet's printable height in pixels IS the sample rate and its
width is how many seconds fit. Nothing is encoded anywhere -- pitch, rate, lane
count and skew are all measured off the sheet when it is read back. There is no
header, no checksum and no metadata; a sheet is a picture of its own contents.

`print --rows 2` draws each sample across two rows instead of one. The ink's
slope per row halves, a lane holds half a second, and a sheet holds half the
audio -- paper spent on quality, worth +2.5 to +3.0 dB measured. That is not encoded
either: the clocks are printed with a period in SAMPLES, so on paper their
period is that many rows TIMES the rows per sample, and the reader divides what
it measures. `read` takes no flag, and a sheet printed before this existed
measures as 1 and reads exactly as it always did.

A lane carries its second as a stroke of fixed width wandering inside it: the
sample is the stroke's POSITION, read as the ink's centroid across the lane.
Position rather than area, because a centroid is measured against the lane's
own centre and is blind to how much ink landed, so print density and exposure
drop out of the answer. That blindness holds only while the scanner's response
is linear -- see retouched().

A sheet is bracketed by two clock lanes: a plain tone, printed like any other
second and read back like any other second, one at each end of the field.
They carry the one number the sheet cannot otherwise give up. A scanner does
not advance one row per row, and the ripple in its carriage is a timing error
shared by every lane -- invisible to every other measurement a sheet can carry,
because it is purely vertical and leaves no horizontal trace. See
pilot_timebase(). The two are read as the ends of a line rather than averaged,
because they disagree about the slope and agree about the wiggle -- see
retime(). They are also printed at different rates, which breaks the one
symmetry a sheet has: turned 180 degrees it is otherwise identical, so which
clock reads back first says which way up it went on the glass, and an
upside-down scan turns itself -- see pilot_retime().

Two corrections, then: the clocks, and the skew estimate in read_curves_page().
Do not read a single number for either as a property of this reader. Measured
the same way on thirteen scans, these four among them (LAB 45):

                      skew estimate   clocks      how the sheet lay
    01.png                0.0 dB       +6.5 dB     3.8 px of skew
    scan_rows1.png        0.0 dB      +14.4 dB     8.4 px
    sheetB_scan.png      +0.4 dB       +7.7 dB    31.9 px
    sheetD_scan3.png    +12.7 dB       +5.8 dB    32.8 px

Opposite answers, for a mechanical reason: level() takes a mild lean off by
itself, so the estimate pays only where the window would lose the stroke
without it, and that is not knowable until the sheet is on the platen. They are insurance at a fixed
premium -- nothing for the skew, two lanes for the clocks -- against a payout
that has run from -0.4 to 12.7 dB for the skew and from 4.0 to 14.4 for the
clocks. The case for keeping both is the worst sheet, not the average one.

Two older sheets are named throughout this file: the crooked one, which lay
17.7 px crooked, and the rippled one, 4.9 px crooked with 9 samples of ripple.
Their scans are not kept, so what is quoted of them is an earlier reader's.

    paper_sound.py print song.wav -o sheet
    paper_sound.py print song.wav --paper letter --margin-mm 12
    paper_sound.py holds --paper a3 --rows 2
    paper_sound.py read sheet.png -o back.wav
    paper_sound.py read sheet1.png sheet2.png -o back.wav
    paper_sound.py selftest

Printing: at 100%, actual size, no "fit to page". The PNG carries its dpi, so a
sane print dialog gets it right on its own. If a sheet comes out faint, print
it again darker rather than fixing it afterwards.
Scanning: greyscale at the same dpi with every adjustment off -- no
auto-contrast, no levels, no white or black point, no sharpening, no deskew,
not bitonal. A white point is the risky one: on one light print it cost 8.6 dB in
silence, and it cannot be undone. See retouched().
"""
import argparse
import os
import wave

import numpy as np
from PIL import Image

from read_tracks import (cumsum_at, cut_off, declick, denoise, find_tones,
                         find_tracks, full_scale, highpass, ink_lean, ink_level,
                         ink_rows, load_ink, notch, odd_lane, resample, write_wav)

# ------------------------------------------------------------------- defaults
# Every default lives here; the command line only overrides them. Change a
# number in this block and both `print` and `read` follow.

PAPER_DEFAULT = "a4"
DPI = 600         # print and scan resolution
MARGIN_MM = 5.0   # paper the printer cannot reach, per edge
PITCH = 38.7      # px, lane pitch: 120 lanes across A4 at 600 dpi
COMB = 32         # empty histogram bins that mean a scan has been retouched

STROKE = 4.0    # px, width of a curve's stroke
MARGIN = 1.5    # px of lane kept clear at the extremes of the excursion
STICKY = 11     # rows the window's aim leans on, dneedle's stickyFact; 0 = off
APERTURE = 2 * STROKE   # px of lane the centroid window looks at, centred on
                        # the trace. The one knob in the reader that still moves the
                        # score. Wide sees all of the stroke, narrow rejects
                        # the grime beside it, dB at 3 / 8 / 16 px:
                        #   never printed         10.7   35.6   27.5
                        #   sheetB_scan, rows 1    5.5   12.1   11.9
                        #   sheetD_scan1, rows 2  13.5   13.7   11.6
                        # No printed sheet here beats 8 by more than 0.2 dB.
CORE = 0.5      # share of the stroke's own darkness taken off before its middle
                # is measured, on sheets of two rows a sample and up. dB over
                # all of the ink: +0.09 to +0.66 on 29 such sheets of one
                # scanner; at one row -0.32 to +0.37, so there it stays off.

BASELINE = 331  # samples of moving average subtracted. Measured, that is
                # -3 dB at 8.8 Hz on an A4 sheet at 600 dpi, not the 20 Hz this
                # line said for a long time.
                #
                # Both of these are SAMPLES, and a sheet's sample rate is its
                # printable height in pixels, so both move with the paper and
                # the dpi. Across everything this format can be printed on --
                # A4 at 300, 600 and 1200 dpi, A5, A3 -- the corner lands
                # between 4.4 and 17.7 Hz and the join spans 1.2 to 4.9 ms.
                # That is all below hearing and all still a bump rather than a
                # click, which is why they are plain numbers and not
                # sr // 20 | 1 and sr // 400 (which would give 329 and 16 here
                # and are what to write if a sheet ever needs them to hold).
SKEW_GAP = 15   # px of skew across the page that the fit and the sheet's own
                # ink edges may disagree by before it is called out; lane_drift()
STRIPS = 8      # strips of rows the page's bend is fitted in, lane_drift()
DECLICK = 16    # samples a lane join is spread over: 2.4 ms at 600 dpi on A4
PILOT = 32      # samples per cycle of the first clock lane; 0 = no clocks
PILOT_END = 20  # the last clock's cycle -- deliberately not PILOT. A sheet is
                # otherwise symmetric under a 180 degree turn, so which rate
                # reads back first is the one mark of which way up it lay.
                # See pilot_retime().
CLOCK_MISS = 0.02  # how far the two clocks may be, together, from the height of
                # the lanes before their time is not used. The worst of 61
                # scans here is at 0.0026
BOW = 0.75      # how much of the bow in the lanes' ends to believe. The ends of
                # a page bend more than its middle, and time is a straight line
                # between them. Flat from 0.6 to 0.9 on 48 scans, 5 printers
PILOT_AMP = 0.5 # a clock's excursion, as a fraction of the lane's full swing
ROWS = (1, 2, 3, 4)  # rows per sample a sheet may carry -- see `print --rows`
CLOCK_ROWS = (1, 2)  # the ones a single clock is asked to tell apart. A
                # clock's period on paper is its own rate times the rows, so
                # these are 20, 32, 40 and 64 rows. With 3 and 4 the ladder
                # grows 60 beside 64, 6.7% apart, and a sheet printed at 96.4%
                # -- the new laser here does that -- reads its 64 as 61.7,
                # nearer 60: a two-row sheet would come back as three. So 3
                # and 4 are believed only from both clocks, end_clocks(): as
                # pairs 64 and 40 against 96 and 60 are half as much again.
DEC_TAPS = 16   # half-length of the windowed sinc thin() filters with,
                # in CYCLES of its own cutoff -- lowpass() turns that into
                # samples, because a kernel is only as good as the number of
                # cycles it holds. 8 and 16 measure the same (24.84 dB both
                # on a digital sheet), so the ceiling is the straight-line
                # stretch `print` draws with and not the filter's skirt.
PILOT_SLACK = 1.118  # how far off its printed period a clock may read, as a
                # ratio. The closest pair of candidates above is 1.25 apart, so
                # half of that in log is all the slack there can be before a
                # clock is ambiguous. Real scans come in 3.1% off and the bench
                # 0.1%, so the margin is a factor of four.

PAPER = {           # sheet sizes, mm -- one unit for everything physical here
    "a4": (210.0, 297.0),
    "a3": (297.0, 420.0),
    "a5": (148.0, 210.0),
    "letter": (215.9, 279.4),
    "legal": (215.9, 355.6),
}

def read_wav(path):
    if not os.path.exists(path):
        raise SystemExit(f"{path}: no such file")
    try:
        w = wave.open(path, "rb")
    except (wave.Error, EOFError) as e:      # float wavs land here, not below
        raise ValueError(f"{path}: expected 16-bit PCM wav ({str(e) or 'empty file'})")
    with w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        return x / 32768.0, w.getframerate()


def render_page(edges, width, margin=8):
    """Draw anti-aliased ink from a list of per-track (left, right) column pairs.

    Each entry is a pair of arrays holding, for every row, the absolute column
    where that track's ink starts and ends. Partial pixels at both ends carry
    fractional coverage, which is the entire source of sub-pixel information
    downstream -- render it with a hard round here and the bench would be
    measuring its own quantisation.
    """
    rows = len(edges[0][0])
    page = np.zeros((rows, width), np.float32)
    for left, right in edges:
        lo = max(0, int(np.floor(left.min())) - margin)
        hi = min(width, int(np.ceil(right.max())) + margin)
        idx = np.arange(lo, hi)[None, :]
        cover = np.minimum(idx + 1, right[:, None]) - np.maximum(idx, left[:, None])
        page[:, lo:hi] += np.clip(cover, 0.0, 1.0)
    return np.clip(page, 0.0, 1.0)


def lay_out(signal, sr, ntracks, pitch, skew, stroke=STROKE, edge=None):
    """One second of audio per lane -> the ink edges of each track.

    `edge` is the blank kept outside the outermost lane. It defaults to a
    pitch, because ink hard against column zero leaves the outermost lane
    clipped and silently dropped, and a dropped lane shifts every later second
    by one, which scores as noise. Printing on paper the sheet's own margin is
    that blank already, so there `edge` is only what the margin falls short of.
    """
    amp = (pitch - stroke) / 2 - MARGIN
    y = np.arange(sr)
    drift = skew * y
    edges = []

    start = pitch if edge is None else edge
    for k in range(ntracks):
        s = signal[k * sr:(k + 1) * sr]
        pos = start + k * pitch + pitch / 2 + drift + amp * s
        edges.append((pos - stroke / 2, pos + stroke / 2))
    return edges


def box1d(a, n, axis):
    if n < 2:
        return a
    a = np.moveaxis(a, axis, -1)
    pad = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(n // 2, n - 1 - n // 2)], mode="edge")
    c = np.cumsum(pad, axis=-1)
    c = np.pad(c, [(0, 0)] * (c.ndim - 1) + [(1, 0)])
    return np.moveaxis((c[..., n:] - c[..., :-n]) / n, -1, axis)


def lane_centroid(ink, x0, x1, span, drift, narrow=2 * STROKE, sticky=STICKY,
                  absolute=False, core=0):
    """Ink centroid of one lane, per row, relative to the lane's own centre.

    `absolute` hands back the trace in the page's own columns, as
    `(rows, column per row)`, instead of centring it on its own median. That
    is the frame cut_lanes.traces() aims its aperture in: the same crop, the
    same rewritten left edge, the same mid-page y. Rebuilding it on the other
    side of the call is how the mask and the wav disagree the day this frame
    moves.

    `core` leaves the ink paler than that share of the stroke out of the last
    passes; 0 weighs all of it.
    """
    # The leftmost lane's cut is clipped at the ink's own edge -- trim_paper
    # cuts the page to the ink, so the lane's true left boundary lies off it.
    # Its centre is anchored on the right cut, which survived; anchor it on
    # x0 + span/2 like every other lane and the window sits the whole
    # truncation wide of the stroke. The right edge needs no twin: a centre is
    # measured from x0 anyway. Found by the left clock: read at 20 samples a
    # cycle it loses the stroke at the tone's far swing, where the slower 32
    # forgave the same offset for years.
    if x0 == 0 and x1 - x0 < span:
        x0 = x1 - span
    # `drift` is either a slope in px per row, or the page's own bend already
    # sampled row by row -- what lane_drift() hands back once one line stops
    # describing the sheet. Both are the same thing to everything below: an
    # offset per row, zero at the lane's middle.
    bent = np.ndim(drift) > 0
    # The crop has to hold the lane wherever the skew takes it: the window
    # rides `drift` away from the lane's mid-page position, and a sheet that
    # drifts three pitches down its height carries the window a lane and a half
    # outside a crop cut to the lane's own columns.
    reach = int(np.ceil((np.ptp(drift) if bent else abs(drift) * len(ink)) / 2))
    off = max(x0 - span - reach, 0)
    lane = ink[:, off:x1 + span + reach].astype(np.float64)
    rows = ink_rows(lane)      # this lane's own ink, not the page's rows
    if rows is None or rows[1] - rows[0] < 2:
        return None
    lane = lane[rows[0]:rows[1]]

    # Moments in the crop's own columns, not the page's. Mixing the two leaves
    # every centroid offset by the crop's origin -- which a median subtraction
    # hides for as long as the estimate is only ever the answer, and which puts
    # the window a whole lane wide of the stroke the moment the estimate is
    # used to aim one.
    x = np.arange(lane.shape[1], dtype=np.float64)
    cs = np.pad(np.cumsum(lane, axis=1), ((0, 0), (1, 0)))
    cx = np.pad(np.cumsum(lane * x, axis=1), ((0, 0), (1, 0)))

    # Centred on mid-page: x0 comes from the column profile averaged down the
    # whole sheet, so it is where the lane sits halfway down, not at its top.
    # Ramp from row zero instead and the window sits half the total drift wide
    # of the lane at both ends of the page.
    y = np.arange(len(lane)) - len(lane) / 2
    if bent:
        # Sampled from the lane's own first inked row, and centred like the
        # ramp it replaces: a lane's ink starts within a row or two of the
        # page's, and the median subtraction below takes the rest.
        ramp = np.asarray(drift, float)
        if len(ramp) < len(lane):
            ramp = np.pad(ramp, (0, len(lane) - len(ramp)), mode="edge")
        ramp = ramp[:len(lane)]
        ramp = ramp - ramp.mean()
    else:
        ramp = drift * y
    lo = (x0 - off) + ramp
    den = cumsum_at(cs, lo + span) - cumsum_at(cs, lo)
    num = cumsum_at(cx, lo + span) - cumsum_at(cx, lo)
    # Relative to the window's own centre, not to the page. The window rides
    # the skew, so measuring against it subtracts the skew exactly; take the
    # centroid in absolute columns instead and the whole ramp -- on a badly
    # skewed sheet as large as the audio itself -- lands in the samples, where
    # no later high-pass can tell it apart from the signal.
    pos = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    pos -= lo + span / 2
    pos -= np.nanmedian(pos)

    good = np.flatnonzero(np.isfinite(pos))
    if len(good) < len(pos) // 2:
        return None
    pos = np.interp(np.arange(len(pos)), good, pos[good])

    if narrow:
        # Close the window down onto the stroke it just found, and read again.
        #
        # A lane-wide centroid collects the noise of the whole lane -- mostly
        # bare paper, and the further out that paper sits the more leverage its
        # noise has on a first moment -- against the ink of one thin stroke.
        # A stroke fills a tenth of its lane, so nine tenths of what a wide
        # window weighs is paper.
        #
        # Narrowing to a couple of stroke widths is what makes this carrier
        # work at all. At 60/255 of noise the same page reads 0.80 lane-wide
        # and 0.99 narrow.
        #
        # The schedule is wide-with-a-sticky-aim first, then narrow with the
        # aim taken raw. Sticky is dneedle's trick: it steers its needle by a
        # blend of where the geometry says the groove went and where the ink
        # pulls, so no single reading can throw it. Here the prediction that
        # costs nothing is the neighbouring rows -- the stroke moves ~0.2 px a
        # row, so what a dozen rows agree on is where this row's stroke is, and
        # a row whose window landed on the neighbouring lane's stroke, or on
        # bare paper, is outvoted instead of followed. That is worth +0.13 on a
        # bitonal scan, where losing the stroke is how the reader fails.
        #
        # Only the AIM leans on the neighbours; the sample is always the raw
        # centroid of the last pass. Smooth the output and it lags the stroke
        # by as much as the excursion, the window closes on bare paper, and the
        # lane reads tens of pixels wrong. For the same reason the sticky
        # passes are run at nearly the full lane width, where a mis-aimed
        # window still holds the whole stroke and cannot bias what it measures;
        # narrowing to the aperture is left to the last two passes, aimed raw.
        #
        # Six sticky passes: each one is a fixpoint step -- a better aim keeps
        # more of the neighbouring lane's ink out of the window, which makes
        # the next aim better again. It has settled by six, the gain past that
        # is under 0.002.
        centre = (x0 - off) + span / 2 + ramp
        wide = min(4 * narrow, span)
        guess = pos
        passes = [(wide, sticky)] * 6 + [(2 * narrow, 0), (narrow, 0)]
        # Then the dark core alone. The window can open again, since the paper
        # and the rim are gone from under it, and a row too pale to have a core
        # keeps the centroid it already has.
        for cut, passes in [(0, passes)] + [(core, [(1.5 * narrow, 0)] * 3)] * bool(core):
            if cut:
                at = np.round(centre + guess).astype(int)[:, None] + [-1, 0, 1]
                dark = np.take_along_axis(lane, at.clip(0, len(x) - 1), 1).max(1)
                lane = np.maximum(lane - cut * np.median(dark), 0)
                cs = np.pad(np.cumsum(lane, axis=1), ((0, 0), (1, 0)))
                cx = np.pad(np.cumsum(lane * x, axis=1), ((0, 0), (1, 0)))
            for width, lean in passes:
                aim = box1d(guess, lean, 0) if lean > 1 else guess
                lo = centre + aim - width / 2
                den = cumsum_at(cs, lo + width) - cumsum_at(cs, lo)
                num = cumsum_at(cx, lo + width) - cumsum_at(cx, lo)
                ok = den > 0.05 * np.median(den)  # window that fell on paper
                fine = np.where(ok, num / np.where(ok, den, 1.0), np.nan) - centre
                guess = np.where(np.isfinite(fine), fine, aim)
        pos = guess
    if not absolute:
        return pos if not narrow else pos - np.median(pos)
    # Page columns, in this function's own frame -- rewritten x0, mid-page y,
    # window riding the skew. traces() used to add these back by hand.
    return rows, x0 + span / 2 + ramp + pos


def strip_bend(mean, strips=STRIPS):
    """The page's own drift, a line per strip of rows, joined into one curve.

    A line is fitted in each strip and read off at the strip's middle, and the
    curve runs straight between those points -- so a page that is honestly
    straight comes back straight, and one that bends is followed rather than
    averaged. The ends run out on their own strip's slope instead of flattening
    off, which is worth the four lines: a strip is an eighth of the page, and
    clamping the last half-strip flat loses real drift at both ends.
    """
    edges = np.linspace(0, len(mean), strips + 1).astype(int)
    y = np.arange(len(mean))
    fits = [np.polyfit(np.arange(a, b), mean[a:b], 1)
            for a, b in zip(edges[:-1], edges[1:])]
    at = [(a + b - 1) / 2 for a, b in zip(edges[:-1], edges[1:])]
    xs = [0.0] + at + [len(mean) - 1.0]
    ys = ([float(np.polyval(fits[0], 0))]
          + [float(np.polyval(f, x)) for f, x in zip(fits, at)]
          + [float(np.polyval(fits[-1], len(mean) - 1))])
    return np.interp(y, xs, ys)


def lane_drift(ink, lanes, span, narrow=APERTURE, sticky=STICKY, strips=STRIPS):
    """How far a lane's stroke travels sideways per row: the page's own drift.

    Returned row by row, because a page is not obliged to be a line. A first
    pass down every lane, and the mean of what comes back is the page rather
    than any lane: a lane's own centroid is its audio, and the audio is what
    averaging over the sheet takes out, leaving the one thing every lane
    shares.

    Split out because cut_lanes.traces() aims its aperture with the same
    number, for the same reason, and a second copy of eight lines is free to
    drift from this one the day either changes.

    The pass is aimed by ink_lean() rather than started flat, and that is what
    the fit can and cannot do hanging on. The window follows the stroke as it
    goes down the page, and a first pass with nothing to follow loses it on a
    crooked sheet -- after which every refinement is fitted to a lost stroke.
    Measured on 6570-row sheets, r after the read:

        shear     one flat line     aimed, per strip
         24 px       1.0000              1.0000
         36 px       0.9997              1.0000
         38 px       0.9988              1.0000
         40 px       0.2703              1.0000
         42 px       0.0023             -0.0176

    **The ceiling that used to sit at one pitch is gone.** It was never this
    function's: at 40 px of shear on a 38.7 px pitch the PROFILE that cuts the
    lanes was summed straight down, so a lane at the top of the page landed on
    its neighbour's columns at the bottom and the page cut into twelve lanes
    where eleven were printed. That profile is now summed along the same lean
    this pass is aimed with -- read_tracks.col_profile() -- and the same
    synthetic sheet reads r=1.0000 at 42 px, at 240 px and at 1920 px, which is
    16 degrees and off the platen long before it is off this reader. What is
    left is the aim itself, and it is still the whole difference between 0.27
    and 1.00 below where the cut used to fail.

    The strips are the second half, and they are worth having only from an
    aimed pass. Fitted cold they chase the content the mean did not cancel and
    cost up to 0.07 of r on real scans; fitted on top of an aim they pay,
    though not much. Measured on paper, r against the audio that was printed:

        sheet          one line   aimed, per strip
        sheetB_scan     0.9699         0.9705
        sheetC_scan     0.9717         0.9721
        sheetD_scan1    0.9802         0.9800
        sheetD_scan2    0.9829         0.9833
        sheetD_scan3    0.9761         0.9824
        sheetD_scan4    0.9844         0.9845
        01.png          0.9674         0.9678
        02.png          0.9209         0.9225

    The largest move is sheetD_scan3's 0.0063, which is 1.4 dB, and the aim
    carries nearly all of it; everywhere else it is 0.1 dB or less, and on 02
    and sheetB_scan the strips carry it. Strips of 4, 8 and 16 land within
    0.0002 of each other on the three sheets tried, so the count is not a knob
    worth turning; 8 is what STRIPS says.

    Those figures are from before level(), which now takes most of a bend off
    by itself at one and two rows a sample: 0.06 dB at most on these eight. At
    three and four rows its window is too long for that, and on an inkjet whose
    pages bend 3.4 px the strips give +0.2 and +0.46 dB, three scans of each
    sheet agreeing (LAB 46). Do not drop them on a one-row sheet's word.

    ponytail: a mean over lanes is only geometry while the content cancels, and
    it cancels as the root of the lane count. On a full sheet of 60 to 240
    lanes the strips follow the page; on a ten-lane sheet they would start
    following the audio, which is why they sit on top of an aimed pass and why
    there are eight of them and not eighty.
    """
    leans = ink_lean(ink)
    aim = min(leans, key=abs) if leans else 0.0
    rows = len(ink)

    flat = [p for p in (lane_centroid(ink, a, b, span, aim, narrow, sticky)
                        for a, b in lanes) if p is not None]
    if not flat:
        raise ValueError("no readable tracks")
    n = min(len(p) for p in flat)
    y = np.arange(n)
    bend = aim * (y - n / 2) + strip_bend(np.mean([p[:n] for p in flat], 0), strips)
    bend -= bend.mean()

    # The strips are free to follow the page; they are not free to walk away
    # from it. Against the same edges that aimed the pass, the honest sheets
    # here sit within 3.8 px and a fit that has lost the sheet lands 45 px out.
    if leans:
        gap = min(abs(np.polyfit(y, bend, 1)[0] - lean) for lean in leans) * rows
        if gap > SKEW_GAP:
            print(f"the drift fitted down this page says "
                  f"{np.polyfit(y, bend, 1)[0] * rows:+.0f} px across it and "
                  f"the ink's own edges say "
                  f"{', '.join(f'{lean * rows:+.0f}' for lean in leans)} -- "
                  f"the fit has left the sheet it was measuring, so the skew "
                  f"is read low or not at all. Rescan it straighter")
    return bend


def trim_paper(ink, frac=0.02):
    """Drop the blank paper around the ink.

    A sheet is a sheet: printed with margins, and scanned with whatever else
    the glass saw. What is left after this should be the ink and nothing else,
    because a lane's height in rows is the sample rate -- carry a centimetre of
    margin along and every lane reads as longer than the second it holds.

    Rows and columns both, because the glass sees things that are neither paper
    nor ink. One scan here came back with the scanner's own black edge in its
    top right corner, 14 columns wide and 26 rows tall. In those rows it is 14
    strong pixels against a 2% threshold of 11, so on rows alone it survives
    and props up 250 rows of blank paper above the ink. Read as columns the
    same blob is 26 pixels of a 6550-row column and goes, and the rows it was
    holding up go with it.
    """
    # Counted as pixels that are actually inked, not as a share of the line's
    # total: sensor noise on bare paper sums to a couple of percent of an
    # inked row across a sheet this wide, which is enough to pass for ink and
    # leave the margins in -- and then a lane is measured as tall as the sheet
    # and the whole read comes out at the wrong rate.
    while True:
        before = ink.shape
        for _ in range(2):   # rows, then columns; two transposes is identity
            floor = float(np.median(ink[::16, ::16]))
            strong = (ink > ink_level(ink, floor)).sum(1)
            lit = np.flatnonzero(strong > strong.max() * frac)
            # Kept low on purpose: the blur of print and scan fades the first
            # and last rows of ink into the paper, and those rows are samples.
            # Trimming them as margin costs two rows of every lane and 0.02 of
            # the read.
            if len(lit) > 1:
                ink = ink[lit[0]:lit[-1] + 1]
            ink = ink.T
        # Until it stops shrinking: the corner blob holds its own rows in on
        # the pass that sees it as rows, and only the next pass round can drop
        # them once the columns carrying it have gone.
        if ink.shape == before:
            return ink


def read_curves_page(ink, pitch=None, sr=None, narrow=None,
                     sticky=STICKY, timed=None):
    """Read a page of curves: the ink's centroid in each lane, per row.

    `timed`, if given a list, puts every lane on the time the two clocks tell
    (clock_rows) instead of between the ends of its own ink, and the list is
    handed the ripple that took out. It stays empty when the sheet has no two
    clocks to go by, and the lanes are then what they always were. Pass the
    same list on to pilot_retime, or the ripple is taken off twice.

    `narrow` defaults to APERTURE scaled by the sheet's own pitch -- see the
    window rule where it is applied below. A number given here is taken as
    pixels and left alone, which is what `read --aperture` is for.

    The centroid needs no baseline and no threshold -- it is measured against
    the lane's own centre -- and it is blind to how much ink landed, so print
    density and exposure drop out of the answer. Gamma does not: a curved tone
    response reweights the pixels either side of the stroke against each other,
    and only a symmetric profile is spared. See the head of this file, which
    says it right.

    Skew cannot be read by cross-correlating strips of the page against the
    top strip, which is the obvious way and works only while something in the
    profile is nailed down. A curve's position is not: the estimator returns
    the audio's own slow wander as if it were geometry, and reports -6.85 px of
    "skew" down a page drawn with none.

    What is common to every lane is the skew and what is not is the audio,
    since each lane holds a different second. So the skew is the mean of the
    lanes' own centroids: content cancels as the square root of the lane count,
    geometry survives. First pass assumes none and measures it, second pass
    rides it, and that second pass is most of the work in a read.

    The clock lanes could hand this over as a measurement instead, and they are
    not asked to. Their content is known, so what is left of their trace is the
    page and nothing else -- but on the crooked sheet their skew lands on
    -0.002686 px/row against this estimate's -0.002684. Four figures, for a
    measurement this one makes for free, and a grid laid between them scores
    0.12 dB worse than the segmentation below. There is nothing there to win.

    What this estimate is worth is a property of the sheet, not of the reader.
    Leaving the skew alone costs 12.7 dB on sheetD_scan3, which lay 32.8 px
    crooked, and nothing on 01.png, which lay 3.8 px crooked. It
    pays where the window would lose the stroke, not knowable until the sheet is
    on the platen -- so it is kept for the worst sheet, not for the average
    one. It costs nothing and needs no mark on the page.
    """
    cut = cut_off(ink)
    ink = trim_paper(ink)
    lanes = find_tracks(ink, pitch)
    span = int(np.median([b - a for a, b in lanes]))
    # The window follows the pitch. APERTURE is 2 x STROKE, tuned at 38.7 px,
    # and what it has to hold is the smear one row of a moving stroke leaves --
    # which scales with the lane, because the excursion does. Measured on three
    # geometries: the optimum is 4 px at pitch 18.4, 8 at 38.7 and 16-24 at
    # 77.4, and reading the 77.4 sheet at 8 costs 6.3 dB. On the sheets that
    # were already here it changes nothing worth the name -- 37.4 px of pitch
    # asks for 7.7 px of window instead of 8, and every score holds to four
    # figures.
    if narrow is None:
        narrow = APERTURE * span / PITCH

    for said in (cut, odd_lane(lanes), steepened(ink, lanes)):
        if said:
            print(said)

    drift = lane_drift(ink, lanes, span, narrow, sticky)

    # The clocks say how many rows a sample got, and CORE hangs on that.
    ends = end_clocks([lane_centroid(ink, *lanes[e], span, drift, narrow,
                                     sticky) for e in (0, -1)])
    core = CORE if ends and ends[0][2] > 1 else 0
    tracks = [lane_centroid(ink, *b, span, drift, narrow, sticky, core=core)
              for b in lanes]
    live = [len(t) for t in tracks if t is not None]
    if not live:
        raise ValueError("no readable tracks")
    if sr is None:
        sr = int(np.median(live))

    # A lane that is not there is still a second of the recording. Dropped
    # instead, the file comes back a second short and everything past the hole
    # plays a second early -- which scores as noise from that point on while
    # still sounding like the recording, because a second is well under the
    # ear's patience for a join. Measured on a sheet of 20 lanes with the ninth
    # wiped: read as 19 lanes it correlates 1.00 for eight seconds and then
    # 0.04, -0.04, 0.06, -0.04 to the end of the page.
    #
    # Two ways to be missing, and both land here. A lane the segmentation never
    # found leaves a gap in the grid, and the grid is regular, so the gap is
    # its own measure: how far this lane starts from the last one, over the
    # pitch. A lane that was found and could not be centred comes back None.
    # Either way the silence goes in where the second belongs, and what is
    # returned is a count of SECONDS rather than of lanes read, so the clocks
    # at the ends are still where the retiming expects them.
    clocked = None
    if timed is not None and tracks[0] is not None and tracks[-1] is not None:
        # The page row each lane starts on: the same crop, no aperture passes.
        starts, ends_at = [], []
        for b, t in zip(lanes, tracks):
            if t is None:
                starts.append(None)
                ends_at.append((np.nan, np.nan))
                continue
            rows, col = lane_centroid(ink, b[0], b[1], span, drift, 0, sticky,
                                      absolute=True)
            starts.append(rows[0])
            # Lane-wide columns lean on the neighbours; the track does not, and
            # lacks only where its lane is, which their difference says.
            off = col - t
            col = t + np.interp(np.arange(len(t)), [100, len(t) - 101],
                                [np.median(off[:200]), np.median(off[-200:])])
            ends_at.append(ink_ends(ink, rows[0], col))
        clocked = clock_rows(tracks, starts, [b[1] for b in lanes], sr, ends_at)
    if clocked:
        timed.append(clocked[1])

    song, holes = [], []
    for i, ((x0, _), t) in enumerate(zip(lanes, tracks)):
        for _ in range(int(round((x0 - lanes[i - 1][0]) / span)) - 1 if i else 0):
            holes.append(len(song))
            song.append(np.zeros(sr))
        if t is None:
            holes.append(len(song))
            song.append(np.zeros(sr))
        elif clocked:
            # The clocks can put a lane's end a few rows past its ink, and the
            # row the ink dies on reads anywhere: held to the join it clicks.
            # fmax and fmin pass over the NaN of a torn end.
            first, last = np.subtract(ends_at[i], starts[i]) + (.5, -.5)
            rows = np.fmin(np.fmax(clocked[0](i), first), last)
            song.append(np.interp(rows, np.arange(len(t)), t))
        else:
            song.append(resample(t, sr))
    if holes:
        shown = ", ".join(str(h + 1) for h in holes[:8])
        print(f"second{'s' if len(holes) != 1 else ''} {shown}"
              f"{' ...' if len(holes) > 8 else ''} of {len(song)}: no lane on "
              f"the sheet to read there -- silence in their place, so the "
              f"seconds after them stay where they belong")
    return np.concatenate(song), sr, len(song)


SHARP = 0.95    # of the printed stroke width; below this the scan was steepened


def stroke_fwhm(ink, lanes, rows=None, look=12, sample=12):
    """Width of the stroke where it is half its own height, in pixels.

    Rows are averaged about each row's OWN peak rather than about the lane's
    centre, because the stroke moves: averaged about a fixed column it would
    come back as wide as the excursion and measure the audio instead of the
    ink. Lanes are sampled across the page so one bad one cannot set it.
    """
    if rows is None:
        rows = (len(ink) // 4, len(ink) * 3 // 4)
    step = max(1, (len(lanes) - 4) // sample)
    prof = []
    for t in range(2, len(lanes) - 2, step):
        x0, x1 = lanes[t]
        crop = ink[rows[0]:rows[1], x0:x1].astype(np.float64)
        if crop.shape[1] < 2 * look + 1:
            continue
        for i, k in enumerate(crop.argmax(1)):
            if look <= k < crop.shape[1] - look:
                prof.append(crop[i, k - look:k + look + 1])
    if len(prof) < 100:
        return None
    p = np.mean(prof, 0)
    p = p - np.median(p)                       # bare paper to zero
    if p.max() <= 0:
        return None
    half = p.max() / 2
    on = np.flatnonzero(p >= half)
    lo, hi = on[0], on[-1]
    if lo == 0 or hi == len(p) - 1:
        return None
    left = lo - (p[lo] - half) / max(p[lo] - p[lo - 1], 1e-9)
    right = hi + (p[hi] - half) / max(p[hi] - p[hi + 1], 1e-9)
    return float(right - left)


def steepened(ink, lanes, stroke=STROKE, limit=SHARP):
    """Has this scan been sharpened, or its response steepened? -> note or None.

    The sheet prints its own ruler. A stroke leaves the printer STROKE pixels
    wide and can only come back WIDER: paper spreads ink and glass spreads
    light, and neither has ever narrowed a line. So a stroke that measures
    narrower than it was printed is not a property of the paper -- it is the
    scanner steepening its response, pushing the partial-coverage pixels at the
    stroke's edges towards black and towards white.

    Those pixels are the whole of the sub-pixel position, so this is the same
    damage a white point does, and it is worth a separate check because
    `retouched` cannot see it: a curve applied inside the scanner is applied
    BEFORE the value is quantised, so it leaves no comb of empty bins. Measured
    on one such scan: 1 empty bin, and a stroke 3.2 px wide out of 4.

    Measured widths, printed stroke 4 px: 4.00 on a sheet straight out of
    `print`, 4.32 to 4.59 on six scans that read between 0.956 and 0.979, and
    3.21 to 3.30 on the two that read 0.07 and 0.64 (0.97 since the clocks
    time every lane). Nothing lands between 4.00
    and 4.32, which is where the line goes.

    The width expected is STROKE flat, not scaled by anything. The stroke is
    the one thing here that does not follow the pitch: `--pitch` moves the
    lane's walls and so its excursion, `--dpi` moves the sheet's rate, and
    neither touches how wide the line is drawn. Scaling it by the pitch is the
    obvious mistake and it accuses the widest sheet in this directory of a
    defect it does not have -- sheetC_scan, pitch 76.9, reads a perfectly
    ordinary 4.4 px.

    What this does assume is a scan at the printed dpi, which the README asks
    for anyway. Scanned at half of it a 4 px stroke arrives 2 px wide and this
    will say so, which is not the worst thing wrong with such a scan.
    """
    want = stroke
    got = stroke_fwhm(ink, lanes)
    if got is None or got >= want * limit:
        return None
    return (f"the stroke measures {got:.1f} px where it was printed "
            f"{want:.1f}, and ink on paper only ever spreads. Something in the "
            f"scan is steepening the edges -- sharpening, or the scanner's own "
            f"contrast -- and the pixels it is squaring off are the sub-pixel "
            f"position itself. Rescan with every adjustment off, or on another "
            f"scanner")


def retouched(ink, comb=COMB):
    """Has this scan been through a tone curve? -> a note to print, or None.

    A scanner's own output fills its histogram: every level between paper and
    ink occurs, because the ink's edges land on every fraction of a pixel.
    Stretch that with a levels tool and the same values are spread over a wider
    range, leaving a comb of empty bins behind. Measured: 0 empty bins on a
    sheet straight out of render_page, 4 on both raw scans in this directory,
    and 128 to 133 on all four that have been retouched.

    It cannot say whether the retouching HURT, and that is not a failure of
    this check -- three attempts at measuring the harm from the image alone all
    came to nothing, and one of them ranked the ruined scan cleaner than the
    intact ones. What is known is the asymmetry. A white point that reaches
    into the ink has cost a curve read 8.6 dB (one light print; three darker
    ones lost nothing, LAB 34) and cannot be undone, a rescan costs
    a minute, and a levels tool leaves this trace whether or not it did damage.
    So the note names what was found and what to do about it, and does not
    accuse the scan of being broken.

    The crooked sheet has been through a levels tool and reads fine. This will
    say so about it, and that is the right answer: nothing here can tell it
    apart from the retouched scan that lost 8.6 dB.
    """
    top = int(ink.max())
    if top < 2:
        return None
    empty = int((np.bincount(ink.ravel(), minlength=256)[:top + 1] == 0).sum())
    if empty < comb:
        return None
    return (f"levels have been adjusted after scanning ({empty} empty "
            f"histogram bins). That may have cost nothing, or it may have cost "
            f"8 dB -- nothing in the image says which. If this read is "
            f"disappointing, rescan with every adjustment off")


# ------------------------------------------------------------------- printing

def lowpass(x, ratio, cycles=DEC_TAPS):
    """Windowed sinc cutting at `ratio` of Nyquist, as long as the ratio needs.

    The length is the whole of it. A kernel is worth the number of cycles of
    its own cutoff it holds, not the number of samples: 33 samples is eight
    cycles at half Nyquist and two and a half at a sixth of it. Fixed at 33 and
    asked to take 44.1 kHz down to 6780, it drops 3.1 dB at 3 kHz -- worse than
    the box it replaced, which dropped 1.8. Scaled, the same kernel is flat to
    0.2 dB there, and the whole of a 5.3 million sample file costs 0.32 s
    against 0.16.

    The output is as long as the INPUT, which "same" does not promise: numpy
    returns max(len(x), len(h)) under that name, so a clip shorter than the
    kernel came back longer than it went in -- 20 samples filtered at half
    Nyquist came back as 65 -- and to_rate, which then read the length after
    filtering to lay out the new grid, then stretched a clip of 20 samples
    across 65 samples of time. The whole convolution is taken instead and the
    input's own length cut out of the middle of it, which is what "same" does
    anyway wherever the signal is the longer of the two.
    """
    t = int(np.ceil(cycles / ratio))
    h = np.sinc(np.arange(-t, t + 1) * ratio) * np.hanning(2 * t + 1)
    return np.convolve(x, h / h.sum(), "full")[t:t + len(x)]


def to_rate(signal, sr, rate):
    """Resample by cutting or padding the spectrum: flat to the new Nyquist.

    Anything above the sheet's Nyquist would fold down into the audio, so it
    has to go before the samples do. Nothing below it may be touched: this
    used to end in np.interp, which dulls the top of the band, and a scorer's
    reference dulled like that resembles the blurred paper it is judging. It
    flattered every scan whose rate was not the wav's by 0.85 to 1.9 dB, and
    not all of them alike (LAB 32).

    The FFT takes the clip for a loop, so a jump from its last sample to its
    first rings for a few samples at either end; align() cuts those off.
    """
    if rate == sr:
        return signal
    n = int(round(len(signal) * rate / sr))
    if n < 2:
        return np.asarray(signal)[:n]
    return np.fft.irfft(np.fft.rfft(signal)[:n // 2 + 1], n) * n / len(signal)


def align(a, b, lag=8, steps=32):
    """-> (r, a, b): the read `a` slid onto the reference `b`, both cut to n.

    Whole samples first, searched both ways: print and scan fade the ink's
    first row into the paper, so a read sits a sample or two LATE, and that is
    taken out by advancing the read, not the reference. One-sided, it cost
    sheetB 4.8 dB and sheetC 10.4 of what was being read as paper.

    Then a fraction of a sample, on a grid of 1/steps: a read lands up to half
    a sample off its wav, a constant 70 us nobody hears, and at rows 1 that
    half sample cost up to 2.4 dB of r and most of the spread between scans of
    one sheet (LAB 29.9). The shift is exact (a phase ramp across the FFT);
    its wrap-around lands in the `lag` margin that is cut off anyway. Padded to
    a power of two, because a read's own length can be nearly prime and 32
    transforms of it took 8 s of a 10 s score.
    """
    n = min(len(a), len(b)) - 2 * lag
    b = b[lag:lag + n]
    rs = [np.corrcoef(a[lag + d:lag + d + n], b)[0, 1]
          for d in range(-lag, lag + 1)]
    d = int(np.argmax(rs)) - lag
    size = 1 << (len(a) - 1).bit_length()
    spec, f = np.fft.rfft(a, size), np.fft.rfftfreq(size)
    best, out = max(rs), a[lag + d:lag + d + n]
    for frac in np.arange(-steps // 2, steps // 2 + 1) / steps:
        if frac:
            x = np.fft.irfft(spec * np.exp(2j * np.pi * f * (d + frac)),
                             size)[lag:lag + n]
            r = np.corrcoef(x, b)[0, 1]
            if r > best:
                best, out = r, x
    return best, out, b


def paper_mm(paper):
    """Sheet size in mm, by name or as WxH."""
    if paper in PAPER:
        return PAPER[paper]
    try:
        w, h = (float(v) for v in paper.lower().split("x"))
    except ValueError:
        raise SystemExit(f"paper: give one of {', '.join(PAPER)} or WxH in mm")
    return w, h


def mm_px(mm, dpi):
    return int(round(mm / 25.4 * dpi))


def sheet_px(paper, dpi, margin):
    """Printable area in pixels: the paper less the margin the printer eats."""
    w, h = paper_mm(paper)
    return mm_px(w - 2 * margin, dpi), mm_px(h - 2 * margin, dpi)


def lanes_that_fit(width, pitch, edge=None):
    """Seconds a sheet holds: its width less the blank edges."""
    edge = pitch if edge is None else edge
    return int((width - 2 * edge) // pitch)


def capacity(paper, dpi, margin, pitch, rows=1, pilot=True):
    """What a sheet holds: seconds of audio, and the rate it holds them at.

    Also the two numbers the layout needs and `holds` does not print: the blank
    edge the outermost lane needs, and whether the clocks fit. Both commands
    come through here, so what `holds` promises is what `print` lays out.

    The sheet's own margin is the blank the outermost lane wants, so only what
    the margin falls short of a pitch has to be drawn as well. At any sane
    margin that is nothing, and the two pitches it used to cost come back as
    two more seconds on the sheet.
    """
    # A lane narrower than the stroke plus its clearance has no room left to
    # swing in: amp goes to zero and then negative, which prints the sound
    # inverted and unreadable rather than failing. Checked here so that `holds`
    # cannot promise seconds `print` will refuse to lay out.
    if (pitch - STROKE) / 2 - MARGIN < 1:
        raise SystemExit(f"pitch: {pitch:g} px leaves no excursion; "
                         f"needs more than {STROKE + 2 * MARGIN + 2:g}")
    width, rate = sheet_px(paper, dpi, margin)
    edge = max(0.0, pitch - mm_px(margin, dpi))
    fits = lanes_that_fit(width, pitch, edge)
    pilot = bool(pilot and PILOT and fits > 3)
    fits -= 2 * pilot            # a clock takes a lane like any other second
    return fits / rows, rate, edge, pilot


def pilot_lane(rate, per=PILOT):
    """One lane of a plain tone, to be read back as the sheet's own clock.

    A whole number of cycles in the lane, so the lane begins and ends on the
    same phase and the reader can find the tone in a single FFT bin without
    being told which.

    Half the lane's swing, not all of it: the phase is measured against the
    scan's own noise, so more amplitude is more precision -- but a full-swing
    tone crosses the lane in a couple of rows, which is the one thing print and
    scan render worst, and the precision is wanted exactly there.
    """
    cycles = max(1, round(rate / per))
    return PILOT_AMP * np.sin(2 * np.pi * cycles * np.arange(rate) / rate)


def do_holds(args):
    """What a sheet holds, asked without an audio file to ask it about.

    Seconds AND Hz, because they are the same sheet: its printable height in
    pixels IS the rate, and --pitch is pixels too, so a finer dpi buys more of
    both and a narrower lane in mm. "120 seconds" alone is not an answer.
    """
    rows = int(args.rows or 1)
    secs, rate, _, pilot = capacity(args.paper, args.dpi, args.margin_mm,
                                    args.pitch, rows)
    paper_w, paper_h = paper_mm(args.paper)
    print(f"{args.paper} {paper_w:g}x{paper_h:g} mm = "
          f"{mm_px(paper_w, args.dpi)}x{mm_px(paper_h, args.dpi)} px at "
          f"{args.dpi} dpi, margin {args.margin_mm:g} mm, "
          f"pitch {args.pitch:.1f} px = {args.pitch * 25.4 / args.dpi:.2f} mm"
          + (f", {rows} rows a sample" if rows > 1 else ""))
    if secs < 1:
        raise SystemExit("holds: nothing fits on that sheet")
    print(f"  {secs:g} s at {rate} Hz a sheet, "
          f"clocks {'yes' if pilot else 'no -- not enough lanes to spare two'}")
    if args.seconds:
        sheets = int(np.ceil(args.seconds / secs))
        print(f"  {args.seconds:g} s of audio -> {sheets} "
              f"sheet{'s' if sheets != 1 else ''}")


def do_print(args):
    signal, sr = read_wav(args.audio)
    # Scaled by the same high percentile write_wav() reads back with, not by
    # the peak. The excursion IS the carrier -- a sample is where the stroke
    # sits across its lane -- so a source whose peak is one click prints every
    # other sample as a fraction of the lane it could have had, and the sheet
    # comes back quiet for a reason no scan of it can show. Measured through
    # the scan model (box blur 5, noise 10/255), against audio carrying one
    # click at full scale over music at 0.15: r 0.8953 by the peak, 0.9317 by
    # the percentile, which is 2.1 dB for a defect the eye cannot see on the
    # sheet. Clean and full-swing audio move by 0.0004, downwards, which is
    # the clipping this costs.
    #
    # HEADROOM is the read side's own number and is measured there: a healthy
    # file's peak sits 1.19 to 1.46 above its 99.9th percentile, so 1.3 clips
    # 0.00% of music and only the click.
    scale = full_scale(signal)
    signal = np.clip(signal / scale, -1.0, 1.0) if scale else signal * 0.0
    over = float(np.mean(np.abs(signal) >= 1.0))
    if over > 0.0005:
        # Audio compressed hard enough that its 99.9th percentile is nearly its
        # peak is the one case this rule costs something, so it is said. Below
        # that it is the click the rule is for.
        print(f"NOTE: {over:.2%} of the samples print at the edge of their "
              f"lane and are flattened there -- this audio is compressed hard "
              f"enough that its 99.9th percentile is nearly its peak")
    pitch = args.pitch
    # Rows per sample. Everything below counts in ROWS -- a lane is `rate` rows
    # whatever happens -- and the audio is simply resampled `rows` times as
    # dense, so a lane holds 1/rows of a second and the ink moves half as far
    # per row at 2. Nothing else in the layout knows about it.
    rows = int(getattr(args, "rows", 1) or 1)
    # Not on the command line: the project's own table prices the clocks at
    # 1.6% of the sheet for 4.0-14.4 dB, so there is no sane reason to decline
    # them. The selftest still prints clockless sheets through here.
    secs, rate, edge, pilot = capacity(args.paper, args.dpi, args.margin_mm,
                                       pitch, rows,
                                       getattr(args, "pilot", True))
    per_sheet = round(secs * rows)
    paper_w, paper_h = paper_mm(args.paper)
    sheet_w, sheet_h = mm_px(paper_w, args.dpi), mm_px(paper_h, args.dpi)
    signal = to_rate(signal, sr, rate)[int(args.start * rate):]
    if rows > 1:
        # A straight line between samples, not to_rate's sinc: that was printed
        # and scanned, and is neutral on paper (LAB 31.10). Every original
        # sample lands ON a row, so taking every `rows`-th returns it untouched.
        signal = np.interp(np.arange(len(signal) * rows) / rows,
                           np.arange(len(signal)), signal)
    if per_sheet < 1 or not len(signal):
        raise SystemExit("nothing to print")

    if sr != rate:
        # Flat to the top of the band (to_rate). Said anyway, because nothing
        # in prep*.bat meets it -- they hand over `rate -v 6780` already -- and
        # a resample the reader cannot see is worth one line on the way past.
        #
        # The sheet's AUDIO rate is `rate`, whatever --rows says: a lane is
        # `rate` rows either way, and at two rows a sample it holds half a
        # second of `rate` Hz rather than a whole second of twice it -- which
        # is what do_read says back about the same sheet, and what cut_lanes
        # names against the ROW rate a strip reader needs. This line used to
        # name `rate * rows` throughout: the wrong Hz, and a sox command
        # that handed the next run a file to resample again. What is resampled here is audio, so what
        # is named here is the audio rate.
        print(f"  NOTE: {args.audio} is {sr} Hz and this sheet holds {rate}; "
              f"resampled here. "
              f"`sox in.wav -r {rate} out.wav rate -v {rate}` "
              f"is the same job done by a resampler")
    lanes_wanted = int(np.ceil(len(signal) / rate))
    sheets = int(np.ceil(lanes_wanted / per_sheet))
    base = (args.out or args.audio.rsplit(".", 1)[0]).removesuffix(".png")
    print(f"{args.audio}: {lanes_wanted / rows:g} s at {rate} Hz, "
          f"{per_sheet / rows:g} per sheet "
          f"-> {sheets} sheet{'s' if sheets != 1 else ''}")
    print(f"  {args.paper} {paper_w:g}x{paper_h:g} mm = {sheet_w}x{sheet_h} px "
          f"at {args.dpi} dpi, margin {args.margin_mm:g} mm, "
          f"pitch {pitch:.1f} px = {pitch * 25.4 / args.dpi:.2f} mm, "
          f"clock {'yes' if pilot else 'no'}"
          + (f", {rows} rows a sample" if rows > 1 else ""))

    # STROKE, MARGIN and APERTURE are in PIXELS, and --dpi does not touch them:
    # a sheet printed at another resolution keeps its pixel geometry and
    # changes its physical one. The only geometry that has been on paper here
    # is 600 dpi -- an 0.17 mm stroke in a 1.64 mm lane, which came back off a
    # flatbed at 0.78 to 0.94. Half that stroke is not a smaller version of the
    # same format: an inkjet lays 0.085 mm down intermittently and a scanner
    # reads what is left as grey. Nothing downstream says so -- a sheet at 1200
    # dpi that never leaves the computer still reads back at 0.9991, which is
    # the whole reason this is printed here and not left to the bench.
    stroke_mm = STROKE * 25.4 / args.dpi
    if stroke_mm < 0.15:
        scale = args.dpi / DPI
        print(f"  NOTE: {stroke_mm:.3f} mm of stroke, against the 0.17 mm this "
              f"format has been printed and scanned at. STROKE, MARGIN and "
              f"APERTURE are pixels and do not follow --dpi; STROKE "
              f"{STROKE * scale:.0f} and --pitch {pitch * scale:.0f} would keep "
              f"the sheet the size it is at {DPI} dpi")

    for i in range(sheets):
        chunk = signal[i * per_sheet * rate:(i + 1) * per_sheet * rate]
        lanes = int(np.ceil(len(chunk) / rate))
        if lanes < 2:
            # A sheet is segmented by its own periodicity and one lane has
            # none: the estimator searches from two periods up, so a single
            # lane is not an answer it can give. Silence is cheaper than a
            # sheet nothing can read.
            lanes = min(2, per_sheet)
        # A lane is a whole second whatever happens, so the tail is padded with
        # silence -- a straight stroke down the middle of its lane.
        chunk = np.pad(chunk, (0, max(0, lanes * rate - len(chunk))))
        held = lanes             # seconds of sound; the clocks are not seconds
        if pilot:                # one at each end, bracketing the field
            # In SAMPLES the clocks are always PILOT and PILOT_END; on paper
            # they come out `rows` times longer, and that is the only place a
            # sheet says how fast it was printed.
            chunk = np.concatenate([pilot_lane(rate, PILOT * rows), chunk,
                                    pilot_lane(rate, PILOT_END * rows)])
            lanes += 2

        edges = lay_out(chunk, rate, lanes, pitch, 0.0, edge=edge)
        width = int(np.ceil(max(r.max() for _, r in edges) + edge))
        # The file is the sheet, not the ink on it: the lanes are laid into a
        # page of the full paper size, centred, so the margin is white paper in
        # the image itself. Printed at 100% there is then nothing to line up by
        # hand, and nothing to wonder about when the ink is narrower than the
        # sheet -- a nine-second tail is still a sheet of A4.
        page = np.zeros((sheet_h, sheet_w), np.float32)
        y, x = (sheet_h - rate) // 2, (sheet_w - width) // 2
        page[y:y + rate, x:x + width] = render_page(edges, width)
        out = f"{base}_{i + 1:02d}.png" if sheets > 1 else f"{base}.png"
        Image.fromarray(255 - np.round(page * 255).astype(np.uint8)).save(
            out, dpi=(args.dpi, args.dpi))
        # The margin asked for is a minimum: the lanes are a whole number, the
        # sheet is not, and the remainder is split between the two sides.
        print(f"  {out}: {held} lane{'s' if held != 1 else ''}, "
              f"seconds {args.start + i * per_sheet / rows:g}-"
              f"{args.start + (i * per_sheet + held) / rows:g}, "
              f"ink {width}x{rate} px = "
              f"{width * 25.4 / args.dpi:.0f}x{rate * 25.4 / args.dpi:.0f} mm, "
              f"margins {x * 25.4 / args.dpi:.1f} mm sides, "
              f"{y * 25.4 / args.dpi:.1f} mm ends")


# -------------------------------------------------------------------- reading

def pilot_bin(lane, slack=PILOT_SLACK, rows=None):
    """The clock's bin, printed rate and rows per sample, or None if not a clock.

    -> (k, per, rows). `rows` is the sheet's own speed, and this is the only
    place it is measured: nothing else on a sheet says how many rows a sample
    was given. Given, it is taken as said and only the clock's rate is asked,
    which is how end_clocks() tries 3 and 4 -- see CLOCK_ROWS.

    Two tests, and the second one is the one that works. A tone is a single bin
    and a second of music is not -- but the trace of a curve lane is not audio,
    it is a position, and its slow wander dominates everything: on an early
    test scan the peak bin of every music lane is bin ONE, holding up to 73% of
    the trace on its own. An energy test alone passed all 41 lanes sampled as
    clocks.

    So the bin has to be where the format put it: PILOT or PILOT_END samples
    to the cycle, times ROWS rows to the sample -- 20, 32, 40 or 64 rows,
    whichever is nearer in log. The ladder is what sets the slack: its closest
    pair is 1.25 apart, so PILOT_SLACK is half of that and can be no more. It
    is still four times the worst scale error a scan here has shown and two
    orders of magnitude clear of the wander. Bin 1 against a clock at bin 206
    is not a close call, and neither is telling the two clocks apart: they sit
    a ratio of 1.6 from each other and a scan's scale error is under a percent.
    Which rate this lane carries is what pilot_retime reads the sheet's
    orientation from; which rung it sits on is the sheet's speed.

    A line comes off first, not just the mean. On a sheet that never left the
    computer the wander is flat enough that the mean is enough; on a real scan
    the page is skewed, and the skew puts a ramp down the clock's trace -- 18
    px of it on the crooked sheet, against a tone of 7 px rms. A ramp is not a
    tone, but its energy is all in the low bins, so the peak lands on bin 1 and
    the energy test fails, so every clock on the crooked sheet read as music
    and the sheet came back untimed. The skew is geometry, never signal, and
    comes off here.
    """
    n = len(lane)
    t = np.arange(n)
    P = np.abs(np.fft.rfft(lane - np.polyval(np.polyfit(t, lane, 1), t))) ** 2
    k = int(np.argmax(P[1:])) + 1
    if not PILOT:
        return None
    per, rows = min(((p, m) for p in (PILOT, PILOT_END)
                     for m in ((rows,) if rows else CLOCK_ROWS)),
                    key=lambda c: abs(np.log(n / (k * c[0] * c[1]))))
    if not 1 / slack <= n / (k * per * rows) <= slack:
        return None
    return ((k, per, rows) if P[max(k - 2, 0):k + 3].sum() >= 0.5 * P.sum()
            else None)


def pilot_timebase(lane, periods=1, rows=None):
    """Timing error per sample, in samples, from a lane carrying one tone.

    -> (the error, the clock's printed rate, the sheet's rows per sample),
    or None if not a clock.

    A scanner does not advance one row per row. Its carriage ripples, and every
    lane on the sheet is sampled on the same rippling clock: measured against
    the audio that was printed, the lanes of a scan agree with each other about
    the ripple at 0.80, which is what a shared time base looks like and audio
    does not.

    How much of it there is varies by the day. The crooked sheet's two clocks
    read 1.01 and 1.42 samples rms, the rippled sheet's 1.38 and 9 samples peak
    to peak. What the clocks are worth in all is in the table at the top.

    Nothing on a finished sheet without clocks can measure it. The ripple is
    purely vertical, so it leaves no horizontal signature: across a scan the
    printed field's own width holds to 0.020%, which is ten times too steady to
    explain a ripple of several samples, and the ink per row moves with the
    audio rather than the carriage. A sheet that carries no clock cannot be
    retimed, and this returns None rather than guessing.

    Do not size this correction with a stand-in clock -- a music lane of known
    content used as if it were one. That measures the ripple against audio the
    reader already has, where a printed clock is measured against nothing and
    puts its own noise into the correction. Tried here, the stand-in promised
    two and a half times what the printed clock delivered.

    Quadrature demodulation, the ordinary way to read wow off a pilot tone:
    the tone is shifted to DC, smoothed over whole periods -- which nulls the
    image at twice the tone exactly -- and what is left of the phase is the
    clock's own error.

    One period of smoothing, not several. The smoothing is a boxcar over the
    thing being measured, and the ripple is not slow: on a scan here it runs
    to 30 cycles down the sheet, where four periods of boxcar already cost
    half the amplitude. One period nulls the image just as exactly and takes 3%
    off instead.
    """
    got = pilot_bin(lane, rows=rows)
    if got is None:
        return None                      # no single tone: this is audio
    k, per, rows = got
    # The same line pilot_bin takes off to FIND the clock has to come off to
    # MEASURE it. A skew ramp is not nulled by the boxcar below -- it lands
    # beside the null, not on it -- and it drags the answer: against a ripple
    # drawn at 30 cycles down the sheet, the 32 clock recovers it at 0.996
    # detrended and 0.928 with the crooked sheet's 18 px of ramp left in.
    t = np.arange(len(lane))
    x = lane - np.polyval(np.polyfit(t, lane, 1), t)
    n = len(x)
    z = x * np.exp(-2j * np.pi * k * np.arange(n) / n)
    m = max(2, int(round(periods * n / k)))
    z = box1d(z.real, m, 0) + 1j * box1d(z.imag, m, 0)
    j = np.unwrap(np.angle(z)) * n / (2 * np.pi * k)
    return j - j.mean(), per, rows       # a constant is a delay, not a ripple


def clock_cycles(lane, k):
    """-> (rows, cycles the clock has run at each, cycles a row).

    pilot_timebase's demodulation with the absolute phase kept, and counted in
    the lane's own rows. The cycle at each end is where the boxcar leans on
    padding, and past the ink there is nothing to measure: both are the straight
    line, carried on from the last good row.
    """
    n, m = len(lane), max(2, int(round(len(lane) / k)))
    t = np.arange(n)
    x = lane - np.polyval(np.polyfit(t, lane, 1), t)
    z = x * np.exp(-2j * np.pi * k * t / n)
    z = box1d(z.real, m, 0) + 1j * box1d(z.imag, m, 0)
    # +1/4: demodulated, a sine sits a quarter cycle behind a cosine
    c = k * t / n + np.unwrap(np.angle(z)) / (2 * np.pi) + 0.25
    t, c = t[m:-m], c[m:-m]
    slope = np.polyfit(t, c, 1)[0]
    rows = np.arange(-n // 20, n + n // 20)
    return rows, (np.interp(rows, t, c) + slope * (np.minimum(rows - t[0], 0)
                                                  + np.maximum(rows - t[-1], 0))), slope


def fit_edge(x, v, deg):
    """A curve through one end of every lane, blind to the lanes torn there.

    Started from the median slope over all pairs, not from least squares: the
    clocks are the outermost lanes, and a torn one there tips a fitted line by
    enough to lose a whole cycle.
    """
    a, b = np.triu_indices(len(v), 1)
    slope = np.median((v[b] - v[a]) / (x[b] - x[a]))
    fit = slope * x + np.median(v - slope * x)
    for _ in range(8):
        off = np.abs(v - fit)
        keep = off <= max(3 * np.median(off), 1.0)
        fit = np.polyval(np.polyfit(x[keep], v[keep], deg), x)
    return fit


def ink_ends(ink, first, col, reach=14, half=5):
    """The rows a lane's ink begins and ends on, to a fraction, NaN if torn.

    `first` is the page row the lane was cut from and `col` the stroke's column
    in each row after it. Where a lane's ink counts as begun is the first row
    with any of it, which a speck or a faint row moves by a row or two; where
    the stroke reaches half of its own ink moves by neither, and two scans of
    one sheet agree on it to 0.2 of a row.
    """
    out = []
    for step, at in ((1, 0), (-1, len(col) - 1)):
        k = at + step * np.arange(-reach, 28)     # from off the ink, inwards
        c = np.round(col[np.clip(k, 0, len(col) - 1)]).astype(int)
        y = first + k
        dark = np.zeros(len(k))                   # past the crop is paper
        for j in np.flatnonzero((y >= 0) & (y < len(ink))):
            dark[j] = ink[y[j], max(c[j] - half, 0):max(c[j] + half + 1, 0)].sum()
        level = np.median(dark[reach + 8:]) / 2
        up = np.flatnonzero((dark[:-1] < level) & (dark[1:] >= level))
        if not len(up):
            out.append(np.nan)
            continue
        j = up[0]
        out.append(y[j] + step * (level - dark[j]) / (dark[j + 1] - dark[j]))
    return out


def end_clocks(tracks):
    """pilot_bin() of the first track and of the last, None if not two clocks."""
    for m in (None, *(r for r in ROWS if r not in CLOCK_ROWS)):
        bins = [pilot_bin(tracks[e], rows=m) if tracks[e] is not None else None
                for e in (0, -1)]
        if all(bins):
            return bins
    return None


def clock_rows(tracks, starts, x, sr, ends_at):
    """Which rows of each lane hold its samples, by the two clocks alone.

    -> (a function: lane number -> sr rows, counted from the lane's own first;
    the ripple taken out, in samples rms), or None if the ends are not two
    clocks that agree on how tall the sheet is.

    resample() stretches each lane between the ends of its OWN ink, so a lane
    whose first strokes did not print is stretched to cover them, and a clock
    read that way has lost cycles: 210 on a sheet printed with 212. The clocks
    say where a sample is without asking the ink. Each one's phase gives the
    row of every sample at its own edge of the page, and a lane in between sits
    in between. 61 scans: +1.2 dB in the median, LAB 33.

    `starts` is the page row each track begins on, `x` where its lane lies,
    `ends_at` the (first, last) row of its ink from ink_ends().
    """
    bins = end_clocks(tracks)
    if not bins:
        return None
    live = np.array([i for i, t in enumerate(tracks) if t is not None])
    at = (np.asarray(x, float) - x[0]) / (x[-1] - x[0])
    first = np.array([starts[i] for i in live], float)
    last = first + [len(tracks[i]) for i in live]
    top, bottom = fit_edge(at[live], first, 1), fit_edge(at[live], last, 1)

    # The lane was drawn with a whole number of cycles, and which number is
    # settled by both clocks at once: 339.57 rounds to 340 on its own, beside a
    # 212.33 it can only be 339.
    got = [clock_cycles(tracks[e], b[0]) for e, b in zip((0, -1), bins)]
    said = [g[2] * (bottom[e] - top[e]) for g, e in zip(got, (0, -1))]
    def miss(pair):
        a, b = np.log(pair[0] / said[0]), np.log(pair[1] / said[1])
        return abs(a - b) + max(abs(a), abs(b))
    whole = min(((a, b) for a in (int(said[0]), int(said[0]) + 1)
                 for b in (int(said[1]), int(said[1]) + 1) if a and b), key=miss)
    if miss(whole) > CLOCK_MISS:
        print("the two clocks do not agree on how tall the sheet is, so every "
              "lane is timed by its own ink instead")
        return None

    # A lane's first sample is on its first row and its last is a row short of
    # the full turn; upside down it is the other way about.
    turned, _ = clock_order([b[1] for b in bins], "read")
    g = (np.arange(sr) + turned) / sr
    ends, ripple = [], []
    for e, (rows, cycles, _), n in zip((0, -1), got, whole):
        rows = rows + starts[e]
        zero = round(float(np.interp(top[e], rows, cycles)))
        # Never backwards: a blot on a clock may stall time, not reverse it.
        ends.append(np.interp(zero + g * n, np.maximum.accumulate(cycles), rows))
        ripple.append(ends[-1] - np.polyval(np.polyfit(g, ends[-1], 1), g))

    # Two clocks make a straight line and printers do not draw one: the ends of
    # the lanes bow across the page, by 7 to 8 rows on one laser here and by 1
    # to 2 on the rest, and seldom alike at the top and the bottom -- so time
    # slopes inside every lane away from the clocks. LAB 38.
    bow = np.zeros((2, len(at)))
    for k, v in enumerate(np.array(ends_at, float).T):
        ok = np.isfinite(v)
        if ok.sum() > len(v) / 2:
            v, u = v[ok], at[ok]
            line = np.polyval(np.polyfit([0, 1], [e[-k] for e in ends], 1), u)
            b = fit_edge(u, v - line, 2)
            b -= b[0] + (b[-1] - b[0]) * (u - u[0]) / (u[-1] - u[0])
            bow[k] = BOW * np.interp(at, u, b)

    def rows_of(i):
        return ((1 - at[i]) * ends[0] + at[i] * ends[1]
                + (1 - g) * bow[0][i] + g * bow[1][i] - starts[i])
    return rows_of, float(np.mean(ripple, axis=0).std())


def retime(song, sr, j, j_end=None):
    """Resample every lane off the clock the sheet came with.

    With `j_end`, the two clocks are read as the ends of a straight line and
    each lane is retimed off its own point on it, rather than off the average
    of the two. That is not a refinement of the average, it is the answer to
    what the two clocks disagree about: on the crooked sheet they correlate at
    0.61 raw and 0.82 once each one's own line comes off, so the wiggle is
    shared and the trend is not -- -1.24 samples across the left clock's lane
    against +1.63 across the right. A carriage rippling vertically cannot do
    that; the sheet's own geometry can, and it varies across the page by
    definition.

    Worth +0.9 dB over the average on sheetD_scan3, +0.2 on sheetB_scan and
    nothing on 01.png, and it costs nothing: the clocks are lanes 0 and
    n - 1, so the line between them is already measured.
    """
    t = np.arange(sr)
    nl = len(song) // sr
    out = []
    for k in range(nl):
        jk = j if j_end is None or nl < 2 else (1 - k / (nl - 1)) * j + (k / (nl - 1)) * j_end
        out.append(np.interp(np.clip(t - jk, 0, sr - 1), t, song[k * sr:(k + 1) * sr]))
    return np.concatenate(out)


def thin(song, sr, rows, air=None):
    """One sample per `rows` printed rows: filtered, then lane by lane.

    The filter is the whole point of printing more than one row to a sample,
    not a detail of the thinning: at 2 rows the audio uses the bottom half of
    the sheet's band and the top half is nothing but scan, and dropping every
    other row without filtering folds all of that straight down into the audio
    -- which is exactly the noise the format just paid half a sheet to get
    away from.

    Filtered across the whole read and sliced per lane afterwards, so a lane
    holds a whole number of samples whatever rate the scan came back at. The
    filter DOES reach across a lane join, by about eight samples either side,
    and that is the point rather than a leak: a join is continuous audio and
    not a boundary, so filtering each lane on its own would invent an edge the
    paper does not have and taper the last samples of every second towards
    zero. Only the two ends of the whole read see the filter's own edge.
    Measured, the choice is free either way -- per lane and across the join
    both score 25.04 dB on a digital two-row sheet -- so it is made on what is
    right rather than on decibels.

    What the filter takes out is appended to `air`, a list, at two samples to
    each one returned -- see `read --air`.
    """
    if rows < 2:
        return song
    # `keep` is a floor, so on a scan whose lanes are not a whole number of
    # samples tall the rows left over are not dropped but shared out: the read
    # is first resampled to lanes that are. Dropped, they skew time inside every
    # lane by up to half a sample at two rows and jump back at the join, and
    # whether they did hung on how the sheet lay on the glass (LAB 37).
    # Callers take the rate as `(sr // rows) * rows`.
    keep = sr // rows
    if sr % rows:
        song, sr = to_rate(song, sr, keep * rows), keep * rows
    filtered = lowpass(song, 1 / rows)
    if air is not None:
        # Eased before the filter: a step between lanes is mostly treble, and
        # on a laser sheet it stood 8 dB over the paper twice a second.
        eased = declick(song, range(sr, len(song), sr), DECLICK)
        top = eased - lowpass(eased, 1 / rows)
        # On a laser sheet the steep strokes leave lone jumps in it, heard as a
        # crackle: held to 4 sigma of the band, sigma being median / 0.6745.
        cap = 4 * np.median(np.abs(top)) / 0.6745
        top = np.clip(top, -cap, cap)
        air.append(to_rate(top - lowpass(top, 1 / rows), sr, 2 * keep))
    return np.concatenate([filtered[k * sr:k * sr + keep * rows:rows]
                           for k in range(len(song) // sr)])


def level(song, sr, win=BASELINE):
    """Take each lane's own slow wander off, `win` rows wide, before the join.

    A lane is read a fraction of a pixel to one side of its neighbour, and
    highpass() on the joined signal averages across that step: it leaves half
    of it on either side, dying out over half a window. So the average is cut
    short at the lane's own ends. One scan of each of 62 sheets of paper: every one
    gains, 0.03 to 0.71 dB. A window of 201 gains 0.03 more and takes 4 dB off
    a 40 Hz bass, which this one leaves alone.
    """
    win = min(win, sr) | 1
    bell = np.hanning(win + 2)[1:-1]
    mean = lambda x: np.convolve(x, bell)[win // 2:win // 2 + sr]
    full = mean(np.ones(sr))
    return np.concatenate([x - mean(x) / full for x in song.reshape(-1, sr)])


def clock_order(rates, verb):
    """Which way up the sheet lay, from what its two end clocks read back.

    -> (turned, what to say about it, or None). `rates` is the printed rate of
    the head clock and of the tail one, either of them None where that end did
    not read as a clock; `verb` is what the caller does to a sheet, "read" or
    "cut", since the answer to a sheet that cannot say is to do it again
    turned.

    One rule, one place, because there are two readers and they turn different
    things: paper_sound turns the AUDIO -- reversing the signal and its sign IS
    the 180 degree turn, lane order, time and excursion in one stroke -- and
    cut_lanes turns the IMAGE and segments it again. Two mechanisms that must
    never disagree about WHETHER the sheet was turned, because a sheet played
    backwards is the one fault on this format that every other measurement
    reports as fine.

    Turned on TWO clocks reading in the wrong order and on nothing less. One
    clock is not evidence, however tempting it looks: pilot_bin takes any lane
    whose trace is a tone within an octave of a clock's rate, and an audio lane
    can be one -- a clockless sheet here reads [None, 20], its last second
    being a 24 Hz sine in a 400-sample lane. Acting on that alone turns a whole
    sheet back to front on the strength of one held note.

    Two clocks at the SAME rate cannot say either -- that sheet was printed
    before the rates differed -- and that is worth saying out loud rather than
    treating as a quiet no. 04.png here is such a sheet: it reads 0.005
    against the audio that went onto it the way it was scanned and 0.597
    turned, and neither number is visible from inside.
    """
    if list(rates) == [PILOT_END, PILOT]:
        return True, None
    if rates[0] is not None and rates[0] == rates[1]:
        return False, (f"both clocks are the {rates[0]}-sample one, so this "
                       f"sheet cannot say which way up it lay -- it was "
                       f"printed before the two rates differed. If it plays "
                       f"backwards, {verb} it again with --upside-down")
    return False, None


def pilot_retime(song, sr, n, pilot=True, rows=None, timed=None, air=None):
    """Retime a read off its clock lanes and cut them off the ends.

    `timed` is the list read_curves_page was given: not empty, the lanes are on
    the clocks' time already and only the turn, the speed and the cut are left.
    What pilot_timebase still finds on such a sheet is its own error at the ends
    of a lane, up to 0.3 samples on one that never left the computer. `air` is
    thin()'s.

    -> (song, lanes, per-clock timebases, turned, rows per sample). `rows`
    overrides what the clocks say about the sheet's speed, and is the only way
    to read a thin sheet whose clocks are gone -- nothing else on a sheet says
    how many rows a sample got. Anything that scores or
    plays a read goes through here, not just do_read: a clocked sheet read
    without it comes back a whole lane late, with a clock in place of the
    first second, and correlates at zero against the file that was printed.

    The two clocks are printed at different rates -- PILOT samples a cycle on
    the left, PILOT_END on the right -- because in every other respect a sheet
    is symmetric under a 180 degree turn, and which way up it went on the
    glass used to be the one thing it could not say. Reading them back in the
    wrong order means the sheet lay upside down, and the turn is applied to
    the read itself: reversing the signal and its sign IS the 180 degree turn,
    lane order, time and excursion in one stroke. `turned` says it happened.
    Two clocks at the same rate -- a sheet printed before they differed -- say
    nothing either way, and the read is left alone.

    Two clocks are retimed against as the two ends of a line, not averaged --
    see retime(). Averaging assumes they saw the same thing and they do not:
    on sheetB_scan it scores 10.1 dB against 10.6 for the right-hand clock
    used alone, which is the average being dragged by an error it was
    supposed to cancel. Riding the line between them scores 10.3 there, and on
    sheetD_scan3 13.6 against 12.8 for the average and 11.0 for the better
    clock, with no choice made about which end to trust.
    """
    if not pilot or len(song) < 3 * sr:
        song = level(song, sr, BASELINE * (rows or 1))
        return thin(song, sr, rows or 1, air), n, [], False, rows or 1
    def ends(song):
        last = len(song) // sr - 1
        got = [(k, pilot_timebase(song[k * sr:(k + 1) * sr], rows=rows))
               for k in (0, last)]
        return [(k == last, *g) for k, g in got if g is not None]
    got = ends(song)
    # A sheet at 3 or 4 comes back with one clock or none, and a word about 2.
    # Both its ends answer when asked at its own rows, and a two-row sheet's do
    # not: its 40-row clock is 1.5 from either rung at 3.
    if rows is None and len(got) < 2:
        last = len(song) // sr - 1
        both = end_clocks((song[:sr], song[last * sr:(last + 1) * sr]))
        if both:
            rows = both[0][2]
            got = ends(song)
    rates = [None, None]
    for last, _, per, _ in got:
        rates[bool(last)] = per
    turned, said = clock_order(rates, "read")
    if said:
        print(said)
    if turned:
        song = -song[::-1]
        got = ends(song)                 # the same clocks, in the sheet's frame
    js = [j for _, j, _, _ in got]
    if not js:
        song = level(song, sr, BASELINE * (rows or 1))
        return thin(song, sr, rows or 1, air), n, js, turned, rows or 1
    if len(js) == 1:
        # One clock is the sheet saying something went wrong at the other end,
        # and it used to say it in silence. A clock is the FIRST lane and the
        # LAST, so if an end lane is gone from the grid the clock goes with it
        # -- and that is the one loss the reader cannot make up. A hole in the
        # middle leaves a gap in a regular grid and is measured from its
        # neighbours; an end has no far side to measure from, so nothing puts
        # the silence back, the read comes home a second short, and every
        # second past that end is one out while still sounding like the
        # recording. Cut sheetD_scan1 down by one lane's width and it reads 119
        # lanes, 118 seconds, and says nothing at all about the second it lost.
        #
        # It is not proof: a clock lane damaged on the paper reads as no clock
        # while its lane is still there and still counted, and 04.png here is
        # that -- one clock, and four lanes of scanner edge past it. Both
        # causes live at the same end of the sheet, which is what to say.
        end = "right" if got[0][0] else "left"
        print(f"only the {end}-hand clock read back as a clock. Either the "
              f"other clock is damaged, or the grid lost the lane it was on -- "
              f"and a lane lost off an END is not replaced with silence the way "
              f"a hole in the middle is, so the read would be a second short "
              f"and everything after it a second early. Cut the sheet with "
              f"cut_lanes.py and look at the other end")
    if not timed:
        song = retime(song, sr, js[0], js[1] if len(js) > 1 else None)
    # Cut a clock off each end that carried one, which is not always the head:
    # a sheet whose left clock is damaged, or whose grid overran on the left,
    # reads its clock at the far end -- 04.png here finds one clock and four
    # lanes of nothing past it. Cutting the head regardless throws away a
    # second of audio and leaves the clock in the read as a second of tone.
    song = song[sr * (not got[0][0]):len(song) - sr * got[-1][0]]
    # The clocks are read at full height and they are what says how many rows a
    # sample got, so the thinning is here, after them.
    #
    # It takes BOTH clocks agreeing. The two mistakes are not each other's
    # mirror: thinning a sheet that was not printed thin throws away the top
    # half of its band -- 35.8 dB to 16.7 measured -- and the wav will not
    # give it back, while reading a thin sheet as a plain one costs a `sox
    # speed` and nothing at all. One clock is one lane's word, and a plain lane
    # has passed for a clock here before (see pilot_bin), so a single clock
    # buys the cheap mistake rather than the dear one and says so.
    said = [m for *_, m in got]
    measured = said[0] if len(said) == 2 and said[0] == said[1] else 1
    if rows is None and measured == 1 and max(said) > 1:
        print(f"a clock says {max(said)} rows to the sample and that takes two "
              f"agreeing; read as 1, which is the mistake that undoes itself. "
              f"If the sheet is that, say --rows {max(said)}; one printed "
              f"with --rows 3 or 4 reads like this too, and needs it said")
    rows = measured if rows is None else rows
    song = level(song, sr, BASELINE * rows)
    return thin(song, sr, rows, air), n - len(js), js, turned, rows


def lane_joins(songs):
    """Every sample index where one lane meets the next, sheets included.

    A lane is not a second on every sheet -- `--rows 2` puts two lanes in one --
    so the joins are counted per sheet rather than assumed `rate` apart.

    The seam BETWEEN two sheets is a join like any other, and is the one this
    used to miss: a sheet of n lanes ends at n*lane, which is where the walk up
    that sheet stops rather than a step it takes. It is also the join most
    likely to be heard -- a sheet is around two minutes of audio, so it was one
    click every two minutes, on exactly the reads that are long enough to sit
    through. The last sheet's end is not a join at all, being where the file
    stops.
    """
    joins, at = [], 0
    for piece, lane in songs:
        joins += range(at + lane, at + len(piece), lane)
        at += len(piece)
        joins.append(at)
    return np.array(joins[:-1], int)


def do_read(args):
    songs, tops, rate = [], [], None
    for path in args.scans:
        ink = load_ink(path)
        if args.upside_down:
            # The sheet went on the glass the wrong way round, so the scan is
            # the page turned 180 degrees: time runs up the lanes and the lanes
            # run right to left. Undoing it is that same turn, applied to the
            # array rather than to the file -- the scan on disk stays original.
            ink = ink[::-1, ::-1]
        note = retouched(ink)
        if note:
            print(f"{path}: {note}")
        timed, air = [], []
        raw, sr, n0 = read_curves_page(ink, args.pitch,
                                       narrow=args.aperture,
                                       timed=timed if args.pilot else None)
        song, n, js, turned, nrows = pilot_retime(raw, sr, n0, args.pilot,
                                                  args.rows, timed, air)
        n_raw = sr                   # rows a lane was read on, before thin()
        if turned:
            print(f"{path}: the clocks read back in the wrong order -- the "
                  f"sheet went on the glass upside down; the read has been "
                  f"turned. The file on disk is untouched")
        if args.pilot and not js:
            # Not fatal: a sheet printed with --no-pilot has none and reads
            # fine without them. What it is worth saying for is the other case,
            # where the sheet does carry clocks and the grid was miscounted
            # badly enough that the end lanes are not them -- the read comes
            # back the right length, sounds like the recording, and every lane
            # is a fraction of a lane out.
            print(f"{path}: no clock lanes found -- printed without them, or "
                  f"the lane grid is miscounted. Reading untimed")
        if js:
            ripple = timed[0] if timed else np.mean(js, axis=0).std()
            # rms, not peak to peak: the estimate has a thin tail of outliers
            # and a peak figure is all tail. On a sheet that never left the
            # computer this reads 0.08 samples rms against 1.47 on a real scan.
            print(f"{path}: {len(js)} clock lane{'s' if len(js) != 1 else ''} found, "
                  f"carriage ripple {ripple:.2f} samples rms")
            if len(js) == 1:
                # A sheet has two, so look a few lanes in from each end before
                # blaming damage. A clock short of the edge is the segmentation
                # having overrun the field -- the scanner's own edge, cut at
                # the sheet's own pitch -- and every lane past it is a second of
                # nothing on the end of the wav. Read off `raw`, which is the
                # sheet's own frame here: a turn needs both clocks, so a read
                # with one of them was never turned.
                edge = 6
                look = (*range(min(edge, n0)), *range(max(edge, n0 - edge), n0))
                at = [k for k in look
                      if pilot_bin(raw[k * sr:(k + 1) * sr],
                                   rows=args.rows) is not None]
                if len(at) > 1:
                    print(f"{path}: clocks on lanes {at[0]} and {at[-1]} of "
                          f"{n0} -- the lane grid overran "
                          f"the field by {at[0]} on the left and "
                          f"{n0 - 1 - at[-1]} on the right. Those lanes are "
                          f"seconds of nothing in this read, and only the one "
                          f"clock was used")
                else:
                    print(f"{path}: only one clock -- a sheet has two, so "
                          f"either the other lane is damaged or the lanes were "
                          f"miscounted")
        print(f"{path}: {ink.shape[1]}x{ink.shape[0]} px, {n} lanes, {sr} Hz"
              + (f", {nrows} rows a sample = {1 / nrows:g} s a lane"
                 if nrows > 1 else ""))
        lane = sr // nrows           # samples a lane holds, for the declick
        # A lane holds `lane` samples and lasts 1/nrows of a second, so this is
        # the rate whatever the scan's ink height came back as. At one row a
        # sample it is sr unchanged; at two, thin() has already spread an odd
        # row over the lane.
        sr = lane * nrows
        if rate is None:
            rate = sr
        elif sr != rate:
            # Sheet two may have gone through the scanner a percent larger, and
            # a percent of rate is a percent of pitch: one lane is one second on
            # every sheet, so stretching each sheet to the first sheet's rate is
            # exact, not a guess. It was np.interp, which cost the second sheet
            # up to 1.2 dB.
            print(f"  stretched to the first sheet's {rate} Hz")
            song = to_rate(song, sr, rate)
            lane = round(lane * rate / sr)
        if args.detone:
            # Off the whole lanes, clocks and all, and off each sheet by itself.
            if len(js) < 2:
                print(f"{path}: --detone goes by both clocks and they were not "
                      f"read, so nothing was taken out")
            else:
                hz = find_tones(raw[n_raw:-n_raw], (raw[:n_raw], raw[-n_raw:]),
                                n_raw * nrows, rate / 2)
                for t in hz:
                    song = notch(song, rate, t)
                print(f"{path}: " + ("took out a steady tone at "
                                     + ", ".join(f"{t:.0f}" for t in hz) + " Hz"
                                     if hz else "no steady tone found"))
        songs.append((song, lane))
        if args.air:
            if not air:
                print(f"{path}: one row a sample, so nothing above the audio "
                      f"was scanned and --air has nothing to add")
            tops.append(to_rate(air[0], len(air[0]), 2 * len(song)) if air
                        else np.zeros(2 * len(song)))

    song = np.concatenate([piece for piece, _ in songs])
    joins = lane_joins(songs)
    song = declick(highpass(song, BASELINE), joins, DECLICK)
    if args.denoise:            # sheet by sheet: each has its own paper and ink
        ends = np.cumsum([len(piece) for piece, _ in songs])[:-1]
        song = np.concatenate([denoise(x, rate) for x in np.split(song, ends)])
        tops = [denoise(x, 2 * rate) for x in tops]
    if any(x.any() for x in tops):
        song = to_rate(song, rate, 2 * rate) + np.concatenate(tops)
        rate *= 2
    # Not <scan>.wav: `print song.wav` writes song.png, and reading that back
    # without -o used to write over the recording it was printed from.
    out = args.out or args.scans[0].rsplit(".", 1)[0] + "_read.wav"
    write_wav(out, song, rate)
    print(f"wrote {out}: {len(song)} samples, {len(song) / rate:.1f} s at {rate} Hz")


# -------------------------------------------------------------------- selftest

def selftest():
    """A sheet through the whole path: audio -> PNG -> audio, files and all."""
    import contextlib
    import io as _io
    import tempfile

    # A 38.1 mm square at 600 dpi is 25.4 mm of printable paper: 600 rows, so
    # 600 Hz, and fifteen lanes of the default pitch across it.
    width, rate = sheet_px("38.1x38.1", 600, 6.35)
    assert (width, rate) == (600, 600), f"printable area {width}x{rate}"
    # The sheet's margin is wider than a pitch, so it is the blank the outer
    # lane needs and nothing extra is drawn for it.
    edge = max(0.0, PITCH - mm_px(6.35, 600))
    assert edge == 0, "a 6.35 mm margin should already be blank enough"
    lanes = lanes_that_fit(width, PITCH, edge)
    assert lanes == 15, f"{lanes} lanes fit, want 15"

    rng = np.random.default_rng(5)
    sig = box1d(rng.normal(size=(1, lanes * rate)), 9, 1)[0]
    sig = 0.7 * sig / np.abs(sig).max()

    # Resampling has to filter before it decimates: a tone above the new
    # Nyquist must come back quiet, not folded down into the audio as a tone
    # that was never played.
    t = np.arange(4 * 4800) / 4800
    high = to_rate(np.sin(2 * np.pi * 2000 * t), 4800, 600)
    assert np.abs(high).max() < 0.3, (
        f"2 kHz folded into a 600 Hz sheet at {np.abs(high).max():.2f}")

    # And nothing under the new Nyquist may be dulled on the way: a reference
    # that loses its top looks like paper and scores the paper up.
    top = to_rate(np.sin(2 * np.pi * 2000 * t), 4800, 4650)[100:-100]
    assert abs(np.sqrt(2) * top.std() - 1) < 0.01, (
        f"2 kHz came through 4800 -> 4650 Hz at {np.sqrt(2) * top.std():.2f}")

    # Lanes read a little to one side of each other: what is left of the steps
    # at the joins, against highpass() alone, which spreads them.
    t = np.arange(8 * 2000)
    tone = np.sin(2 * np.pi * t / 37.3)
    steps = tone + np.repeat([0.3, -0.4, 0.1, 0.5, -0.2, 0.0, -0.5, 0.3], 2000)
    off = [np.std((highpass(x, BASELINE) - tone)[1000:-1000])
           for x in (steps, level(steps, 2000))]
    assert off[1] < 0.02 < 0.05 < off[0], f"steps between lanes left {off}"
    # --denoise: steady hiss goes down close to its floor, a tone that comes and
    # goes stays, and a lane lost to silence does not pass for quiet paper.
    try:
        import scipy  # noqa: F401 -- only --denoise wants it
    except ImportError:
        print("no scipy: --denoise not checked")
    else:
        t = np.arange(10 * 6780)
        hiss = 0.05 * rng.normal(size=len(t))
        tone = np.sin(2 * np.pi * t / 15.7) * (t // 6780 % 2)
        x = hiss + tone
        x[:6780] = 0
        got = denoise(x, 6780)
        assert len(got) == len(x), f"denoise: {len(x)} samples in, {len(got)} out"
        rest = slice(2 * 6780 + 500, 3 * 6780 - 500)
        down = 20 * np.log10(got[rest].std() / hiss[rest].std())
        assert -10.5 < down < -8, f"the hiss moved by {down:.1f} dB, want -10"
        on = slice(3 * 6780 + 500, 4 * 6780 - 500)
        assert abs(got[on].std() / tone[on].std() - 1) < 0.02, "the tone moved"
        assert not denoise(np.zeros(6780), 6780).any(), "silence made a sound"
    # --detone: a whistle over the whole sheet is found and goes; a note held just
    # as long is not on the clocks and stays.
    t = np.arange(12 * 6780) / 6780
    note = 0.2 * np.sin(2 * np.pi * 1576 * t)
    whistle = 0.1 * np.sin(2 * np.pi * 823 * t)
    x = 0.05 * rng.normal(size=len(t)) + whistle
    for per, end in ((PILOT, 0), (PILOT_END, 11)):
        x[end * 6780:(end + 1) * 6780] += pilot_lane(6780, per)
    x[6780:-6780] += note[6780:-6780]
    got = find_tones(x[6780:-6780], (x[:6780], x[-6780:]), 6780, 3390)
    assert len(got) == 1 and abs(got[0] - 823) < 3, f"tones found: {got}"
    def amp(y, hz):
        mid = slice(2 * 6780, 10 * 6780)
        return 2 * abs(np.mean(y[mid] * np.exp(-2j * np.pi * hz * t[mid])))
    y = notch(x, 6780, got[0])
    assert amp(y, 823) < 0.03, f"{amp(y, 823):.3f} of a 0.1 whistle left"
    assert abs(amp(y, 1576) - 0.2) < 0.005, "the note went with the whistle"
    # The scorer's lag, whole and fractional and either way round: a read late
    # by 2.44 samples must score as the read it is, not as half a sample of
    # noise on top of it.
    spec, f = np.fft.rfft(sig), np.fft.rfftfreq(len(sig))
    for late in (2.44, -1.5):
        r, _, _ = align(np.fft.irfft(spec * np.exp(-2j * np.pi * f * late),
                                     len(sig)), sig)
        assert r > 0.999, f"a read {late} samples late aligned at r={r:.4f}"

    # --air: the band thin() drops, put back, is the read it was given.
    for per in (2, 4):
        t, air = np.arange(20 * 600 * per) / (600 * per), []
        full = np.sin(2 * np.pi * 40 * t) + np.sin(2 * np.pi * 450 * t)
        got = to_rate(thin(full, 600 * per, per, air), 600, 1200) + air[0]
        off = np.abs(got - full[::per // 2]).reshape(20, -1)[:, 50:-50].max()
        assert off < 0.02, f"--air at {per} rows is off by {off:.3f}"
        rough = 0.01 * rng.normal(size=len(t)) + np.repeat([1, -1] * 10, 600 * per)
        rough[1000::1700] += 1
        thin(rough, 600 * per, per, air)
        crest = np.abs(air[1][50:-50]).max() / air[1].std()
        assert crest < 12, f"--air crackles: peaks {crest:.0f} times its level"

    # A lane whose rows do not divide by the rows per sample still lasts what
    # it lasts: a tone has to come back in step from its first sample to its
    # last, not drift inside every lane and jump back at the join.
    for tall, per in ((601, 2), (601, 3), (602, 3), (603, 4)):
        got = thin(np.sin(2 * np.pi * 40 * np.arange(20 * tall) / tall), tall, per)
        n = tall // per
        off = got - np.sin(2 * np.pi * 40 * np.arange(20 * n) / n)
        assert np.abs(off[50:-50]).max() < 0.02, (
            f"a lane of {tall} rows at {per} a sample lost its time: "
            f"{np.abs(off[50:-50]).max():.2f} off")

    # And a clip SHORTER than the kernel that filters it, which is the one
    # length numpy's "same" does not mean: it returns max(len(x), len(h)), so
    # 20 samples came back as 65 and to_rate laid its new grid across all 65 --
    # a clip of half a second resampled into a second and a half of nothing.
    # Not reachable from a whole file, reachable from anything that resamples a
    # fragment, and silent either way: the count of samples that comes out is
    # right, it is the TIME they are spread over that is not.
    imp = np.zeros(20)
    imp[2] = 1.0
    assert len(lowpass(imp, 0.5)) == len(imp), (
        f"lowpass gave {len(lowpass(imp, 0.5))} samples for {len(imp)}")
    assert np.argmax(lowpass(imp, 0.5)) == 2, "the filter moved the impulse"
    at = int(np.argmax(to_rate(imp, 40, 20)))
    assert at == 1, f"a 20 sample clip halved put its impulse at {at}, want 1"

    with tempfile.TemporaryDirectory() as tmp:
        wav, png = os.path.join(tmp, "in.wav"), os.path.join(tmp, "sheet.png")
        png2 = os.path.join(tmp, "sheet2.png")
        write_wav(wav, sig, rate)
        args = argparse.Namespace(audio=wav, out=png, paper="38.1x38.1", dpi=600,
                                  margin_mm=6.35, pitch=PITCH, start=0.0,
                                  pilot=False)
        with contextlib.redirect_stdout(_io.StringIO()):
            do_print(args)
            args.out, args.start = png2, 3.0     # the next sheet of a long one
            do_print(args)
        ink = load_ink(png)
        # The file is the whole sheet, margins and all, and the ink inside it
        # is exactly as tall as the rate: 38.1 mm of paper at 600 dpi carrying
        # 25.4 mm of lanes.
        sheet = mm_px(38.1, 600)
        assert ink.shape == (sheet, sheet), f"sheet is {ink.shape}, want {sheet} square"
        rows = np.flatnonzero(ink.sum(1) > 0)
        assert rows[-1] + 1 - rows[0] == rate, (
            f"ink is {rows[-1] + 1 - rows[0]} rows, want {rate}")
        assert abs(rows[0] - (sheet - rate) / 2) <= 1, "ink is not centred on the sheet"
        # both sheets at the same size, or the sound changes pitch at the join
        assert load_ink(png2).shape == ink.shape, "sheets disagree on size"

        # And the seam BETWEEN two sheets is a lane join like any other -- the
        # one that used to be missed, because it is where the walk up a sheet
        # stops rather than a step it takes. Two sheets of three and two lanes
        # join at every lane and at the seam, and not at the end of the file.
        two = [(np.zeros(3 * rate), rate), (np.zeros(2 * rate), rate)]
        assert list(lane_joins(two)) == [rate, 2 * rate, 3 * rate, 4 * rate], (
            f"lane joins over two sheets: {list(lane_joins(two))}")

        # Where full scale is decided, a percentile is not a maximum. Silence
        # with a click in it has 99.9% of its samples at zero, so its 99.9th
        # percentile is zero, and a zero
        # scale was read as "all silence" by print and by write_wav alike --
        # the click thrown away by the very rule that exists to keep it. Printed, the page came out the page pure silence
        # prints; written, the wav came back without a nonzero sample in it.
        click = np.zeros(8 * rate)
        click[100:103] = 0.8
        assert np.percentile(np.abs(click), 99.9) == 0, (
            "this check needs audio the 99.9th percentile cannot see; "
            "the click is too long for the silence around it")
        assert full_scale(click) > 0, "a click over silence scaled to nothing"
        assert full_scale(np.zeros(10)) == 0, "silence scaled to something"
        write_wav(wav, click, rate)
        assert np.abs(read_wav(wav)[0]).max() > 0.5, (
            "write_wav wrote a click over silence as silence")
        silent = os.path.join(tmp, "silent.png")
        args.out, args.start = png2, 0.0
        with contextlib.redirect_stdout(_io.StringIO()):
            do_print(args)
            write_wav(wav, np.zeros_like(click), rate)
            args.out = silent
            do_print(args)
        assert not np.array_equal(load_ink(png2), load_ink(silent)), (
            "a click over silence printed the same page as silence")

        # A blockless sheet of a single lane cannot be segmented -- the pitch
        # estimator searches from two periods up -- so printing pads it out to
        # two rather than handing over a sheet nothing can read.
        write_wav(wav, sig[:rate], rate)     # one second: a one-lane print
        args.out, args.start = png2, 0.0
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            do_print(args)
        assert "2 lanes" in said.getvalue(), (
            f"a lone blockless lane was printed: {said.getvalue().strip()}")

    got, out_rate, n = read_curves_page(ink)
    assert (out_rate, n) == (rate, lanes), f"read {n} lanes at {out_rate} Hz"

    # Print and scan fade the first and last rows of ink into the paper around
    # it. Those rows are samples, and cutting them off as margin loses one from
    # every lane and 0.02 of the read, so the trim has to keep them.
    faded = box1d(box1d(ink.astype(np.float64), 3, 0), 3, 1)
    assert read_curves_page(faded)[1] == rate, (
        f"faded ink edge read as {read_curves_page(faded)[1]} Hz, want {rate}")
    r = np.corrcoef(highpass(got, 31), highpass(sig[:len(got)], 31))[0, 1]
    assert r > 0.95, f"round trip correlation {r:.4f}"

    # The clock lane, against a sheet whose rows have been rippled the way a
    # scanner's carriage ripples them. This is the one defect on the bench that
    # nothing else here can see: it leaves no horizontal trace at all.
    with tempfile.TemporaryDirectory() as tmp:
        wav, png = os.path.join(tmp, "in.wav"), os.path.join(tmp, "clock.png")
        write_wav(wav, sig[:8 * rate], rate)
        args = argparse.Namespace(audio=wav, out=png, paper="38.1x38.1", dpi=600,
                                  margin_mm=6.35, pitch=PITCH, start=0.0,
                                  pilot=True)
        with contextlib.redirect_stdout(_io.StringIO()):
            do_print(args)
        page = load_ink(png).astype(np.float64)

    h = len(page)
    ripple = 2.0 * np.sin(2 * np.pi * 3 * np.arange(h) / h)   # rows, as measured
    i = np.clip(np.floor(np.arange(h) + ripple), 0, h - 2).astype(int)
    f = (np.arange(h) + ripple - i)[:, None]
    warped = page[i] * (1 - f) + page[i + 1] * f

    got, out_rate, n = read_curves_page(warped)
    assert n == 10, f"clock sheet read {n} lanes of 10"     # 8 seconds, 2 clocks
    ends = [pilot_timebase(got[k * out_rate:(k + 1) * out_rate]) for k in (0, n - 1)]
    assert all(e is not None for e in ends), "a clock lane was not recognised"
    # The rates are the orientation mark, so each clock has to come back as
    # itself, not merely as a clock.
    assert [per for _, per, _ in ends] == [PILOT, PILOT_END], (
        f"clock rates read back as {[per for _, per, _ in ends]}")
    assert [m for _, _, m in ends] == [1, 1], "a one-row sheet read back slowed"
    j = np.mean([j for j, _, _ in ends], axis=0)
    assert abs((j.max() - j.min()) - 4.0) < 1.0, (
        f"ripple read as {j.max() - j.min():.2f} samples p2p, drew 4.0")
    want = sig[:8 * out_rate]
    before = np.corrcoef(highpass(got[out_rate:-out_rate], 31),
                         highpass(want, 31))[0, 1]
    after = retime(got, out_rate, j)[out_rate:-out_rate]
    after = np.corrcoef(highpass(after, 31), highpass(want, 31))[0, 1]
    assert after > before + 0.05, f"clock bought nothing: {before:.3f} -> {after:.3f}"
    assert after > 0.95, f"retimed sheet still only {after:.4f}"
    assert pilot_timebase(got[out_rate:2 * out_rate]) is None, "audio read as a clock"

    # The sheet upside down on the glass: the clocks read back in the wrong
    # order, and pilot_retime turns the read itself -- reversing the signal
    # and its sign is the 180 degree turn.
    assert not pilot_retime(got, out_rate, n)[3], "a right-way-up sheet was turned"
    got_u, rate_u, n_u = read_curves_page(page[::-1, ::-1])
    fixed, n_u, js_u, turned, _ = pilot_retime(got_u, rate_u, n_u)
    assert turned, "an upside-down sheet went unnoticed"
    assert len(js_u) == 2 and n_u == 8, f"turned read kept {n_u} lanes, {len(js_u)} clocks"
    ru = np.corrcoef(highpass(fixed, 31), highpass(want, 31))[0, 1]
    assert ru > 0.95, f"turned read scores {ru:.4f}"
    # The same rippled sheet with the first strokes of the left clock and of one
    # lane torn off, either way up. Timed by its own ink a torn lane is
    # stretched over the gap; timed by the clocks it only loses the strokes. Ten
    # rows of 600; the worst sheet here lost 82 of 6815.
    torn, cols = trim_paper(warped).copy(), find_tracks(trim_paper(warped))
    for a, b in (cols[0], cols[4]):
        torn[:10, a:b] = 0
    # And one whose lanes bow by 8 rows across the page, as one laser draws it.
    # The printer bows it, the scanner ripples what it is given.
    lit = np.flatnonzero(page.sum(0))
    x = np.interp(np.arange(page.shape[1]), [lit[0], lit[-1]], [-1, 1])
    down = np.round(8 * (1 - x * x)).astype(int)
    bowed = page[np.clip(np.arange(h)[:, None] - down, 0, h - 1), np.arange(len(x))]
    bowed = bowed[i] * (1 - f) + bowed[i + 1] * f
    # And by 2.5 rows at the foot of the page only, as the rest do it: small,
    # but it slopes time inside the lanes. Unfollowed it reads 0.968.
    y = np.arange(h)[:, None] - 2.5 * (1 - x * x) * np.arange(h)[:, None] / h
    j = np.clip(y.astype(int), 0, h - 2)
    foot = page[j, np.arange(len(x))] * (1 - y + j) + page[j + 1, np.arange(len(x))] * (y - j)
    # The end of a stroke to a fraction of a row, with a speck off the end of it.
    stub = np.zeros((90, 30))
    stub[20:70, 12:17] = 200
    stub[19, 12:17], stub[15, 13] = 50, 200
    a, b = ink_ends(stub, 17, np.full(56, 14.0))
    assert abs(a - 19.33) < 0.01 and abs(b - 69.5) < 0.01, f"stroke ends at {a:.2f}, {b:.2f}"
    # Compared at no lag, so that a sheet timed a row out is caught: align()
    # would forgive it. Only the bow gets it, being a delay by nature. By their
    # own ink the torn pair read 0.980, and the bow unfollowed reads 0.79.
    for what, sheet, floor in (
            ("rippled", warped, 0.982), ("turned", warped[::-1, ::-1], 0.982),
            ("torn", torn, 0.982), ("torn, turned", torn[::-1, ::-1], 0.982),
            ("bowed", bowed, 0.9), ("foot-bowed", foot, 0.98)):
        timed = []
        with contextlib.redirect_stdout(_io.StringIO()):
            raw = read_curves_page(sheet, sr=rate, timed=timed)
            raw = highpass(pilot_retime(*raw, timed=timed)[0], 31)
        ref = highpass(want, 31)
        rt = (align(raw, ref)[0] if "bowed" in what
              else np.corrcoef(raw, ref)[0, 1])
        assert timed and rt > floor, (
            f"a {what} sheet timed by its clocks reads {rt:.4f}, want {floor}; "
            f"clocks used: {bool(timed)}")
    # Three lanes whose ink stops four rows short of the clocks, on a faint row
    # smeared to one side. What the smear says must not be held to the join.
    short, cols = trim_paper(page).astype(float), find_tracks(trim_paper(page))
    for a, b in (cols[2], cols[5], cols[7]):
        short[-5, a:b] = 0.3 * np.roll(short[-5, a:b], 3)
        short[-4:, a:b] = 0
    read = []
    for sheet in (trim_paper(page), short):
        timed = []
        read.append(read_curves_page(sheet, sr=rate, timed=timed)[0].reshape(-1, rate))
        assert timed, "the short sheet was not timed by its clocks"
    off = np.abs(read[1][[2, 5, 7], -5:] - read[0][[2, 5, 7], -6:-5]).max()
    assert off < 1.5, f"a lane's dying ink moved its last samples by {off:.2f} px"
    # No clocks, nothing to go by: the read is what it always was, and says so
    # by leaving the list empty.
    timed = []
    plain = read_curves_page(ink, timed=timed)[0]
    assert not timed and np.array_equal(plain, read_curves_page(ink)[0]), (
        "a sheet without clocks was timed by them")

    # One clock found, and not at the head -- a damaged left clock, or a grid
    # that overran on the left. The end that carried it is the end to cut.
    lame = got.copy()
    lame[:out_rate] = got[out_rate:2 * out_rate]   # head clock scribbled over
    said = _io.StringIO()
    with contextlib.redirect_stdout(said):
        cut, n_l, js_l, _, _ = pilot_retime(lame, out_rate, n)
    assert len(js_l) == 1 and n_l == n - 1, f"{len(js_l)} clocks, {n_l} lanes"
    # Said out loud, because the end it happened at is the end that may have
    # lost a lane, and a lane lost off an end is not put back.
    assert "only the right-hand clock" in said.getvalue(), (
        f"one clock went unremarked: {said.getvalue().strip()!r}")
    assert len(cut) == len(lame) - out_rate, "one clock cut two lanes"
    assert pilot_bin(cut[-out_rate:]) is None, "the head was cut and the clock kept"
    # The trace of a real lane is a position, and its slow wander towers over
    # everything else in it: on a real scan the peak bin of every music lane
    # is bin one, so an energy test alone calls every one of them a clock.
    wander = np.cumsum(rng.normal(size=out_rate))
    assert pilot_bin(wander / np.abs(wander).max()) is None, "wander read as a clock"

    # Two rows to the sample: the sheet holds half the seconds, says so on its
    # own clocks and nowhere else, and comes back as the same audio at the same
    # rate -- half the samples, playing for half as long.
    with tempfile.TemporaryDirectory() as tmp:
        wav, png = os.path.join(tmp, "in.wav"), os.path.join(tmp, "slow.png")
        write_wav(wav, sig[:4 * rate], rate)
        args = argparse.Namespace(audio=wav, out=png, paper="38.1x38.1", dpi=600,
                                  margin_mm=6.35, pitch=PITCH, start=0.0,
                                  pilot=True, rows=2)
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            do_print(args)
        slow, slow_rate, n2 = read_curves_page(load_ink(png))
        down = read_curves_page(load_ink(png)[::-1, ::-1])

        # What this sheet SAYS about its rate, which at two rows a sample is
        # the one number print and read can disagree about while every sample
        # on the paper is right. The audio rate is the sheet's `rate` either
        # way -- a lane is `rate` rows and holds half a second of it -- and
        # `rate * rows` is the ROW rate, for a reader that takes a row for a
        # sample. Naming the row rate here said this wav had been resampled
        # when it had not, priced a sinc that never ran, and handed out a sox
        # line at twice the rate, which would have made the next run resample
        # for real. This wav is already at the sheet's rate.
        assert "resampled here" not in said.getvalue(), (
            f"a wav already at the sheet's rate was called resampled: "
            f"{said.getvalue().strip()!r}")
        assert f"s at {rate} Hz" in said.getvalue(), (
            f"a two-row sheet named something other than its audio rate: "
            f"{said.getvalue().strip()!r}")
        # And one that is NOT at it, which is where the note belongs.
        off = 3 * rate // 2
        write_wav(wav, to_rate(sig[:4 * rate], rate, off), off)
        args.out = os.path.join(tmp, "slow2.png")
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            do_print(args)
        for line in (f"is {off} Hz and this sheet holds {rate};",
                     f"-r {rate} out.wav rate -v {rate}`"):
            assert line in said.getvalue(), (
                f"the resample note does not say {line!r}: "
                f"{said.getvalue().strip()!r}")
    assert n2 == 10, f"4 s at two rows a sample cut into {n2} lanes, want 10"
    got2, n2, js2, _, got_rows = pilot_retime(slow, slow_rate, n2)
    assert got_rows == 2, f"a two-row sheet read back as {got_rows} rows a sample"
    assert len(got2) == n2 * (slow_rate // 2), (
        f"{len(got2)} samples in {n2} lanes of {slow_rate // 2}")
    r2 = np.corrcoef(highpass(got2, 31), highpass(sig[:len(got2)], 31))[0, 1]
    assert r2 > 0.95, f"two rows a sample round trip {r2:.4f}"
    # And the same sheet face down on the glass: the turn and the speed come
    # off the same two clocks, so a sheet that loses one loses both.
    got3, _, _, turned3, rows3 = pilot_retime(*down)
    assert turned3 and rows3 == 2, (
        f"turned two-row sheet read as turned={turned3}, {rows3} rows a sample")
    r3 = np.corrcoef(highpass(got3, 31), highpass(sig[:len(got3)], 31))[0, 1]
    assert r3 > 0.95, f"turned two-row round trip {r3:.4f}"

    # Three rows: 60 rows of the end clock sit 6.7% from the 64 of a two-row
    # start clock, so it takes both clocks to say it -- and with one of them
    # gone the read must not guess.
    with tempfile.TemporaryDirectory() as tmp:
        wav, png = os.path.join(tmp, "in.wav"), os.path.join(tmp, "r3.png")
        write_wav(wav, sig[:3 * rate], rate)
        args = argparse.Namespace(audio=wav, out=png, paper="38.1x38.1", dpi=600,
                                  margin_mm=6.35, pitch=PITCH, start=0.0,
                                  pilot=True, rows=3)
        with contextlib.redirect_stdout(_io.StringIO()):
            do_print(args)
        thick, thick_rate, n3 = read_curves_page(load_ink(png))
    for asked in (None, 3):
        got4, _, js5, turned5, rows5 = pilot_retime(thick, thick_rate, n3,
                                                    rows=asked)
        assert (rows5, len(js5), turned5) == (3, 2, False), (
            f"a three-row sheet, rows={asked}: read {rows5} rows, {len(js5)} "
            f"clocks, turned={turned5}")
    for end in (slice(thick_rate), slice(-thick_rate, None)):
        lame = thick.copy()
        lame[end] = thick[thick_rate:2 * thick_rate]
        with contextlib.redirect_stdout(_io.StringIO()):
            alone = pilot_retime(lame, thick_rate, n3)[4]
        assert alone == 1, f"one clock of a three-row sheet read as {alone} rows"
    r4 = np.corrcoef(highpass(got4, 31), highpass(sig[:len(got4)], 31))[0, 1]
    assert r4 > 0.95, f"three rows a sample round trip {r4:.4f}"

    # Two sheets of unequal height with one treble tone on both: brought to the
    # first one's rate, the second has to keep its level.
    with tempfile.TemporaryDirectory() as tmp:
        wav, back = os.path.join(tmp, "in.wav"), os.path.join(tmp, "back.wav")
        tall = [os.path.join(tmp, f"t{k}.png") for k in (0, 1)]
        write_wav(wav, np.sin(2 * np.pi * 0.23 * np.arange(8 * rate)), rate)
        with contextlib.redirect_stdout(_io.StringIO()):
            for png, high in zip(tall, ("38.1", "39.4")):
                do_print(argparse.Namespace(
                    audio=wav, out=png, paper=f"38.1x{high}", dpi=600,
                    margin_mm=6.35, pitch=PITCH, start=0.0, pilot=True, rows=1))
            do_read(argparse.Namespace(
                scans=tall, out=back, pitch=None, upside_down=False, rows=None,
                aperture=None, pilot=True, denoise=False, detone=False,
                air=False))
        both, _ = read_wav(back)
    one, two = np.split(both, 2)
    kept = two[rate:-rate].std() / one[rate:-rate].std()
    assert abs(kept - 1) < 0.05, f"a taller second sheet reads at {kept:.2f} of its level"

    # Two clocks at the same rate: the sheet is symmetric after all, the reader
    # cannot know, and the one thing it must not do is decide in silence.
    same = got.copy()
    same[-out_rate:] = got[:out_rate]
    said = _io.StringIO()
    with contextlib.redirect_stdout(said):
        assert not pilot_retime(same, out_rate, n)[3], "a symmetric sheet was turned"
    assert "--upside-down" in said.getvalue(), (
        f"a sheet that cannot say which way up it lay said nothing: "
        f"{said.getvalue().strip()!r}")

    # One clock left, saying two rows a sample. That is one lane's word, and
    # the mistake it could buy is the expensive one, so the read comes back at
    # full height with the flag to fix it named -- and the flag works.
    lame2 = slow.copy()
    lame2[:slow_rate] = slow[slow_rate:2 * slow_rate]   # head clock scribbled on
    said = _io.StringIO()
    with contextlib.redirect_stdout(said):
        kept, _, js4, _, rows4 = pilot_retime(lame2, slow_rate, n2)
    assert (rows4, len(js4)) == (1, 1), f"one clock thinned on its own word"
    assert "--rows 2" in said.getvalue(), (
        f"a lone clock was overruled in silence: {said.getvalue().strip()!r}")
    with contextlib.redirect_stdout(_io.StringIO()):     # the same lone clock
        forced = pilot_retime(lame2, slow_rate, n2, rows=2)[0]
    assert len(forced) == len(kept) // 2, (
        f"--rows 2 gave {len(forced)} samples against {len(kept) // 2}")
    # And with no clocks at all -- the sheet that cannot say anything -- the
    # flag is the only thing left that can.
    bare = pilot_retime(slow, slow_rate, n2, pilot=False, rows=2)[0]
    assert len(bare) == len(slow) // slow_rate * (slow_rate // 2), (
        f"a clockless read forced to two rows came back {len(bare)} long")

    # A sheet rendered with a skew drawn into it, which is now the reader's own
    # problem: nothing on the page says how crooked it is. What finding it is
    # worth depends on the sheet -- 12.7 dB on sheetD_scan3 at 32.8 px of
    # skew, nothing on 01.png at 3.8 px -- so this checks the
    # mechanism at a skew that makes it matter rather than at a typical one.
    #
    # The last of these is the check on it. 24 px of drift down a 600-row sheet
    # reads back at 0.9998 corrected and 0.8737 with the estimate forced to
    # zero, so the assert below fails if it ever stops working. The two smaller
    # skews do not test it at all -- the sticky window tracks 12 px of drift on
    # its own and still returns 0.963 uncorrected -- which is why the value
    # here is 0.04 and not the 0.0025 that a crooked sheet actually looks like.
    #
    # The drift is aimed off the ink's own edges and then fitted per strip of
    # rows -- lane_drift() carries what that is worth. What is left over for
    # these three sheets is that the mechanism works at a skew that matters:
    # 24 px down a 600-row sheet reads 0.9998 corrected against 0.8737 with
    # the estimate forced to zero. The smaller two do not test it at all, the
    # sticky window tracks 12 px on its own, which is why the value here is
    # 0.04 and not the 0.0025 a crooked sheet actually looks like.
    #
    # The ceiling past these used to be the lane pitch, and it belonged to the
    # cut rather than to the fit: at 40 px of shear on a 38.7 px pitch the page
    # cut into twelve lanes where eleven were printed. It is gone -- the
    # profile the grid is cut on is summed along the lean now -- and the sheets
    # below it check that, at 48 and at 300 px.
    step0, nlanes = 39.0, 11
    for drawn in (0.0, 0.0025, 0.04):    # 0, 1.5 and 24 px down the sheet
        clocked = np.concatenate([pilot_lane(rate), sig[:(nlanes - 2) * rate],
                                  pilot_lane(rate)])
        edges = lay_out(clocked, rate, nlanes, step0, drawn)
        wide = int(np.ceil(max(r.max() for _, r in edges) + step0))
        sheet_ink = trim_paper(render_page(edges, wide) * 255)

        assert len(find_tracks(sheet_ink)) == nlanes, (
            f"skew {drawn:+.4f}: sheet cut into {len(find_tracks(sheet_ink))} lanes")
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            got, _, got_n = read_curves_page(sheet_ink)
        # The fit holds on all three, and says so by keeping quiet.
        assert "Rescan it straighter" not in said.getvalue(), (
            f"skew {drawn:+.4f} reads back at r>0.95 and was called crooked: "
            f"{said.getvalue().strip()!r}")
        assert got_n == nlanes, f"skewed sheet read {got_n} lanes of {nlanes}"
        rr = np.corrcoef(highpass(got[rate:-rate], 31),
                         highpass(sig[:(nlanes - 2) * rate], 31))[0, 1]
        assert rr > 0.95, f"skew {drawn:+.5f}: read back at only {rr:.4f}"

    # And past where the cut used to give up: 48 px of shear on a 39 px pitch,
    # a lane at one end of the page over its neighbour's columns at the other,
    # and 300 px, which is 27 degrees and further than a sheet of paper can be
    # laid on a platen. Both read back whole. The column profile is summed
    # along the ink's own lean instead of straight down (read_tracks.
    # col_profile), so the periodicity the grid is cut on survives a shear the
    # page cannot physically carry -- no pixel is resampled to do it, which is
    # what the 8.6 dB white point says about touching the ink.
    #
    # This used to be the check that a hopeless sheet SAID so, and the warning
    # it checked for is gone with the ceiling it named. What is left to say
    # about skew is the fit leaving the sheet (SKEW_GAP, above), which is a
    # broken measurement rather than a sheet past the format.
    for shear in (0.08, 0.5):
        clocked = np.concatenate([pilot_lane(rate), sig[:(nlanes - 2) * rate],
                                  pilot_lane(rate)])
        edges = lay_out(clocked, rate, nlanes, step0, shear)
        wide = int(np.ceil(max(r.max() for _, r in edges) + step0))
        bent = trim_paper(render_page(edges, wide) * 255)
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            got4, _, got_n = read_curves_page(bent)
        assert got_n == nlanes, (
            f"{shear * rate:.0f} px of shear cut {got_n} lanes of {nlanes}")
        m = min(len(got4) - 2 * rate, (nlanes - 2) * rate)
        rr = np.corrcoef(highpass(got4[rate:rate + m], 31),
                         highpass(sig[:m], 31))[0, 1]
        assert rr > 0.95, (
            f"{shear * rate:.0f} px of shear read back at only {rr:.4f}")
        # Not "Rescan" alone: this page is trimmed to its ink, so it touches its
        # own border and cut_off() rightly says so, in the same word.
        assert "Rescan it straighter" not in said.getvalue(), (
            f"{shear * rate:.0f} px of shear, read whole and called crooked: "
            f"{said.getvalue().strip()!r}")

    # A PNG whose ancillary chunk carries a CRC its writer got wrong. One
    # scanner here does that to pHYs -- the chunk that says dpi and nothing
    # else, which nothing in this reader reads -- and PIL refuses the whole
    # image over it. Mended in memory; a critical chunk is not ours to mend.
    with tempfile.TemporaryDirectory() as tmp:
        bad = os.path.join(tmp, "bad.png")
        Image.fromarray(np.uint8(sheet_ink[:200, :200])).save(bad, dpi=(600, 600))
        raw = bytearray(open(bad, "rb").read())

        def chunk_at(name):
            i = 8
            while i + 12 <= len(raw):
                ln = int.from_bytes(raw[i:i + 4], "big")
                if bytes(raw[i + 4:i + 8]) == name:
                    return i + 8 + ln
                i += 12 + ln
            raise AssertionError(f"{name} not in the test PNG")

        # A 16-bit greyscale scan, which is what a flatbed set to its best
        # depth writes and what PIL's convert("L") turns into a blank sheet by
        # clipping instead of scaling. The same page at both depths has to read
        # back as the same page.
        deep = os.path.join(tmp, "deep.png")
        page8 = np.uint8(sheet_ink[:200, :200])
        Image.fromarray(page8.astype(np.uint16) * 257).save(deep)
        assert np.abs(load_ink(deep).astype(int)
                      - load_ink(bad).astype(int)).max() <= 1, (
            "a 16-bit scan did not read back as the 8-bit page it is")

        # And the other depth a scanner offers: a BITONAL page, PIL's mode
        # "1". It arrives as `bool`, which used to miss the 8-bit path and be
        # scaled as though True were 1 of 255 -- paper 254, ink 255, a page of
        # solid ink one value apart. The read off such a page is coarse
        # whatever happens, the anti-aliased edge having been thrown away
        # before this program saw it; what it may not be is a page of ink.
        line_art = os.path.join(tmp, "bitonal.png")
        Image.fromarray(page8).convert("1", dither=Image.NONE).save(line_art)
        ink1 = load_ink(line_art)
        assert set(np.unique(ink1)) <= {0, 255}, (
            f"a bitonal page read back as {np.unique(ink1)[:5]}")
        assert (ink1 == 0).any() and (ink1 == 255).any(), (
            "a bitonal page read back as one flat value")
        r1 = np.corrcoef(ink1.ravel() > 127,
                         load_ink(bad).ravel() > 127)[0, 1]
        assert r1 > 0.8, (
            f"a bitonal page reads at {r1:+.3f} against the same page in grey")

        end = chunk_at(b"pHYs")
        raw[end:end + 4] = bytes(4)          # the CRC, wrong on purpose
        open(bad, "wb").write(bytes(raw))
        said = _io.StringIO()
        with contextlib.redirect_stdout(said):
            back = load_ink(bad)
        assert back.shape == (200, 200), f"a mended PNG read back as {back.shape}"
        assert "CRC" in said.getvalue(), (
            f"a chunk was mended in silence: {said.getvalue().strip()!r}")
        end = chunk_at(b"IDAT")
        raw[end:end + 4] = bytes(4)          # critical: must NOT be mended
        open(bad, "wb").write(bytes(raw))
        try:
            load_ink(bad)
        except Exception:
            pass
        else:
            raise AssertionError("a broken IDAT was read as if it were sound")

    # A lane wiped off the sheet. Silence has to go in its place: dropped
    # instead, the read comes back a second short and everything past the hole
    # plays a second early -- which still sounds like the recording and scores
    # as noise from the hole on. The numbers are on the fill itself; this is
    # what keeps them true, because the failure is invisible in the total.
    clocked = np.concatenate([pilot_lane(rate), sig[:(nlanes - 2) * rate],
                              pilot_lane(rate, PILOT_END)])
    edges = lay_out(clocked, rate, nlanes, step0, 0.0)
    wide = int(np.ceil(max(r.max() for _, r in edges) + step0))
    holed = trim_paper(render_page(edges, wide) * 255)
    x0, x1 = find_tracks(holed)[5]        # lane 5 of the page is second 4
    holed[:, x0:x1] = 0
    said = _io.StringIO()
    with contextlib.redirect_stdout(said):
        got_h, rate_h, n_h = read_curves_page(holed)
    assert n_h == nlanes, f"a wiped lane left {n_h} lanes of {nlanes}"
    assert "no lane on the sheet to read there" in said.getvalue(), (
        f"the hole was filled without a word: {said.getvalue().strip()!r}")
    # The lane after the hole has to be its own second. Were the hole dropped
    # instead of filled, this is where the NEXT second would have landed, so
    # the two correlations tell the two outcomes apart on their own.
    past = highpass(got_h[6 * rate_h:7 * rate_h], 31)
    kept = np.corrcoef(past, highpass(sig[5 * rate:6 * rate], 31))[0, 1]
    slid = np.corrcoef(past, highpass(sig[6 * rate:7 * rate], 31))[0, 1]
    assert kept > 0.95 > slid, (
        f"past the hole the read sits at {kept:.3f} against its own second and "
        f"{slid:.3f} against the one after it -- the tail slid by a lane")

    # A scan that has been through a levels tool. A rendered sheet uses every
    # value between paper and ink; stretching it spreads the same values over a
    # wider range and leaves a comb of empty bins, which is the whole of what
    # retouched() can see.
    assert retouched(ink) is None, "a rendered sheet was called retouched"
    stretched = np.minimum(ink.astype(np.int32) * 3, 255).astype(np.uint8)
    assert retouched(stretched), "a 3x levels stretch was not spotted"

    # A scan whose edges have been squared off, which retouched() cannot see:
    # the curve below is applied before quantising, so it leaves no comb. What
    # gives it away is the stroke, which comes back narrower than it was drawn
    # -- and ink on paper has never done that.
    grid = find_tracks(ink)
    assert steepened(ink, grid) is None, "a rendered sheet was called steepened"
    assert abs(stroke_fwhm(ink, grid) - STROKE) < 0.05, "drawn width moved"
    hard = (255 * (ink / 255.0) ** 2).astype(np.uint8)
    assert steepened(hard, grid), "squared-off edges were not spotted"
    wide = (255 * (ink / 255.0) ** 0.5).astype(np.uint8)
    assert steepened(wide, grid) is None, "a WIDENED stroke is not this defect"
    # A straight stretch must not register, and this is the property that makes
    # the check worth having: brightness and contrast do not move a half
    # maximum, only CURVATURE does. 3x - 1.0 leaves the stroke on 4.00 px while
    # leaving retouched()'s comb behind, so the two checks see different things
    # by construction rather than by luck.
    flat = (255 * np.clip(ink / 255.0 * 3 - 1.0, 0, 1)).astype(np.uint8)
    assert steepened(flat, grid) is None, "a linear stretch was called steep"
    assert retouched(flat), "the linear stretch should still leave a comb"

    # Something on the sheet that is not a lane, segmented as if it were: the
    # failure a mark printed beside the field causes. A mark six pixels wide
    # beside the field comes back as a lane of its own, and every second after
    # it is shifted by one.
    #
    # The mark is drawn at two thirds of full ink on purpose, so that six
    # columns of it weigh what four columns of stroke weigh. find_tracks bounds
    # a lane's ink from above as well as below now, and a mark laid at full
    # strength is simply thrown out there -- which is the better answer, and
    # leaves this test measuring nothing. What is left for the width warning is
    # exactly this: a mark carrying a lane's worth of ink in the wrong shape.
    marked = np.zeros((len(sheet_ink), sheet_ink.shape[1] + 20), sheet_ink.dtype)
    marked[:, 6:12] = 2 * sheet_ink.max() // 3
    marked[:, 20:] = sheet_ink
    said = _io.StringIO()
    with contextlib.redirect_stdout(said):
        read_curves_page(marked)
    assert "segmented as a lane that is not one" in said.getvalue(), (
        f"a 6 px mark was read as a lane in silence: {said.getvalue().strip()!r}")

    # And the one the width warning cannot catch, because it is a lane wide and
    # at the sheet's own pitch: the scanner's own edge past the end of the
    # field. It is thrown out by weight -- a lane's ink is a stroke, not a
    # slab. Left in, it is a second of nothing in the read, and on a real sheet
    # here it also hid the right-hand clock and cost the retiming one end.
    edged = np.zeros((len(sheet_ink), sheet_ink.shape[1] + 60), sheet_ink.dtype)
    edged[:, :sheet_ink.shape[1]] = sheet_ink
    edged[:, -30:] = sheet_ink.max()
    assert len(find_tracks(edged)) == nlanes, (
        f"a solid edge added {len(find_tracks(edged)) - nlanes} lanes")

    # One pixel darker than the print used to decide the ink level for the
    # whole page, because every threshold here came off max(). On a faint
    # sheet -- and a faint sheet is the one that needs the reader -- a single
    # 255 speck put the threshold above the stroke: ink_rows() answered None
    # for a lane that was plainly there, and ink_lean() stopped reading the
    # skew at all. See ink_level(); the fix was worth 6.6 dB on scan_rows1
    # while a lane was timed by its own ink, as a clockless one still is.
    faint = (sheet_ink.astype(np.float64) * (100.0 / max(sheet_ink.max(), 1))
             ).astype(np.uint8)
    speck = faint.copy()
    speck[len(speck) // 2, 0] = 255
    assert ink_rows(faint[:, :60]) == ink_rows(speck[:, :60]),         "one speck moved a lane's ink rows"
    assert ink_lean(faint) and ink_lean(speck), "one speck hid the page's lean"

    # A pale rim on one side of the stroke, now left and now right, drags the
    # centroid of all the ink and must not drag the dark core's.
    rim = np.zeros((900, 120))
    at = np.round(60 + 6 * np.sin(np.arange(900) / 40)).astype(int)
    for y, c in enumerate(at):
        rim[y, c - 2:c + 3] = 200
        rim[y, c + 3 if y // 30 % 2 else c - 4] = 70
    off = [np.std(lane_centroid(rim, 41, 80, 39, 0.0, core=c) - at)
           for c in (0, CORE)]
    assert off[1] < 0.05 < off[0], f"the dark core moved with the rim: {off}"

    print(f"selftest ok: {n} lanes at {out_rate} Hz, round trip {r:.4f}, "
          f"clock {before:.3f} -> {after:.3f}, two rows a sample {r2:.4f}, "
          f"three {r4:.4f}")


# ------------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def sheet_args(q, out=False):
        """The geometry that decides what a sheet holds -- `print` lays it out
        and `holds` only prices it, so both take the same five."""
        usual = q.add_argument_group("usual")
        usual.add_argument("--rows", type=int, default=1, choices=ROWS,
                           help="printed rows per audio sample (default: 1): "
                                "more rows, closer to the recording, less of "
                                "it on a sheet. On A4: 1 holds 120 s, the "
                                "longest; 2 holds 60 s, for speech; 3 holds "
                                "40 s, for music and the best quality; 4 holds "
                                "30 s and adds little. `read` measures it")
        if out:
            usual.add_argument("-o", "--out",
                               help="output PNG (default: <audio>.png)")
        q = q.add_argument_group("for another paper or printer")
        q.add_argument("--paper", default=PAPER_DEFAULT,
                       help=f"{', '.join(PAPER)}, or WxH in mm (default {PAPER_DEFAULT})")
        q.add_argument("--dpi", type=int, default=DPI,
                       help=f"print resolution (default {DPI}). The sheet's "
                            f"height in px is its sample rate, so this moves "
                            f"the seconds and the Hz together")
        q.add_argument("--margin-mm", type=float, default=MARGIN_MM,
                       help=f"mm the printer cannot reach (default {MARGIN_MM:g})")
        q.add_argument("--pitch", type=float, default=PITCH,
                       help=f"lane pitch in px (default {PITCH:g} = "
                            f"{PITCH * 25.4 / DPI:.2f} mm at {DPI} dpi)")
        return usual

    pr = sub.add_parser("print", help="audio -> a sheet to print")
    pr.add_argument("audio", help="16-bit PCM wav")
    sheet_args(pr, out=True).add_argument(
        "--start", type=float, default=0.0,
        help="seconds to skip before the first sheet")

    hd = sub.add_parser(
        "holds", help="seconds a sheet holds, with no audio to print yet")
    hd.add_argument("seconds", nargs="?", type=float,
                    help="seconds of audio to price in sheets")
    sheet_args(hd)

    rd = sub.add_parser("read", help="a scan -> audio")
    rd.add_argument("scans", nargs="+", help="scanned sheets, in playing order")
    us = rd.add_argument_group("usual")
    us.add_argument("-o", "--out", help="output WAV (default: <first scan>_read.wav)")
    us.add_argument("--denoise", action="store_true",
                    help="turn the paper's hiss down by up to 10 dB; what was "
                         "printed above 1.5 kHz loses 1 to 3 dB with it. "
                         "Needs scipy")
    us.add_argument("--detone", action="store_true",
                    help="take out a steady whistle the scanner or the printer "
                         "left, found by itself above 600 Hz. Needs both clocks")
    us.add_argument("--air", action="store_true",
                    help="keep what the paper has above the printed band, on "
                         "sheets of two rows a sample and up: a brighter "
                         "sound, none of it recorded")
    rd = rd.add_argument_group("when a sheet reads wrong",
                               "all of it is measured off the sheet otherwise")
    rd.add_argument("--rows", type=int, choices=ROWS,
                    help="rows per audio sample, for a sheet with a damaged "
                         "clock: nothing else on it carries the number "
                         "(default: measured off the clocks)")
    rd.add_argument("--upside-down", action="store_true",
                    help="the sheet was scanned the wrong way round: turn every "
                         "scan 180 degrees before reading it. Sheets whose two "
                         "clocks differ turn themselves; this is for one printed "
                         "without clocks, or before the clocks differed")
    rd.add_argument("--aperture", type=float, default=None,
                    help=f"px of lane the centroid looks at; narrower rejects "
                         f"grime, wider sees all of the stroke. Default is "
                         f"{APERTURE:g} px scaled by the sheet's own pitch, "
                         f"which is what the three geometries measured here "
                         f"want; a number given here is taken as it stands")
    rd.add_argument("--pitch", type=float, help="lane pitch in px (default: measured)")
    rd.add_argument("--no-pilot", dest="pilot", action="store_false", default=True,
                    help="ignore the sheet's clock lane and read it as audio")

    sub.add_parser("selftest", help="print a sheet, read it back, check it")

    args = p.parse_args()
    try:
        if args.cmd == "selftest":
            selftest()
        else:
            {"print": do_print, "holds": do_holds}.get(args.cmd, do_read)(args)
    except (ValueError, OSError) as e:          # OSError: Pillow's not-an-image
        raise SystemExit(f"{args.cmd}: {e}")     # an unreadable sheet is an
                                                 # answer, not a stack trace


if __name__ == "__main__":
    main()
