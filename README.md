# paper_sound

Print audio onto paper as a wandering line (soundtrack optical), scan the paper, get the audio back.

Nothing is encoded anywhere. **One lane is one second, one row is one sample**,
so the sheet's printable height in pixels *is* the sample rate and its width is
how many seconds fit. Pitch, rate, lane count and skew are all measured off the
sheet when it is read back — there is no header, no checksum, no metadata. A
sheet is a picture of its own contents.

One A4 sheet at 600 dpi holds **120 seconds at 6780 Hz**, plus two clock lanes.

Code is in `paper-sound/`, the bundled sox in `sox/`, and sheets, scans and
audio in `data/` (gitignored). Commands run from the repository root:

```
python paper-sound/paper_sound.py print data/song.wav -o data/sheet    # -> data/sheet_01.png, ...
python paper-sound/paper_sound.py read data/sheet_01.png -o data/back.wav
python paper-sound/paper_sound.py holds 480 --paper a3                  # what fits, before printing anything
python paper-sound/paper_sound.py selftest
python paper-sound/bench.py data/sheet_01.png data/song.wav            # score a read against the original
python paper-sound/bench.py --same data/a.png data/b.png data/c.png data/song.wav  # one sheet scanned thrice: the median
paper-sound\prep.bat                                                    # data\input.wav -> data\out.wav, ready to print
```

A 120-second recording, on the defaults:

```
$ python paper-sound/paper_sound.py print data/song.wav -o data/sheet
data/song.wav: 120 s at 6780 Hz, 120 per sheet -> 1 sheet
  a4 210x297 mm = 4961x7016 px at 600 dpi, margin 5 mm, pitch 38.7 px = 1.64 mm, clock yes
  data/sheet.png: 120 lanes, seconds 0-120, ink 4712x6780 px = 199x287 mm, margins 5.2 mm sides, 5.0 mm ends

$ python paper-sound/paper_sound.py read data/sheet.png -o data/back.wav
data/sheet.png: 2 clock lanes found, carriage ripple 0.07 samples rms
data/sheet.png: 4961x7016 px, 120 lanes, 6780 Hz
wrote data/back.wav: 813600 samples, 120.0 s at 6780 Hz
```

Lane counts are seconds of sound throughout: the two clocks are printed and
used, and counted by neither side.

Needs `numpy` and `pillow`; `read --denoise`, `picky.py` and `sigdep.py` also need `scipy`.

The program lives in `paper-sound/`, and so do the docs: a first-time guide
(printing, scanning, calibration, testing, the scanner's whine) in
`paper-sound/GUIDE.md`, and the story of what was tried and what each step cost
in `paper-sound/ARTICLE.md`. In Russian: the same guide in
`paper-sound/GUIDE.ru.md` and the same format description as this file in
`paper-sound/README.ru.md`. This file is the format itself. `LAB 38` and the
like in code comments point at a working journal that is not published.

## The carrier

A lane carries its second as a stroke of fixed width wandering inside it. The
sample is the stroke's **position**, read as the ink's centroid across the lane.

Position rather than area, because a centroid is measured against the lane's own
centre and is blind to how much ink landed — print density, exposure and gamma
drop out of the answer. That blindness is the whole reason this shape was
chosen, and it holds **only while the scanner's response is linear**, which is
why the scanning rules below are not a matter of taste.

## What the carrier does to the band

Nothing. A row is not a slit — it does not integrate the sound over its own
duration, it holds one stroke position, which is one sample. A sheet printed and
read back without ever touching paper returns what went in, **flat to 0.05 dB**
from nothing to Nyquist.

Paper is where the top goes, and it does not go the way a filter takes it. The
stroke has to travel `A·2πf/sr` pixels from one row to the next, so speed costs
amplitude and frequency together; ink spreads and glass blurs, both **across
rows**, and rows here are time. While the step per row stays under the stroke's
own width the neighbours overlap and the blur only smooths the position. Once it
does not, the blur mixes two positions that have nothing to do with each other.

So the ceiling is a **slew limit, not a bandwidth**, and it behaves like one.
Measured on three sheets differing only in how much top was printed: at 2600 Hz
+4.3 dB of extra ink came back as +0.7, and at 3000 Hz +6.1 dB came back as
−0.2, while below 1200 Hz the same sheets pass their differences through one for
one. Pre-emphasis buys the first few dB and nothing after — `prep.bat`'s `+4` at
2600 Hz was chosen by ear and sits on the knee; a stronger lift, fitted to the
measured loss, came in level with it on paper at one row a sample (+0.2 dB,
one scan each) and 1.2 to 1.7 dB behind it on voice at two.

What does buy top is `--rows 2`. It halves the step per row for the same audio,
which lifts the ceiling by 6 dB; its measured **+2.5 to +3.0 dB** had no
explanation until this, and the two-row sheet here loses half as much at 2600 Hz as the
one-row sheets do. Lifting the top on **read** buys nothing at all — the paper's
noise is in the same band as the signal, measured at −0.11 dB on one sheet and
+0.06 on another over eight settings of an inverse filter. A mild lift by the
measured fall-off gains 0.1 to 0.4 dB on some recordings, loses 0.1 to 0.3 on
another, and makes the pauses in speech half a decibel noisier.

## Printing and scanning

Print at 100%, actual size, no "fit to page" — the PNG carries its own dpi. If a
sheet comes out faint, print it again darker; do not fix it afterwards.

Lay the sheet against the guide, though the budget for getting it wrong is now
the glass rather than the reader: the grid is cut on a profile summed along the
sheet's own lean, so a synthetic sheet sheared **16 degrees** still reads back
at r=1.0000. What runs out first is the platen -- A4 turned on A4 glass stops
fitting at about 1.2 degrees, its ink block alone at about 3. The scans here
lay at 0.02 to 0.31 degrees. Until the profile followed the lean the limit was
0.33 degrees, one lane pitch, and what failed there was the cut.

Scan at the same dpi with **every adjustment off**: no auto-contrast, no
levels, no white or black point, no sharpening, no deskew, not bitonal. 8-bit or
16-bit, either reads the same -- the depth is scaled on the way in and every
number here was measured at 8.

Greyscale or colour is the scanner's business rather than the format's, and it
is worth trying both: on the flatbed here the greyscale mode tops out at 151 of
255 between paper and ink while the colour mode reaches 219 in luma and 254 in
red, and that range is the partial-coverage edge the sub-pixel position lives
in. A colour scan gives up a quarter of a dB at most to the luma mix (on one
colour scan here blue alone reads 0.2 dB better, red 0.1 worse) and three
times the file; and on four grey scans here the three
channels came back byte-identical, so it costs nothing at all to hand this
program a colour file.

Setting a white point is the risky one. On one light print it cost **8.6 dB, in
silence, and could not be undone**; zeroing everything paler than 4 parts in 255
was enough to do it. (That is an earlier reader's number, and the scan is not
kept. Three scans here with darker ink lose nothing even at 32 parts.) The pixels that operation throws away are the partial-coverage ones at the
stroke's edges, and those are the whole of the sub-pixel position: a 4 px stroke
sitting at x.3 differs from one at x.7 only in how its two edge pixels share the
ink. It bites hardest when the print came out light, because then the white
point reaches into the ink instead of into the paper.

`read` says when it sees the signature of a tone curve:

```
sheet.png: levels have been adjusted after scanning (128 empty histogram
bins). That may have cost nothing, or it may have cost 8 dB -- nothing in the
image says which. If this read is disappointing, rescan with every adjustment
off
```

There is a second check beside it, for the damage that leaves no comb. A curve
applied inside the scanner lands before the value is quantised, so the histogram
comes back innocent -- and what gives it away instead is the stroke, because the
sheet prints a known width. Ink on paper only ever spreads: a 4 px stroke comes
back 4.32 to 4.59 px on the six scans here that read well, and 4.00 exactly on a
sheet that never met a printer. Two scans from one flatbed read **3.2 px**,
which paper cannot do: the one-row sheet is lost at 0.06, and the two-row one
read 0.64 until the clocks timed every lane and reads 0.98 now. `read` says so:

```
sheet.png: the stroke measures 3.2 px where it was printed 4.0, and ink on
paper only ever spreads. Something in the scan is steepening the edges --
sharpening, or the scanner's own contrast -- and the pixels it is squaring
off are the sub-pixel position itself
```

The two checks see different things by construction: brightness and contrast do
not move a half maximum, only curvature does, so a straight stretch leaves the
stroke on 4.00 px and leaves a comb, while a curve inside the scanner leaves no
comb and narrows the stroke.

A scanner's own output fills its histogram; stretching it spreads the same
values over a wider range and leaves a comb of empty bins. Measured: 0 empty
bins on a sheet straight out of `print`, 4 on a raw scan, 128–133 on retouched
ones. The note cannot say whether the retouching *hurt* — three ways of
measuring that from the image alone were tried and all three failed, one of them
ranking the ruined scan cleaner than the intact ones. It reports what it found
and what to do.

## What the two corrections are worth

Both were measured the same way on thirteen scans of printed sheets, and the
scans disagree about which one matters. Four of them:

| scan | leans by | raw read | + skew estimate | + clocks | **skew is worth** | **the clocks are worth** |
|---|---|---|---|---|---|---|
| `01.png` | 3.8 px | 5.3 dB | 5.3 dB | 11.8 dB | **0.0 dB** | **+6.5 dB** |
| `scan_rows1.png` | 8.4 px | −2.3 dB | −2.3 dB | 12.1 dB | **0.0 dB** | **+14.4 dB** |
| `sheetB_scan.png` | 31.9 px | 4.0 dB | 4.4 dB | 12.1 dB | **+0.4 dB** | **+7.7 dB** |
| `sheetD_scan3.png` | 32.8 px | −3.9 dB | 8.8 dB | 14.5 dB | **+12.7 dB** | **+5.8 dB** |

None of these is a property of this reader, and none is knowable before the
sheet is on the platen. A lean mostly shows as a slow slide inside each lane,
which levelling the lanes (below) takes off by itself; the estimate pays where
the window would lose the stroke without it.

So read the table as insurance rather than as gain. The premium is fixed and
small — the skew estimate costs nothing and needs no mark on the page, the
clocks cost two lanes, 1.6% of the sheet — and the payout is whatever that day's
scan happened to need. On eleven of the thirteen scans the skew
estimate is worth from −0.4 to +2.0 dB, on the other two 12.2 and 12.7; the
clocks run from 4.0 dB to 14.4 dB. Keeping both is justified by the worst sheet, not by the average.

**The skew estimate** is one line fitted to the mean of every lane's centroid:
each lane holds a different second, so content cancels as the square root of the
lane count and geometry survives.

**The clock lanes** buy the one thing the sheet cannot otherwise give up. A
scanner does not advance one row per row, and its carriage ripple is a timing
error shared by every lane — purely vertical, so it leaves no horizontal trace
and no other measurement on a finished sheet can see it. The two are printed
at different rates — 32 samples a cycle on the left, 20 on the right — which
breaks the sheet's one symmetry: which clock reads back first says which way
up the sheet went on the glass, so an upside-down scan turns itself.

The two clocks are not averaged. They disagree — 0.61 raw, 0.82 once each one's
own straight line is removed — and the disagreement is a slope: −1.24 samples
across the left clock's lane against +1.63 across the right. A carriage rippling
vertically cannot do that; the sheet's own geometry can. So each lane is timed
off its own point on the line between the two, which needs no choice about which
end to trust. The average is not an option: timed off it, `sheetB_scan.png` reads
−3.5 dB instead of 12.1.

## Each lane is levelled before the join

A lane is read a fraction of a pixel to one side of its neighbour, which makes a
step at the join. Taking the slow wander off the joined sound spread that step
into both lanes. So each lane's own wander comes off first, with the average cut
short at the lane's ends. One scan of each of 62 sheets of paper: every one
gains, **+0.10 dB** on average at one row a sample, +0.16 at two and +0.56 at
three and four, up to +0.71. Sound from 40 Hz up is left as it was. A one-row
sheet that never met a printer can lose by it: 39.2 dB to 37.7 on one.

## The dark core of the stroke

A printed stroke has a dark middle and a paler rim. On a sheet of two rows a
sample and up the reader takes half of the stroke's own darkness off every pixel
of the lane, drops what falls below zero, and measures the middle of what is
left. The darkness is measured lane by lane, so a pale print is cut lower than a
dark one. There is no option for it: the rows come off the clocks, and where
neither clock can be read all of the ink counts, as it always did.

On the 29 such sheets scanned here since October, from inkjets and lasers, it is
worth **+0.35 dB** on average, from +0.09 to +0.66. At one row a sample some
printers gain and others lose, -0.32 to +0.37, so there it stays off. It wants
the scanner's own output: three older scans whose software had already turned
over 80% of the page pure white lost 0.1 to 0.7 dB to it.

## Options

### `print`

| option | default | what it does |
|---|---|---|
| `audio` | | the 16-bit PCM wav to print |
| **usual** | | |
| `--rows` | `1` | rows of paper per audio sample. At `2` the stroke moves half as far per row, a lane holds half a second, and a sheet holds half the audio: half the paper for **+2.5 to +3.0 dB** (measured on paper with this knob, medians of the scans of a two-row and a one-row sheet of the same audio: 14.6 dB against 12.1 on the old printer, 14.8 against 11.8 on an inkjet, 14.6 against 11.8 on a laser). The clocks carry the number themselves -- their period is printed in samples and comes out twice as long on paper -- so `read` needs no flag |
| `-o, --out` | `<audio>.png` | output name; becomes `<out>_01.png`, `_02`… across sheets |
| `--start` | `0.0` | seconds to skip before the first sheet |
| **another paper or printer** | | |
| `--paper` | `a4` | `a4/a3/a5/letter/legal`, or `WxH` in mm |
| `--dpi` | `600` | print resolution — and therefore the sample rate, since the printable height in pixels is it |
| `--margin-mm` | `5` | paper the printer cannot reach, per edge |
| `--pitch` | `38.7` | lane pitch in px, 1.64 mm at 600 dpi. Sets how many seconds a sheet holds: 120 on A4 at the defaults. Under 9 px the stroke has no room left to swing in, and printing refuses rather than laying the sound down inverted |

Which `--rows`, on A4:

| `--rows` | a sheet holds | take it for |
|---|---|---|
| `1` | 120 s | the longest recording |
| `2` | 60 s | speech: the largest step up in quality |
| `3` | 40 s | music, and the best quality |
| `4` | 30 s | little more than `3`; on speech nothing sure |

The clocks are not optional any more: their own table above prices them at
1.6% of the sheet for 4.0–14.4 dB, and no sane run declines that.

### `holds`

The same sum `print` does, without a wav: how many seconds a sheet holds on
this paper, margin and pitch. Takes the same five geometry options as `print`
(`--paper`, `--dpi`, `--margin-mm`, `--pitch`, `--rows`), plus an optional
number of seconds -- and then says what they cost in sheets.

```
$ python paper-sound/paper_sound.py holds 480 --paper a3 --rows 2
a3 297x420 mm = 7016x9921 px at 600 dpi, margin 5 mm, pitch 38.7 px = 1.64 mm, 2 rows a sample
  86.5 s at 9685 Hz a sheet, clocks yes
  480 s of audio -> 6 sheets
```

Seconds and Hz are printed together because they are the same sheet: the
printable height in pixels **is** the rate, and `--pitch` is pixels too, so
twice the `--dpi` buys twice the seconds, twice the Hz and a lane half as wide
in mm. "120 seconds" without the rate is not an answer.

`capacity()` does the sum and `print` lays the sheet out by its numbers:
`test_seconds.py` prints exactly one sheet of audio and one second more, and
checks that one sheet comes out and then two.

### `read`

Everything about the sheet is measured off it. `--denoise`, `--detone`
and `--air` change the sound and go together or alone, `--air` from two rows a
sample up; the rest is for when a measurement goes wrong.

| option | default | what it does |
|---|---|---|
| `scans` | | one or more sheets, in playing order |
| **usual** | | |
| `-o, --out` | `<first scan>_read.wav` | output wav |
| `--denoise` | off | turn the paper's hiss down by up to 10 dB. On one inkjet sheet of voice 11.9 → 13.7 dB, on a laser one 13.5 → 13.9, on music without pauses nothing gained. What was printed above 1.5 kHz loses 1–3 dB. Needs `scipy` |
| `--detone` | off | take out a steady whistle the scanner or the printer left, up to three of them, 20 Hz around each. Finds them itself above 600 Hz and prints where they were. A long note is safe: a whistle has to be on both clock lanes as well, where no music is, so a sheet without two clocks is left alone. Faint whistles are missed rather than guessed at |
| `--air` | off | on sheets of two rows a sample and up, keep what the paper has above the printed band, up to twice its width. Sounds brighter, but **none of it was recorded**: it is the ragged edge of the ink, partly following the speech. The audio below it is unchanged, the wav comes out at twice the rate. Goes well with `--denoise`, which quiets it in the pauses |
| **when a sheet reads wrong** | | |
| `--rows` | measured off the clocks | rows of paper per audio sample, for a sheet printed at `2` and up whose clocks are damaged: nothing else on a sheet carries the number. Thinning takes **both** clocks agreeing: reading one row as two costs the top half of the band (35.8 dB against 16.7) and the wav will not give it back, while reading two as one costs a `sox speed` and nothing else, so a lone clock buys the cheap mistake and names the flag |
| `--upside-down` | off | turn every scan 180° before reading — only for sheets that cannot say which way up they lay, see below |
| `--aperture` | `8` px scaled by the sheet's pitch | px of lane the centroid looks at. The one knob that still moves the score — see below |
| `--pitch` | measured | force the lane pitch in px, if segmentation missed |
| `--no-pilot` | clocks used | read the clock lanes as audio, giving up the timing: r 0.971 → 0.856 on one sheet, 0.970 → 0.608 on another |

The knobs that used to sit here — `--sticky`, `--hp`, `--declick` — were swept
over a real sheet and moved r by 0.0002 to 0.002. Their mechanisms are real,
so they live on as constants at the top of `paper_sound.py`; anyone
re-measuring them edits the constant. `--guard` is gone entirely: cropping
rows off a lane's ends was inert up to 4 and collapsed the read at 8, and a
knob with no value between "keep them" and "broken" is not a knob.

#### `--upside-down` is for sheets that predate the two clock rates

A sheet used to be symmetric: turned 180 degrees it was still a block of
evenly spaced lanes with a clock at each end, and nothing on it said which end
was the top. Now the two clocks are printed at different rates, so which one
reads back first says which way up the sheet lay, and `read` turns an
upside-down scan by itself, per sheet, saying so when it does — a stack where
only some sheets went on the glass backwards reads in one run. One old sheet
here, scanned upside down, scored 0.000 as it lay and 0.965 turned; a new
sheet turns itself before that can happen.

The flag remains for a sheet that cannot say: printed without clocks, or
printed before the rates differed. **Such a sheet now names itself:** finding
the same rate at both ends, `read` prints that this sheet cannot say which way
up it lay and offers the flag. Staying quiet here is not an option -- it is the
one case where a sheet plays backwards and no measurement anywhere reports a
fault. `04.png` in this set is exactly that sheet: 0.005 as it lay, 0.597
turned. It turns the array, not the file -- the
scan on disk stays the original. A 180 degree turn is exact and lossless on
pixels, so a sheet read this way scores what it would have scored the right
way round: **0.9999 both ways** on the same sheet here. Get it wrong in
either direction and the read is obvious rubbish, r around 0, not a subtly
worse version of the recording. The flag applies to every scan in the list.

#### `--aperture` is the only one that still moves the score

Measured at the default pitch on a sheet that was never printed and on four
that were, dB:

| aperture | never printed | `sheetB_scan`, rows 1 | `01`, rows 1 | `sheetD_scan1`, rows 2 | `laser_D_1`, rows 2 |
|---|---|---|---|---|---|
| 3 px | 10.7 | 5.5 | 4.4 | 13.5 | 13.9 |
| 4 px | 14.5 | 9.3 | 8.4 | 13.9 | 14.7 |
| 6 px | 24.1 | 11.9 | 11.4 | **13.9** | 14.8 |
| **8 px** (default) | **35.6** | **12.1** | **11.8** | 13.7 | **14.9** |
| 16 px | 27.5 | 11.9 | 11.5 | 11.6 | 12.8 |

A wide window sees all of the stroke; a narrow one rejects the grime beside it.
At one row the stroke moves far enough in a row to need the width, and 3 px
costs 7 dB on paper; at two rows it moves half as far, and too wide is the side
that costs.

**Leave it at the default.** No printed sheet here beats 8 px by more than
0.2 dB. An earlier reader did best at 3 px on one noisy scan, by 0.15 dB; no
scan here repeats that.

**The window follows the pitch.** `APERTURE` is tuned at 38.7 px, and what it
has to hold is the smear one row of a moving stroke leaves -- which grows with
the lane, because the excursion does. The default is therefore
`8 * pitch / 38.7`, with the pitch measured off the sheet itself. Optima taken
on three geometries: **4 px at pitch 18.4, 8 at 38.7, 16-24 at 77.4.** Reading
the wide sheet at 8 costs **6.3 dB**; on sheets at the standard pitch the rule
changes nothing (37.4 px asks for 7.7 px of window instead of 8, and every
score holds to four figures). A number given on the flag is used as it stands.

## Known limits

- **The limit on crookedness is the size of the glass.** It used to be the lane
  pitch, and it belonged to the cut: lanes are cut as vertical columns, so a
  sheet sheared by more than one pitch put a lane at the top of the page over
  its neighbour's columns at the bottom, and the profile the grid is cut on --
  summed straight down -- smeared into lanes that were never printed. That
  profile is summed along the sheet's own lean now, which is index arithmetic
  and costs no decibels: nothing is resampled, no sub-pixel position is
  quantised. Measured on 6780 rows at a 38.7 px pitch, r against what was
  printed: 42 px of shear read -0.0071 before and 1.0000 now, and so do 240 px
  and 1920 px, the last of which is 16 degrees. The shear is measured off the
  ink's own edges -- a sheared page leans its ink block with it, and that
  measurement owes nothing to what was printed. Past this the ceiling is
  physical: A4 turned on A4 glass stops fitting at about 1.2 degrees and the
  ink block at about 3, so what is needed there is a bigger scanner and not a
  different algorithm. The same edge measurement AIMS the drift estimate's
  first pass, and the aim is what carries a crooked sheet: one drawn with 40 px
  of shear read back at 0.27 before it and 1.0000 after. The fit per strip of
  rows on top is for a page that bends. Here that is the inkjet at three and
  four rows a sample, some 3.4 px off a straight line: +0.2 and +0.46 dB over a
  single line. On nearly every other sheet it is worth under 0.1 dB.
- **The two clocks disagree by a slope**, as above. Riding the line between them
  handles it; what is left is the shared wiggle.
- **Some of the carrier's headroom is still unspent.** A sheet that never left
  the computer reads back at **35.6 dB**; ordinary speech on paper reads at **11 to 12**, and at
  **13.7 to 15.4** at `--rows 2`. Some
  twenty decibels go between the printer and the glass, and this much of them
  now has a name. **Already won back** by the reader: carriage ripple and
  each lane's own start, 4.0-14.4 dB (the clocks); skew, up to 12.7 dB (the
  estimate); the centroid aperture, up to 6.3 dB on a sheet at a non-default pitch, which is why the window now follows
  it. **Named but not won back:** vertical print/scan blur, measured on paper --
  stepping around it is worth +2.5 to +3.0 dB (`--rows 2`, measured with the knob) at
  the price of half the sheet, which makes it a cost line rather than an
  exclusion. It has now been sized as well: a cross sheet through two printers
  and two scanners puts the blur down the page between 1.10 and 1.44 px of
  gaussian sigma, 1.10 in the best of the four corners. That
  is the format's largest single loss, some 17 dB, and nothing here goes below
  it. And the scanner's
  own 823 Hz stripe, +16.7 dB over the source inside the band, which the reader
  takes out only when asked, with `--detone` -- a periodicity of **8.00 scan rows**, which is the
  glass rather than the print: it lands at an eighth of the sheet's paper-row
  rate, so the same stripe sings at 1646 Hz on a `--rows 2` sheet, and another
  scanner will have a period of its own. The remainder is not broken down: impulse noise,
  intensity gamma and plain print and scan grain, in proportions nobody has
  measured.
- **More than two edges in a lane: asked, and closed.** A stroke gives its lane
  two edges; a grating of N bars would give 2N, which by the edge count is N
  times the information. The paper does not hand it over. A strip of nine
  gratings beside a reference stroke was printed and measured: on
  **still** bars the grating wins by 8 dB. But the format moves its grating with
  the audio, and a moving one lives only while the vertical blur is small --
  0.65 px is the crossover, against the 1.10 measured. No corner of the square
  reaches it, so the stroke stays the format. `grating.py` and `slip.py`, which
  asked, are in git under the tag `tools-dropped`.
  Two more things came off that sheet: the blur's asymmetry belongs to the
  **printer**, its paper feed rather than the scanner's carriage (one printer
  reads 0.57 and 0.31 down over across on two pieces of glass, the other 1.05
  and 1.20), and the flat contrast loss at coarse pitches is the **glass** and
  its flare -- which the format never collects, because the scanner that flares
  less is the softer one where the format lives.
- A sheet that should carry clocks and has none prints a warning — it was
  printed without them, or the lane grid is miscounted. Finding only one prints
  a warning too, and names the lanes the two clocks sit on: a clock short of the
  edge is the grid having overrun the field, and every lane past it is a second
  of nothing on the end of the read.
- **A lane carries a fixed amount of ink**, so the segmentation bounds it from
  above as well as below. A stroke of one width down a fixed number of rows
  weighs the same however far it wanders — 0.82 to 1.10 of the median across the
  five printed and scanned sheets here and two straight out of `print` — while
  the scanner's own edge, cut at the sheet's own pitch because a grating does
  not care what it is measuring, sits at 1.8 to 5.7 of it. One of the six scans
  here carried four such lanes past its right-hand clock: it read 125 lanes and
  one clock, and reads 120 lanes and two clocks now, at 2.33 samples rms of
  ripple against the 6.06 one end alone reported.
- A lane much narrower than the rest prints a warning: lanes are all one pitch,
  so one at half the median is something else on the sheet being segmented as if
  it were a lane — a printed mark, a punch hole — and every second after it is
  shifted. Measured narrowest against the median: 0.95 and 0.77 on clean sheets,
  0.22 on one carrying a mark beside the field. What the width catches is what
  the weight above does not: a mark carrying a lane's worth of ink in the wrong
  shape.

## Files

Printing and reading need only the first two; they work copied into a folder of
their own.

| | |
|---|---|
| **needed** | |
| `paper_sound.py` | the format: print, holds, read, selftest |
| `read_tracks.py` | raster work — loading a page, cutting it into lanes, resampling |
| **handy** | |
| `prep.bat` | gets speech ready to print; uses SoX |
| `topdf.bat` | PNG sheet to PDF, to print at exactly 100%; uses `img2pdf` |
| **measuring** | |
| `bench.py` | scores a read against the audio that was printed |
| `score.py` | the same for two finished wavs |
| `align.py` | where a read slipped in time, second by second |
| `slope.py` | read error against the steepness of the stroke |
| `spec.py` | what the read has in its spectrum that the print did not |
| `diversity.py` | what averaging several scans of a sheet buys |
| `sigdep.py` | how much of the error follows from the stroke's shape; needs `diversity.py` |
| `cmp_picky.py` | two reads of one sheet on one metric |
| **the rest** | |
| `cut_lanes.py` | cuts a scan into one picture per lane, for other readers |
| `picky.py` | one such reader: a port of Patrick Feaster's Picture Kymophone |
| `test_seconds.py` | tests for the measuring scripts and for what a sheet holds |

How to run them is in [GUIDE.md](paper-sound/GUIDE.md).

`paper_sound.py selftest` prints a sheet, reads it back and checks the geometry,
the resampler's anti-aliasing, the skew estimate against a sheet drawn crooked,
the clock against a sheet whose rows have been rippled, the upside-down turn off
the two clock rates, the ink bound that throws out the scanner's own edge,
and both warnings above. It touches
no files outside a temporary directory.
