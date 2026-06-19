# freeswimming_analysis

Tools for analyzing free-swimming mormyrid recordings. Three stages:

1. **Extract** — pull **TTL pulse times** (camera triggers) and a **single,
   non-redundant set of EOD discharge times** from a Spike2 `.smrx` recording.
   → `code/extract_eod_ttl.s2s`
2. **Synchronize** — build a video whose frames are locked to the TTL pulses,
   with a mono audio track that pops at every EOD time.
   → `code/make_synced_video.py` (see [Make a synchronized video](#make-a-synchronized-video))
3. **Track** — find the fish in each frame and measure its distance to the
   central stationary object (no deep learning).
   → `code/track_fish.py` (see [Track the fish](#track-the-fish))

## The recording

Three channels:

| Channel         | Kind                | What it is                       |
| --------------- | ------------------- | -------------------------------- |
| TTL             | event/marker        | sync pulses                      |
| EOD electrode 1 | waveform (100 kHz)  | one of two electrodes            |
| EOD electrode 2 | waveform (100 kHz)  | the perpendicular electrode      |

The two EOD channels are **two perpendicular electrodes recording the same
fish**. As the fish swims and reorients, its dipole field projects differently
onto each electrode, so a discharge that is near-null on one electrode is strong
on the other. The two channels are therefore *redundant by design*: the script
**combines** them so that an EOD missed on one electrode is recovered from the
other, yielding **one** time per discharge — not two separate spike trains.

## Run the script

`code/extract_eod_ttl.s2s` does everything automatically.

1. Open the `.smrx` file in Spike2 (it must be the **front** window).
2. Open `code/extract_eod_ttl.s2s`, edit the **USER SETTINGS** block at the top —
   at minimum set **`trial$`** — then press **Run** (or `Ctrl+Shift+R`).
3. It scans both EOD channels (progress prints to the Log), merges them, and
   writes two text files. A summary prints to the Log.

Channels are **auto-detected** by default (`ttlChan% = eod1Chan% = eod2Chan% = 0`):
the TTL is the event/marker channel, the EODs are the two waveform channels. Set
the channel numbers explicitly to override.

### Output

```
output_data/<trial$>/ttl.txt   one TTL time (seconds) per line
output_data/<trial$>/eod.txt   time(s) <TAB> amplitude(V) <TAB> source
                               source = 1 | 2 | both  (which electrode(s) saw it)
                               first line is a "#"-prefixed header
```

`baseDir$` sets where `output_data/` lives (currently this repo; set to `""` to
put it next to the data file instead).

> **Folders are not auto-created.** On this network share Spike2's `FilePathSet`
> cannot create directories, so the script can't either. Create
> `output_data/<trial>/` before running to get the tidy per-trial layout. If that
> subfolder is missing, the script **falls back** to flat files
> `output_data/<trial>_ttl.txt` / `output_data/<trial>_eod.txt`, and the Log prints
> exactly where each file landed.

## Settings & tuning

| Setting             | Default  | Meaning / when to change |
| ------------------- | -------- | ------------------------ |
| `thrAbs1`/`thrAbs2` | `0.05` V | Fixed detection threshold per channel. EODs are ~1 V, baseline noise ≤2 mV, so 0.05 V cleanly separates them. Lower toward 0.02 V if weak EODs are missed; raise if noise sneaks through. |
| `thrSD`             | `5.0`    | Fallback only — used when the matching `thrAbs` is `0`. Threshold = `thrSD ×` baseline SD. Unreliable here (a quiet baseline window makes 5×SD land in the noise), which is why fixed `thrAbs` is used. |
| `refrac`            | `0.005` s | Per-channel dead time after a peak → one detection per pulse. Kept below the 8 ms minimum observed inter-EOD interval. |
| `mergeWin`          | `0.005` s | Cross-electrode coincidence window: detections this close on the two electrodes are the same discharge and collapse to one. Must stay below the 8 ms min IPI. |
| `decim%`            | `10`     | Inspect every Nth sample (`1` = off). 100 kHz is far more than needed to *timestamp* pulses; `10` → 10 kHz effective, 0.1 ms precision, ~10× faster. Timing precision = `decim% / sampleRate`. |

### How the merge works (and how to sanity-check it)

Peaks are detected independently on each electrode (rectified signal crossing the
threshold, with the refractory enforcing one time per pulse). The two time lists
are then merged: detections within `mergeWin` collapse into a single event,
keeping the larger-amplitude electrode's time and tagging the `source`.

The Log prints per-channel counts, the merged count, and a `both / ch1-only /
ch2-only` tally. **The merged count should sit near the _larger_ of the two
per-channel counts, not their sum.** Near the sum → `mergeWin` too small
(coincident discharges not collapsing). Well below either channel → `mergeWin`
too large (distinct EODs merging). The single-electrode tallies show how often
each electrode rescued an EOD the other missed.

## Validated run

`GNat_C1-FirstIntro.smrx` (100 kHz, 1740.9 s) with the defaults above:

```
TTL channel 3 : 21628 events  -> ttl.txt
EOD ch1 (1)   : 28442 peaks
EOD ch2 (2)   : 28515 peaks
Merged EODs   : 28614          -> eod.txt
  both electrodes: 28343   ch1 only: 99   ch2 only: 172
Recording     : 1740.9 s   mean merged EOD rate = 16.44 Hz
```

The electrodes agree on ~28,343 of ~28,500 discharges and the merged count is
just above the larger channel — exactly the expected signature of a clean,
well-merged extraction.

## Manual fallback: do it in the Spike2 GUI

If you ever need to bypass the script:

**TTL times** — click the TTL channel, then `File → Export As… → Text`, range
**All**, that channel only. An event/marker channel exports its times directly.

**EOD peaks** — `Analysis → New Memory Channel`, source = an EOD waveform channel,
detection = **Peak**, amplitude threshold ~0.05 V, minimum interval ~5 ms. Repeat
for the second channel, export each to text, then **merge** the two lists
(combine, sort, drop any time within ~5 ms of the previous — that's the same
discharge on both electrodes). Step 4 by hand is the tedious part the script
automates. (Exact menu labels vary between Spike2 versions.)

## Make a synchronized video

`code/make_synced_video.py` combines the camera frames with the extracted times
into one MP4: each TIFF is shown at its TTL pulse time, and a mono audio track
emits a short **pop** at every EOD. Needs `python3` + `numpy` + `ffmpeg` (local;
not the HPCC).

```bash
python3 code/make_synced_video.py \
  --images "/path/to/<trial>/frames"        `# dir of frame_*.tiff` \
  --ttl    output_data/<trial>/ttl.txt \
  --eod    output_data/<trial>/eod.txt \
  --out    output_data/<trial>/<trial>_synced.mp4
```

Output: H.264 + AAC MP4, video frames at exactly their TTL times (~30 fps), audio
pops aligned to true EOD times to well under 1 ms.

### How frames map to TTL pulses

The camera saves **one TIFF per TTL pulse**, but the DAQ fires a handful of
**surplus trigger pulses at the start** while arming, before the first frame is
committed to disk (e.g. 598 extra for `GNat_C1`, 2 for `GNat_T1_firstIntro`,
sometimes with multi-second false-start gaps). The TIFFs themselves carry **no
timestamp metadata**, so the script aligns the **last _N_ TTL pulses** (where
`N` = number of TIFFs) to frames `0…N-1` — discarding the leading warm-up pulses.
It **asserts the trailing block is gap-free** (no interval > 50 ms) and prints
how many pulses it dropped, so a trial that violates the assumption fails loudly
instead of silently misaligning. Frame timing uses the **true per-pulse TTL
deltas** (an ffmpeg concat list), so the video tracks any clock jitter exactly.

> Frames are named `frame_0000.tiff … frame_NNNNN.tiff` with **mixed 4-/5-digit
> padding**, so they are sorted **numerically** (not lexically, which would put
> `frame_10000` before `frame_2000`). A stray `Thumbs.db` is ignored. Note the
> image folder layout varies per trial (e.g. `GNat_C1/GNat_C1/` is nested,
> `GNat_T1/` is flat) — pass the exact directory to `--images`.

### The pop sound

Each EOD renders a decaying sine "pop" (constant loudness). The shape is tuned to
loosely mimic the real 2–3 ms biphasic EOD — controlled by constants at the top
of the script:

| Constant     | Default   | Meaning |
| ------------ | --------- | ------- |
| `POP_FREQ`   | `800` Hz  | Pitch. Lower = deeper/rounder, higher = tinnier. |
| `POP_TAU`    | `0.0015` s| Decay time. Shorter = more of a click; longer = a ringing tone. |
| `POP_LEN_MS` | `8` ms    | Rendered length (mostly decayed well before the end). |
| `POP_AMP`    | `0.7`     | Peak amplitude (0–1). |

### Fast iteration on the sound

Re-encoding all the frames takes minutes; tweaking only the audio should not.
Pass `--audio-only EXISTING_MP4` to **stream-copy the already-encoded video** and
swap in a freshly rendered audio track (a few seconds). Edit a `POP_*` constant,
then:

```bash
python3 code/make_synced_video.py --images … --ttl … --eod … \
  --out output_data/<trial>/<trial>_synced.mp4 \
  --audio-only output_data/<trial>/<trial>_synced.mp4
```

## Track the fish

`code/track_fish.py` finds the fish in every frame and reports its distance to a
central stationary object — **without DeepLabCut**. The overhead IR video is badly
overexposed and the surface ripples, but the fish is reliably the *darkest coherent
moving blob* in the pool, so classical computer vision is plenty. Needs `python3` +
`numpy` + `scipy` + `Pillow` + `ffmpeg` (local; not the HPCC). No OpenCV/containers.

```bash
python3 code/track_fish.py \
  --images "/path/to/<trial>/frames"      `# dir of frame_*.tiff` \
  --out    output_data/<trial>/<trial>_track.csv \
  --ttl    output_data/<trial>/ttl.txt    `# optional: adds a real time per frame` \
  --eod    output_data/<trial>/eod.txt    `# optional: eod 1/0 column + overlay pops` \
  --pool-diameter-cm 122                   `# enables the cm column` \
  --overlay                                `# optional: QC video with markers`
```

Output CSV columns: `frame[,t],x,y,dist_px,dist_cm,detected,area[,eod]`. Coordinates
and distances are in **full-resolution pixels** (detection runs downscaled
internally, but results are scaled back). `detected=0` marks carried-forward frames
(see below). With `--eod`, the `eod` column is **1** if the fish discharged during
that frame's interval, else **0** (needs `--ttl` to map EOD times onto frames).

### How it works

1. **Background.** A temporal **median** of frames sampled across the recording
   (`--bg-samples`, default 80) — the still pool + central object, with the moving
   fish averaged out. Cached to `<out>_bg_ds<N>.npy`.
2. **Pool ROI (automatic).** The pool is the large mid-gray region; everything
   outside is the **saturated-white surround**. So the pool is found as the largest
   connected component of "darker than `--white-thresh`" (default 248), hole-filled
   — this traces the real oblong/faceted edge exactly and excludes out-of-pool
   reflections, no clicking. Its equal-area diameter, with `--pool-diameter-cm`,
   sets the px→cm scale. (If auto-detection ever picks the wrong region, trace it
   by hand with `--rim X1 Y1 X2 Y2 X3 Y3 …`, which overrides it with a polygon.)
3. **Calibration (one click).** The background pops up with the auto-detected pool
   outlined; **click the central object** (the distance reference — it need not be
   at the pool's center). Saved to `<out>_calib.json` and reused on later runs.
   (Headless? Pass `--object X Y` to skip the click.)
4. **Detect.** Per (downscaled) frame: keep pixels **darker than the background**
   (`bg − frame > --dark-thresh`; this ignores bright glare/specular ripple),
   restricted to the eroded ROI. Among blobs in the area band
   (`--min-area`…`--max-area`) and within `--max-jump` of the last position, take
   the one scoring highest on *darkness × √area* (with a proximity bias). Distance =
   blob-to-object. After `--reacquire-after` consecutive misses the tracker drops
   the proximity gate and may re-lock anywhere.

### Performance

Frames are LZW-compressed TIFFs whose **decode** (~20 ms each) dominates, so
decoding is **threaded** (`--threads`, default 8; PIL releases the GIL) and
detection runs on a **downscaled** copy (`--downscale`, default 3 → ~9× less
compute, and the averaging actually raises the fish's signal vs ripple). A full
~21k-frame trial runs in **~2–3 min** (was ~20 min full-res/serial).

Tune fast on a slice with `--start/--stop/--stride` (the cached background and
calibration are reused), e.g. `--start 10700 --stop 11300 --overlay` previews 600
frames in seconds. The overlay draws the **ROI boundary** so you can confirm the
detected pool traces the whole pool and excludes the corners; if a wall-hugging
fish is being clipped, lower `--roi-margin` (or nudge `--white-thresh`).

### The hiding-fish case

When the fish parks motionless (often against the wall) it **merges into the median
background** and produces no diff signal. Those frames are flagged `detected=0` and
the **last position is carried forward** (distance is unchanged anyway); after
`--reacquire-after` consecutive misses the tracker may re-lock anywhere. A high
carried-forward count just means the fish sat still a lot; *teleport jumps* in
`dist_cm` are the real bug (ripple/meniscus mis-detection) — see tuning below.

### Tuning

Detection knobs operate at the **downscaled** working resolution.

| Flag                 | Default | When to change |
| -------------------- | ------- | -------------- |
| `--dark-thresh`      | `12`    | Lower if a faint/edge fish is missed; raise if ripple is detected as the fish. |
| `--min-area`/`--max-area` | `8`/`400` | Tighten the blob-size band to reject ripple specks or large diffuse glints. |
| `--white-thresh`     | `248`   | bg ≥ this is the bright surround. Lower if auto-detect leaks past the pool edge; raise if it eats in. (On a sharp white edge this has little effect — adjust `--roi-margin` instead.) |
| `--roi-margin`       | `0.03`  | Shrink the ROI inward by this fraction of the pool radius (drops the rim/meniscus). **`0` = right at the gray edge; negative grows outward** for a cushion. If a wall-hugging fish is clipped, use `0` or e.g. `-0.02`. |
| `--max-jump`         | `40`    | Max plausible per-frame move; lower to suppress teleport spikes, raise for a fast fish. |
| `--reacquire-after`  | `30`    | Consecutive misses (stationary/hidden fish) before the proximity gate is dropped and the tracker may re-lock anywhere. |
| `--downscale`        | `3`     | Lower (e.g. 2) for a tiny/faint fish at the cost of speed. |
| `--pool-diameter-cm` | —       | Real pool diameter; omit to get pixels only. |
| `--rim`              | —       | `X1 Y1 X2 Y2 …` (≥3 pts) to trace the pool by hand, overriding auto-detection. |
| `--eod`              | —       | EOD times file: adds the `eod` 1/0 column and (with `--overlay`) the pop audio + pulse marker. |
| `--eod-decay`        | `0.12`  | Overlay marker cool-down time constant (s). Each EOD flashes the ring hot-red; it cools to blue over ~this long. Raise to make flashes linger, lower for snappier blinks. |
| `--overlay`          | off     | Writes `<out>_overlay.mp4`: ROI boundary, object marker, fish ring + line to it. With `--eod` the ring is a **thermal pulse indicator** — big hot-red on each discharge, cooling to small cold-blue when quiescent (see `--eod-decay`) — and the video carries the **EOD-pop audio** (same sound as step 2, ~0.1 ms aligned). At the ~16 Hz EOD rate a per-frame on/off would flicker too fast to read, hence the decay. |

---

`code/_diag_write.s2s` is a one-off diagnostic kept for reference — it's how we
determined that this Spike2 build needs `FileSaveAs(name$, -1)` (not `0`) and that
`FilePathSet` can't create folders on the share. Not needed for normal use.
