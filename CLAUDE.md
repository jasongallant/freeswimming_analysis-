# CLAUDE.md

Guidance for working in this repo. See `README.md` for the full user-facing docs.

## What this is

A three-stage pipeline for free-swimming mormyrid recordings:

1. **Extract** (`code/extract_eod_ttl.s2s`) — a Spike2 script that reads a `.smrx`
   recording and writes `ttl.txt` (camera-trigger times) and `eod.txt` (merged EOD
   discharge times from two perpendicular electrodes).
2. **Synchronize** (`code/make_synced_video.py`) — builds an MP4 with frames locked
   to TTL pulses and an audio pop per EOD.
3. **Track** (`code/track_fish.py`) — temporal-median background subtraction +
   scipy.ndimage blob centroid to find the fish per frame and write a CSV of its
   distance to a clicked central object. Pure numpy/scipy/PIL (no OpenCV). With
   `--eod` it also adds a per-frame `eod` 1/0 column and an optional QC overlay
   whose fish ring goes blue→red on discharge, carrying step 2's pop audio.

## Environment

- `extract_eod_ttl.s2s` runs **inside Spike2 on Windows** (Spike2's `.s2s` macro
  language) — it can't be run or tested from here. Edits are static-only; the user
  runs it and reports the Log output.
- `make_synced_video.py` runs **locally** with `python3` + `numpy` + `ffmpeg`/`ffprobe`
  (all confirmed present). `track_fish.py` adds `scipy` + `Pillow` (also present);
  **OpenCV and scikit-image are NOT installed** — keep tracking on numpy/scipy/PIL.
  **Singularity does not work on the local machine** (only on the HPCC) — keep this
  pipeline ffmpeg/numpy-based, not containerized.
- Data lives on a **network share** (`/Volumes/nsb/...`). Raw `.smrx` files, TIFF
  frames, and `output_data/` are all **gitignored** — the repo holds only code +
  docs. Don't commit data.

## Non-obvious facts (verified, not guesses)

- **TTL count > frame count, by design.** The DAQ fires surplus trigger pulses at
  the *start* while arming, before the first frame is saved (598 extra for
  `GNat_C1`, 2 for `GNat_T1_firstIntro`, sometimes with multi-second false-start
  gaps). The real acquisition is the **final _N_ pulses** (N = TIFF count), which
  are gap-free and 1:1 with frames. `make_synced_video.py` aligns the **last N
  pulses** and asserts the trailing block has no gap > 50 ms. Do **not** "fix" this
  to align from the front.
- **TIFFs have no usable timestamp metadata** — only standard image tags; mtime is
  1-second granularity and rewritten on copy. Sync must come from the TTL train.
- **Frame filenames have mixed 4-/5-digit padding** (`frame_0000` … `frame_21029`).
  Sort **numerically**, never lexically. Ignore `Thumbs.db`. Image-folder nesting
  varies per trial (`GNat_C1/GNat_C1/` nested vs `GNat_T1/` flat) — always pass the
  exact dir via `--images`.
- **`eod.txt` has a `#` header line** and is TAB-separated (`time amp source`);
  `ttl.txt` is one bare timestamp per line. Skip `#`/blank lines when parsing.
- Min inter-EOD interval is ~7 ms, so 2–8 ms audio pops don't meaningfully overlap.
- **`track_fish.py --eod` maps EODs onto frames** via `np.histogram(eod, bins=frame
  edges)` — `eod=1` if ≥1 discharge fell in a frame's `[t_i, t_{i+1})` interval
  (needs `--ttl`). The overlay reuses step 2's exact pop synth and muxes it; despite
  the overlay using a *constant* mean-fps (not per-frame TTL durations like step 2),
  pop alignment measured ~0.13 ms because the trailing TTL block is near-uniform.
- **Overlay pulse marker must decay, not toggle.** EOD ~16 Hz vs ~30 fps means
  ~every other frame fires, so a per-frame red/blue toggle flickers faster than the
  eye/video resolves — it reads as "both colors at once." Fix: each EOD sets ring
  `heat=1` (big hot-red), decaying `exp(-dt/--eod-decay)` toward small cold-blue, so
  each discharge is a readable flash and dense firing reads as sustained hot.
- **Tracking signal is strong despite overexposure.** Frames are 1280×1024 8-bit
  gray, mean ≈224/255. The fish reads as a **dark** blob, so `track_fish.py` detects
  on `bg − frame` (**darker-than-background only**) rather than `|frame − bg|` —
  this ignores bright glare/specular ripple, which is what the first version
  mistook for the fish. Blobs are then filtered by an area band + per-frame motion
  gate and scored by *darkness × √area*; this tracks the fish even when it hugs the
  wall (a coherent dark blob) and rejects the diffuse meniscus.
- **Pool ROI is auto-detected from the bright surround.** Outside the pool is
  saturated white (~255); the pool is mid-gray. So the pool = largest connected
  component of `bg < --white-thresh` (default 248), hole-filled (`detect_pool`).
  This traces the **oblong/faceted** real edge exactly — a fitted circle clips a
  wall-hugging fish or grabs out-of-pool junk — and the dark out-of-pool corners
  fall into separate, discarded components. Verified robust across thresholds
  240–250 on `GNat_C1`. The ROI is re-derived from the (deterministic, cached)
  background each run, then eroded by `--roi-margin × equiv-radius`; scale = pool's
  equal-area diameter vs `--pool-diameter-cm`. `--rim X1 Y1 …` overrides with a hand
  polygon if auto ever fails. **Object ≠ pool center:** the distance-reference
  object is a separate single click (or `--object X Y`); it need not be central.
  Old calibs without `pool_method`/`rim` are rejected — delete and re-run.
- **A stationary fish is invisible to background subtraction** — it merges into the
  median and yields no diff. Those frames are flagged `detected=0` and the **last
  position is carried forward** (distance is unchanged anyway); after
  `--reacquire-after` misses the tracker re-locks anywhere. A high carried-forward
  count is not a bug; teleport spikes in `dist_cm` *are* (→ raise `--dark-thresh`,
  tighten the area band, or lower `--max-jump`).
- **Decode dominates, not compute.** TIFFs are LZW-compressed; decode is ~20 ms/frame
  and the real bottleneck. So decoding is threaded (PIL releases the GIL → ~8×) and
  detection runs downscaled (`--downscale`, default 3). Full ~21k-frame run ≈ 2–3
  min. Use `--start/--stop/--stride` for seconds-fast threshold tuning on a slice.

## Iterating on the video

Full encode of ~21k frames takes minutes; audio is cheap. When changing **only the
pop sound** (the `POP_*` constants at the top of `make_synced_video.py`), use
`--audio-only EXISTING_MP4` to stream-copy the existing video and just re-render
audio (seconds). Don't re-encode the whole video to change a sound.

## Verifying sync

`make_synced_video.py` prints frame count, dropped leading pulses, `t0`, and EOD
count — sanity-check those. For end-to-end audio alignment, decode the MP4 audio
(`ffmpeg -i out.mp4 -ac 1 -ar 48000 -f f32le -`) and compare detected pop onsets to
`eod_time - t0`; expect sub-millisecond error. `ffprobe` should show `avg_frame_rate`
≈ 29.999 (not 25 — that nominal value can appear as `r_frame_rate` but the real rate
comes from the per-frame concat durations).
