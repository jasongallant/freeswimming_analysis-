#!/usr/bin/env python3
"""
Track a single free-swimming mormyrid and measure its distance to a central
stationary object, frame by frame -- no deep learning.

The overhead IR video is badly overexposed and the water surface ripples, but the
fish is reliably the *darkest coherent moving blob* in the pool. We subtract a
temporal-median background, keep only pixels DARKER than that background (the fish;
this ignores bright glare/specular ripple), restrict to the pool ROI eroded inward
so the bright rim/meniscus ring is excluded, and take the blob that best combines
darkness, plausible size, and proximity to where the fish just was.

The pool ROI is found automatically: outside the pool is the saturated-white
surround, so the pool is the largest connected component of "darker than
--white-thresh", hole-filled. This traces the real (oblong/faceted) edge with no
clicking. Only the distance-reference object is clicked once (or --object X Y).

Performance: frames are LZW-compressed TIFFs whose decode (~20 ms each) dominates,
so decoding is threaded (PIL releases the GIL); detection runs on a downscaled copy
(--downscale, default 3) which is ~9x less compute and actually raises the fish's
signal-to-ripple ratio. A full ~21k-frame trial runs in a couple of minutes.

The one hard case -- a fish parked motionless (often against the wall) -- merges
into the median background and produces no diff signal. Those frames are flagged
detected=0 and the last position is carried forward (distance is unchanged anyway);
after --reacquire-after misses the tracker is allowed to re-lock anywhere.

Usage:
  track_fish.py --images DIR --out FILE.csv [--ttl ttl.txt]
                [--pool-diameter-cm 122] [--overlay]
  # fast tuning on a subset (reuses cached background + calibration):
  track_fish.py ... --start 10700 --stop 11300 --overlay
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# ---- detection parameters (all at the DOWNSCALED working resolution) ----
DOWNSCALE = 3              # process at 1/DOWNSCALE resolution (speed + SNR)
DARK_THRESH = 12.0         # (bg - frame) gray-level threshold; fish is darker
GAUSS_SIGMA = 1.0          # smoothing (downscaled px) to suppress ripple speckle
MIN_AREA = 8               # min fish blob area (downscaled px)
MAX_AREA = 400             # max fish blob area (downscaled px); rejects big diffuse blobs
ROI_MARGIN = 0.03          # shrink pool by this fraction of its radius (drop rim/meniscus)
WHITE_THRESH = 248.0       # bg pixels >= this are the bright surround; pool is darker
MAX_JUMP = 40              # max plausible per-frame move (downscaled px)
REACQUIRE_AFTER = 30       # consecutive misses after which the tracker may re-lock anywhere
BG_SAMPLES = 80            # frames sampled (evenly) to build the median background
DECODE_THREADS = 8         # parallel TIFF decoders
GAP_THRESH_S = 0.050       # >50 ms TTL interval => gap (matches make_synced_video)

# ---- EOD "pop" audio for the overlay (matches make_synced_video.py) ----
SR = 48000                 # audio sample rate (Hz)
POP_FREQ = 800.0           # pop fundamental (Hz)
POP_TAU = 0.0015           # exponential decay time constant (s)
POP_LEN_MS = 8.0           # rendered pop length (ms)
POP_ATTACK_MS = 0.3        # linear attack ramp (ms)
POP_AMP = 0.7              # peak amplitude (0..1)

FRAME_RE = re.compile(r"(\d+)")


# --- frame / TTL I/O (shared conventions with make_synced_video.py) ---
def frame_index(path):
    """Integer in 'frame_0123.tiff' -> 123 (handles mixed 4/5-digit padding)."""
    m = FRAME_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else -1


def discover_frames(images_dir):
    files = [
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith((".tiff", ".tif")) and f.startswith("frame_")
    ]
    if not files:
        sys.exit(f"ERROR: no frame_*.tiff found in {images_dir}")
    files.sort(key=frame_index)
    return files


def load_ttl(path):
    """ttl.txt: one timestamp (seconds) per line."""
    return np.loadtxt(path, dtype=np.float64)


def align_frame_times(ttl_path, n_frames):
    """Map frames to the *last N* TTL pulses (warm-up pulses fire first; see
    make_synced_video.py). Returns the per-frame time array, or aborts if the
    trailing block has a gap > 50 ms."""
    ttl = load_ttl(ttl_path)
    if ttl.ndim != 1:
        ttl = ttl.ravel()
    if len(ttl) < n_frames:
        sys.exit(f"ERROR: fewer TTL pulses ({len(ttl)}) than frames ({n_frames})")
    frame_times = ttl[-n_frames:]
    max_gap = float(np.diff(frame_times).max())
    print(f"TTL pulses total:      {len(ttl)} "
          f"(dropped {len(ttl) - n_frames} warm-up)")
    print(f"Trailing-block max gap:{max_gap * 1000:.3f} ms")
    if max_gap > GAP_THRESH_S:
        sys.exit(
            f"ERROR: trailing TTL block has a {max_gap*1000:.1f} ms gap "
            f"(> {GAP_THRESH_S*1000:.0f} ms). The 'last N pulses == frames' "
            f"assumption is unsafe for this trial; alignment aborted."
        )
    return frame_times


def load_eod(path):
    """eod.txt: '#'-header then 'time amp source' rows. Return the times (s)."""
    times = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            times.append(float(line.split()[0]))
    return np.asarray(times, dtype=np.float64)


def eod_per_frame(eod_times, frame_times):
    """Boolean array: True for each frame whose [t_i, t_{i+1}) interval contains at
    least one EOD. The last frame uses a trailing interval of one mean frame time."""
    mean_dt = float(np.diff(frame_times).mean())
    edges = np.append(frame_times, frame_times[-1] + mean_dt)
    counts, _ = np.histogram(eod_times, bins=edges)
    return counts > 0


def make_pop():
    """A deep percussive pop: decaying low-freq sine with a soft attack."""
    n = int(round(POP_LEN_MS / 1000.0 * SR))
    t = np.arange(n) / SR
    pop = np.sin(2 * np.pi * POP_FREQ * t) * np.exp(-t / POP_TAU)
    atk = max(1, int(round(POP_ATTACK_MS / 1000.0 * SR)))
    pop[:atk] *= np.linspace(0.0, 1.0, atk)
    return (POP_AMP * pop).astype(np.float32)


def synth_audio(eod_times, t0, t_end, out_path):
    """Render mono 16-bit PCM WAV with a pop at each EOD in [t0, t_end]."""
    duration = (t_end - t0) + (POP_LEN_MS / 1000.0) + 0.050
    n_samples = int(round(duration * SR))
    buf = np.zeros(n_samples, dtype=np.float32)
    click = make_pop()
    cl = len(click)
    for et in eod_times[(eod_times >= t0) & (eod_times <= t_end)]:
        i = int(round((et - t0) * SR))
        e = min(i + cl, n_samples)
        buf[i:e] += click[: e - i]
    np.clip(buf, -1.0, 1.0, out=buf)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((buf * 32767.0).astype(np.int16).tobytes())


def load_gray_ds(path, ds):
    """Load a frame as float32 grayscale, downscaled by integer factor ds."""
    im = Image.open(path).convert("L")
    if ds > 1:
        im = im.resize((im.width // ds, im.height // ds), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def decoded_stream(frame_files, ds, threads):
    """Yield downscaled frames in order, decoding ahead on a thread pool.
    PIL releases the GIL during decode, so this overlaps I/O across cores while
    the (sequential) detector consumes frames in order."""
    with ThreadPoolExecutor(threads) as ex:
        yield from ex.map(lambda p: load_gray_ds(p, ds), frame_files, chunksize=8)


# --- background ---
def build_background(frame_files, n_samples, ds, threads):
    """Temporal median over n_samples frames spread evenly across the recording."""
    idx = np.unique(np.linspace(0, len(frame_files) - 1, n_samples).astype(int))
    sample = [frame_files[i] for i in idx]
    with ThreadPoolExecutor(threads) as ex:
        stack = np.stack(list(ex.map(lambda p: load_gray_ds(p, ds), sample)), axis=0)
    return np.median(stack, axis=0).astype(np.float32)


# --- pool detection & ROI -------------------------------------------------------
# The pool is the large mid-gray region; everything outside is the saturated-white
# surround (and a few dark out-of-pool corners that form their own components). So
# the pool is the LARGEST connected component of "not bright white", hole-filled.
def detect_pool(bg, white_thresh):
    """Auto-detect the pool from a background image. Returns (mask, centroid,
    area_px, equiv_radius) at bg's resolution, or None if nothing is found."""
    mask = ndimage.binary_fill_holes(bg < white_thresh)
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(labels), labels, index=range(1, n + 1))
    pool = ndimage.binary_fill_holes(labels == (int(np.argmax(sizes)) + 1))
    ys, xs = np.where(pool)
    area = int(pool.sum())
    return (pool, (float(xs.mean()), float(ys.mean())), area,
            float(np.sqrt(area / np.pi)))


def polygon_geometry(rim_pts):
    """Order rim points into a simple polygon by angle about their centroid; return
    (verts, centroid, area_px, equiv_radius)."""
    pts = np.asarray(rim_pts, dtype=np.float64)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    verts = pts[np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))]
    x, y = verts[:, 0], verts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return verts, (float(cx), float(cy)), float(area), float(np.sqrt(area / np.pi))


def polygon_mask(shape, verts):
    """Boolean mask of pixels inside polygon `verts` (in this resolution's coords)."""
    from matplotlib.path import Path
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return Path(verts).contains_points(
        np.column_stack([xx.ravel(), yy.ravel()])).reshape(h, w)


def build_roi(bg, ds, calib, roi_margin, full_shape=None):
    """Return (roi_ds, roi_full) boolean masks. Auto mode re-derives the pool from
    the (deterministic) background; manual mode rasterizes the saved rim polygon.
    A positive roi_margin shrinks the ROI inward by roi_margin * equiv-radius (drops
    the rim/meniscus); a NEGATIVE roi_margin grows it outward (a cushion just past
    the gray edge). roi_full is sized to full_shape (H, W) -- the *true* frame size,
    since ds // can lose a pixel -- defaulting to bg.shape * ds."""
    if calib.get("pool_method", "auto") == "manual":
        verts = np.asarray(calib["rim"], dtype=np.float64)
        cx, cy = calib["pool_x"], calib["pool_y"]
        verts = np.column_stack([cx + (verts[:, 0] - cx) * (1 - roi_margin),
                                 cy + (verts[:, 1] - cy) * (1 - roi_margin)])
        roi_ds = polygon_mask(bg.shape, verts / ds)
    else:
        res = detect_pool(bg, calib.get("white_thresh", WHITE_THRESH))
        if res is None:
            sys.exit("ERROR: pool auto-detection found no dark region.")
        pool_ds, _, _, eqr_ds = res
        it = int(round(roi_margin * eqr_ds))
        if it > 0:
            roi_ds = ndimage.binary_erosion(pool_ds, iterations=it)
        elif it < 0:
            roi_ds = ndimage.binary_dilation(pool_ds, iterations=-it)
        else:
            roi_ds = pool_ds
    H, W = full_shape if full_shape else (bg.shape[0] * ds, bg.shape[1] * ds)
    roi_full = np.asarray(
        Image.fromarray(roi_ds.astype(np.uint8) * 255).resize((W, H),
                                                              Image.NEAREST)) > 127
    return roi_ds, roi_full


def click_object(bg_full, pool_full):
    """Show the background (with the auto-detected pool outlined, if given) and
    collect one click on the central object. Returns (x, y) or None if no
    interactive backend is available."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    try:
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.imshow(bg_full, cmap="gray")
        if pool_full is not None:
            ax.contour(pool_full.astype(float), levels=[0.5],
                       colors="cyan", linewidths=1.5)
            ax.set_title("Pool auto-detected (cyan outline). "
                         "Click the CENTRAL OBJECT (distance reference).")
        else:
            ax.set_title("Click the CENTRAL OBJECT (distance reference)")
        fig.canvas.draw()
        obj = plt.ginput(1, timeout=0)
        plt.close(fig)
    except Exception as e:
        print(f"(interactive click failed: {e})")
        return None
    return (float(obj[0][0]), float(obj[0][1])) if obj else None


def get_calibration(bg, bg_full, ds, args, calib_path):
    """Load cached calibration, else acquire it and save. The pool ROI is
    auto-detected from the bright-white surround by default (`--rim` overrides with
    a manually traced polygon); the distance-reference OBJECT is a single click
    (or `--object`). All stored coordinates are full-resolution pixels."""
    if os.path.exists(calib_path):
        with open(calib_path) as fh:
            calib = json.load(fh)
        if "obj_x" not in calib or ("pool_method" not in calib and "rim" not in calib):
            sys.exit(f"ERROR: {calib_path} is an outdated calibration. Delete it "
                     f"and re-run to recalibrate.")
        print(f"Calibration:           reused {calib_path}")
        return calib

    manual = bool(args.rim)
    if manual:
        verts, centroid, _, equiv_r = polygon_geometry(
            [[args.rim[i], args.rim[i + 1]] for i in range(0, len(args.rim), 2)])
        pool_x, pool_y, pool_r = centroid[0], centroid[1], equiv_r
        pool_full = None
        extra = {"pool_method": "manual", "rim": [list(map(float, v)) for v in verts]}
        print("Calibration:           manual rim polygon")
    else:
        res = detect_pool(bg, args.white_thresh)
        if res is None:
            sys.exit("ERROR: pool auto-detection found no dark region. Tune "
                     "--white-thresh, or trace it manually with --rim.")
        _, cen_ds, _, eqr_ds = res
        pool_x, pool_y, pool_r = cen_ds[0] * ds, cen_ds[1] * ds, eqr_ds * ds
        _, pool_full = build_roi(bg, ds, {"pool_method": "auto",
                                          "white_thresh": args.white_thresh}, 0.0)
        extra = {"pool_method": "auto", "white_thresh": args.white_thresh}
        print(f"Calibration:           pool auto-detected (centroid "
              f"({pool_x:.0f}, {pool_y:.0f}), equiv radius {pool_r:.0f} px)")

    if args.object:
        obj = (float(args.object[0]), float(args.object[1]))
    else:
        obj = click_object(bg_full, pool_full)
        if obj is None:
            png = os.path.splitext(calib_path)[0] + "_bg.png"
            Image.fromarray(bg_full.astype(np.uint8)).save(png)
            sys.exit(
                f"ERROR: no interactive backend for the object click. Wrote {png}.\n"
                f"Read the central-object pixel and re-run with --object X Y."
            )

    px_per_cm = None
    if args.pool_diameter_cm:
        px_per_cm = (2.0 * pool_r) / args.pool_diameter_cm
    else:
        print("WARNING: no --pool-diameter-cm; dist_cm will be blank.")

    calib = {"obj_x": obj[0], "obj_y": obj[1],
             "pool_x": pool_x, "pool_y": pool_y, "pool_r": pool_r,
             "px_per_cm": px_per_cm, "pool_diameter_cm": args.pool_diameter_cm,
             **extra}
    with open(calib_path, "w") as fh:
        json.dump(calib, fh, indent=2)
    print(f"Calibration:           saved {calib_path}")
    return calib


# --- detection (all coordinates here are DOWNSCALED px) ---
def detect_fish(gray, bg, roi, args, prev):
    """Return (x, y, area) of the fish blob, or None. Keeps only pixels darker
    than the background, inside the eroded ROI; among blobs in the area band (and,
    if we have a recent position, within --max-jump of it) picks the one scoring
    highest on darkness*sqrt(area) with a small proximity bonus."""
    dark = bg - gray                                   # >0 where frame is darker
    dark = ndimage.gaussian_filter(dark, args.gauss_sigma)
    mask = (dark > args.dark_thresh) & roi
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    idx = range(1, n + 1)
    areas = ndimage.sum(np.ones_like(labels), labels, index=idx)
    darkness = ndimage.mean(dark, labels, index=idx)
    cents = ndimage.center_of_mass(dark, labels, index=idx)  # (y, x)

    best, best_score = None, -1e18
    for i in range(n):
        a = areas[i]
        if not (args.min_area <= a <= args.max_area):
            continue
        y, x = cents[i]
        jump = np.hypot(x - prev[0], y - prev[1]) if prev else 0.0
        if prev and jump > args.max_jump:
            continue
        score = darkness[i] * np.sqrt(a) - (0.5 * jump if prev else 0.0)
        if score > best_score:
            best, best_score = (float(x), float(y), float(a)), score
    return best


# --- overlay QC video ---
# The fish ring is a thermal pulse indicator driven by `heat` in [0,1]: each EOD
# sets heat=1 (big HOT-red ring), which then cools toward COLD-blue over a few
# frames. Per-frame on/off would flicker faster than the eye/video can resolve at
# the ~16 Hz EOD rate; the decay turns each discharge into a readable red flash.
COLD = (40, 90, 255)       # heat 0 (quiescent)
HOT = (255, 30, 0)         # heat 1 (just fired)
COLD_R, COLD_W = 10, 3
HOT_R, HOT_W = 28, 7


def eod_heat(eod_flag, fps, decay_s):
    """Per-frame heat in [0,1]: 1.0 on an EOD frame, decaying exp(-dt/decay_s)
    each subsequent frame. Returns None if eod_flag is None."""
    if eod_flag is None:
        return None
    factor = float(np.exp(-(1.0 / fps) / decay_s)) if decay_s > 0 else 0.0
    heat = np.empty(len(eod_flag), dtype=np.float64)
    h = 0.0
    for i, fired in enumerate(eod_flag):
        h = 1.0 if fired else h * factor
        heat[i] = h
    return heat


def write_overlay(frame_files, rows, calib, roi_edge, heat, audio_path,
                  out_csv, fps, crf, threads):
    """Annotate each frame (ROI boundary, object marker, fish marker, distance line)
    and encode an mp4, optionally muxing the EOD-pop audio track. The fish ring's
    color/size interpolate cold-blue -> hot-red by `heat` (EOD persistence). Frames
    are piped to ffmpeg as rawvideo -- no temp files (also dodges the share's
    .smbdelete cleanup error)."""
    ox, oy = calib["obj_x"], calib["obj_y"]
    w, h = Image.open(frame_files[0]).size

    def lerp(t):
        c = tuple(int(round(COLD[k] + (HOT[k] - COLD[k]) * t)) for k in range(3))
        return c, int(round(COLD_R + (HOT_R - COLD_R) * t)), \
            int(round(COLD_W + (HOT_W - COLD_W) * t))

    def render(item):
        i, (f, row) = item
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        d.ellipse([ox - 6, oy - 6, ox + 6, oy + 6], outline=(0, 200, 255), width=3)
        x, y = row["x"], row["y"]
        if not np.isnan(x):
            color, r, lw = lerp(heat[i] if heat is not None else 0.0)
            d.line([x, y, ox, oy], fill=(210, 210, 210), width=2)
            d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=lw)
            if not row["detected"]:                        # carried-forward: dim dot
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(150, 150, 150))
        a = np.asarray(im).copy()
        a[roi_edge] = (80, 80, 255)                        # ROI outline (any shape)
        return a.tobytes()                                 # raw rgb24

    overlay_mp4 = os.path.splitext(out_csv)[0] + "_overlay.mp4"
    cmd = ["ffmpeg", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-framerate", f"{fps:.6f}", "-i", "pipe:0"]
    if audio_path:
        cmd += ["-i", audio_path]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf)]
    if audio_path:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-map", "0:v", "-map", "1:a",
                "-shortest"]
    cmd += ["-movflags", "+faststart", overlay_mp4]
    print("\nRunning:", " ".join(cmd), "\n")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    # Decode+annotate in parallel (GIL released during decode), feed ffmpeg in
    # order. Chunk so at most ~4*threads raw frames (each w*h*3 bytes) buffer.
    items = list(enumerate(zip(frame_files, rows)))
    chunk = max(1, threads * 4)
    with ThreadPoolExecutor(threads) as ex:
        for start in range(0, len(items), chunk):
            for buf in ex.map(render, items[start:start + chunk]):
                proc.stdin.write(buf)
    proc.stdin.close()
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    print(f"Overlay -> {overlay_mp4}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="dir with frame_*.tiff")
    ap.add_argument("--out", required=True, help="output .csv")
    ap.add_argument("--ttl", help="TTL timestamps file (adds per-frame time)")
    ap.add_argument("--eod", help="EOD times file (adds the eod 1/0 column; with "
                                  "--overlay adds pop audio + pulse marker; needs --ttl)")
    ap.add_argument("--eod-decay", type=float, default=0.12,
                    help="overlay pulse-marker cool-down time constant in seconds "
                         "(default 0.12); larger = each EOD flash lingers longer")
    ap.add_argument("--calib", help="calibration JSON (default: <out>_calib.json)")
    ap.add_argument("--pool-diameter-cm", type=float,
                    help="pool diameter in cm (enables dist_cm)")
    ap.add_argument("--object", type=float, nargs=2, metavar=("X", "Y"),
                    help="central object pixel (skips the object click)")
    ap.add_argument("--rim", type=float, nargs="+", metavar="X Y",
                    help="manually trace the pool: rim pixels X1 Y1 X2 Y2 ... "
                         "(>=3 pts) overrides auto-detection")
    ap.add_argument("--white-thresh", type=float, default=WHITE_THRESH,
                    help=f"bg >= this is the bright surround; pool auto-detect "
                         f"threshold (default {WHITE_THRESH:g})")
    # detection knobs (working/downscaled resolution)
    ap.add_argument("--downscale", type=int, default=DOWNSCALE,
                    help=f"process at 1/N resolution (default {DOWNSCALE})")
    ap.add_argument("--dark-thresh", type=float, default=DARK_THRESH,
                    help=f"(bg-frame) threshold (default {DARK_THRESH:g})")
    ap.add_argument("--gauss-sigma", type=float, default=GAUSS_SIGMA)
    ap.add_argument("--min-area", type=int, default=MIN_AREA,
                    help=f"min blob area, downscaled px (default {MIN_AREA})")
    ap.add_argument("--max-area", type=int, default=MAX_AREA,
                    help=f"max blob area, downscaled px (default {MAX_AREA})")
    ap.add_argument("--roi-margin", type=float, default=ROI_MARGIN,
                    help=f"shrink pool inward by this fraction of its radius "
                         f"(default {ROI_MARGIN}); 0 = at the gray edge, negative "
                         f"grows outward")
    ap.add_argument("--max-jump", type=float, default=MAX_JUMP,
                    help=f"max per-frame move, downscaled px (default {MAX_JUMP})")
    ap.add_argument("--reacquire-after", type=int, default=REACQUIRE_AFTER,
                    help=f"misses before re-lock anywhere (default {REACQUIRE_AFTER})")
    ap.add_argument("--bg-samples", type=int, default=BG_SAMPLES)
    ap.add_argument("--threads", type=int, default=DECODE_THREADS,
                    help=f"parallel TIFF decoders (default {DECODE_THREADS})")
    # subset (fast tuning) -- frame indices into the sorted list
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, help="exclusive; default = all frames")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--overlay", action="store_true", help="also write QC mp4")
    ap.add_argument("--crf", default="18", help="x264 CRF for overlay (default 18)")
    args = ap.parse_args()
    ds = args.downscale

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(args.out)[0]
    calib_path = args.calib or (base + "_calib.json")
    bg_path = f"{base}_bg_ds{ds}.npy"

    # --- frames + timing ---
    all_frames = discover_frames(args.images)
    N_all = len(all_frames)
    print(f"Frames (TIFFs):        {N_all}")

    frame_times_all = None
    fps = 30.0
    if args.ttl:
        frame_times_all = align_frame_times(args.ttl, N_all)
        fps = (N_all - 1) / (frame_times_all[-1] - frame_times_all[0])
        print(f"Mean fps:              {fps:.4f}")

    # --- EOD -> per-frame flag (needs frame times) ---
    eod_flag_all = None
    if args.eod:
        if frame_times_all is None:
            sys.exit("ERROR: --eod requires --ttl (to map EODs onto frame times).")
        eod_times = load_eod(args.eod)
        eod_flag_all = eod_per_frame(eod_times, frame_times_all)
        print(f"EODs:                  {len(eod_times)} total, "
              f"{int(eod_flag_all.sum())} frames with >=1 EOD")

    # --- background at working resolution (cached per downscale) ---
    if os.path.exists(bg_path):
        bg = np.load(bg_path)
        print(f"Background:            reused {bg_path}")
    else:
        print(f"Background:            median of {args.bg_samples} frames (ds={ds})...")
        bg = build_background(all_frames, args.bg_samples, ds, args.threads)
        np.save(bg_path, bg)

    # --- calibration (full-res) + ROI ---
    bg_full = np.asarray(Image.fromarray(bg.astype(np.uint8))
                         .resize((bg.shape[1] * ds, bg.shape[0] * ds), Image.NEAREST),
                         dtype=np.float32)
    calib = get_calibration(bg, bg_full, ds, args, calib_path)
    ox, oy = calib["obj_x"], calib["obj_y"]            # distance origin, full-res
    px, py, pr = calib["pool_x"], calib["pool_y"], calib["pool_r"]
    px_per_cm = calib.get("px_per_cm")
    fw, fh = Image.open(all_frames[0]).size               # true full-res frame size
    roi, roi_full = build_roi(bg, ds, calib, args.roi_margin, full_shape=(fh, fw))
    # full-res ROI boundary, for the overlay
    roi_edge_full = roi_full ^ ndimage.binary_erosion(roi_full, iterations=2)
    method = calib.get("pool_method", "auto")
    print(f"Object (origin):       ({ox:.1f}, {oy:.1f})")
    grow = "erosion" if args.roi_margin >= 0 else "dilation"
    print(f"Pool ({method}):{'':9}centroid ({px:.1f}, {py:.1f}), equiv radius "
          f"{pr:.1f} px ({abs(args.roi_margin):.0%} {grow})"
          + (f"  scale {px_per_cm:.3f} px/cm" if px_per_cm else ""))

    # --- subset selection ---
    stop = args.stop if args.stop is not None else N_all
    sel = list(range(args.start, min(stop, N_all), args.stride))
    frame_files = [all_frames[i] for i in sel]
    frame_times = frame_times_all[sel] if frame_times_all is not None else None
    eod_flag = eod_flag_all[sel] if eod_flag_all is not None else None
    N = len(frame_files)
    if N != N_all:
        print(f"Subset:                frames {args.start}..{stop} stride "
              f"{args.stride} -> {N} frames")

    # --- detection loop (threaded decode, sequential detect) ---
    print("Tracking...")
    rows = []
    prev = None
    n_carried = 0
    misses = 0
    for i, gray in enumerate(decoded_stream(frame_files, ds, args.threads)):
        det = detect_fish(gray, bg, roi, args, prev)
        if det is None:
            x = prev[0] * ds if prev else np.nan       # carry last position forward
            y = prev[1] * ds if prev else np.nan
            area, detected = np.nan, 0
            n_carried += 1
            misses += 1
            if misses >= args.reacquire_after:
                prev = None                            # allow global re-lock
        else:
            x, y, area = det[0] * ds, det[1] * ds, det[2]
            detected = 1
            prev = (det[0], det[1])
            misses = 0
        rows.append({"x": x, "y": y, "area": area, "detected": detected})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{N} frames")

    # --- distances + CSV ---
    has_t = frame_times is not None
    has_eod = eod_flag is not None
    header = (["frame", "t"] if has_t else ["frame"]) + \
             ["x", "y", "dist_px", "dist_cm", "detected", "area"] + \
             (["eod"] if has_eod else [])
    dists_cm = []
    with open(args.out, "w") as fh:
        fh.write(",".join(header) + "\n")
        for k, r in enumerate(rows):
            x, y = r["x"], r["y"]
            dist_px = np.hypot(x - ox, y - oy) if not np.isnan(x) else np.nan
            dist_cm = (dist_px / px_per_cm) if (px_per_cm and not np.isnan(dist_px)) \
                else np.nan
            if not np.isnan(dist_cm):
                dists_cm.append(dist_cm)
            fields = [str(sel[k])]
            if has_t:
                fields.append(f"{frame_times[k]:.6f}")
            fields += [
                "" if np.isnan(x) else f"{x:.2f}",
                "" if np.isnan(y) else f"{y:.2f}",
                "" if np.isnan(dist_px) else f"{dist_px:.2f}",
                "" if np.isnan(dist_cm) else f"{dist_cm:.3f}",
                str(r["detected"]),
                "" if np.isnan(r["area"]) else f"{r['area']:.0f}",
            ]
            if has_eod:
                fields.append("1" if eod_flag[k] else "0")
            fh.write(",".join(fields) + "\n")

    det_rate = 100.0 * (N - n_carried) / N if N else 0.0
    print(f"\nDetection rate:        {det_rate:.1f}%  ({n_carried} carried-forward)")
    if dists_cm:
        d = np.asarray(dists_cm)
        print(f"Distance (cm):         min {d.min():.2f} / median "
              f"{np.median(d):.2f} / max {d.max():.2f}")
    print(f"CSV -> {args.out}")

    if args.overlay:
        audio_path = None
        if has_eod and has_t:
            # render EOD pops aligned to the first selected frame; local temp WAV
            # (not on the share) so there is nothing to clean up there.
            mean_dt = float(np.diff(frame_times).mean())
            t0, t_end = float(frame_times[0]), float(frame_times[-1]) + mean_dt
            fd, audio_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            synth_audio(eod_times, t0, t_end, audio_path)
        heat = eod_heat(eod_flag, fps, args.eod_decay)
        try:
            write_overlay(frame_files, rows, calib, roi_edge_full, heat,
                          audio_path, args.out, fps, args.crf, args.threads)
        finally:
            if audio_path:
                os.remove(audio_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
