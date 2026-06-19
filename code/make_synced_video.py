#!/usr/bin/env python3
"""
Build a TTL-synchronized video with an EOD click audio track.

Each camera frame (one TIFF per TTL pulse) is locked to its TTL pulse time, and a
mono audio track emits a short "pop" (a decaying 800 Hz sine, ~8 ms) at every EOD
time. Tune the pop with the POP_* constants below.

Alignment rule (see plan): the camera/DAQ fires a few surplus TTL pulses at the
START while arming (598 for GNat_C1, 2 for GNat_T1_firstIntro). Once continuous
acquisition begins it is exactly one frame per pulse with no drops. So we align
the *last N* TTL pulses (N = number of TIFFs) to frames 0..N-1, and assert that
trailing block is gap-free. The script fails loudly if that assumption breaks.

Usage:
  make_synced_video.py --images DIR --ttl FILE --eod FILE --out FILE.mp4
"""
import argparse
import os
import re
import subprocess
import sys
import wave

import numpy as np

# ---- audio / click parameters ----
# Each EOD makes a "pop": a low-frequency sine with a fast exponential decay
# (percussive, deep) rather than a buzzy square wave. A short attack ramp avoids
# a harsh onset transient. Tau-based decay keeps it quiet by the next EOD (min
# EOD interval is 7 ms) so overlapping pops don't pile up.
SR = 48000                 # audio sample rate (Hz)
POP_FREQ = 800.0           # pop fundamental frequency (Hz) -- lower=deeper, higher=tinnier
POP_TAU = 0.0015           # exponential decay time constant (s); short = single
                           # biphasic deflection rather than a ringing tone
POP_LEN_MS = 8.0           # rendered pop length (ms); mostly decayed well before end
POP_ATTACK_MS = 0.3        # linear attack ramp (ms) to soften the onset
POP_AMP = 0.7              # constant peak amplitude (0..1)
GAP_THRESH_S = 0.050       # >50 ms interval => a gap (dropped frame / false start)

FRAME_RE = re.compile(r"(\d+)")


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


def load_eod(path):
    """eod.txt: header line (#...), then 'time amp source' rows. Return times."""
    times = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            times.append(float(line.split()[0]))
    return np.asarray(times, dtype=np.float64)


def build_concat(frame_files, frame_times, out_path):
    """Write an ffconcat v1 list with per-frame durations = true TTL deltas.
    Frame paths are made absolute: the concat demuxer resolves relative `file`
    entries against the LIST's directory, not the cwd, so a relative --images would
    otherwise break encoding."""
    deltas = np.diff(frame_times)
    mean_dt = float(deltas.mean())
    abspaths = [os.path.abspath(f) for f in frame_files]
    lines = ["ffconcat version 1.0\n"]
    for i, f in enumerate(abspaths):
        dt = float(deltas[i]) if i < len(deltas) else mean_dt
        lines.append(f"file '{f}'\n")
        lines.append(f"duration {dt:.9f}\n")
    # concat demuxer needs the final file repeated so its duration is honored
    lines.append(f"file '{abspaths[-1]}'\n")
    with open(out_path, "w") as fh:
        fh.writelines(lines)
    return mean_dt


def make_pop():
    """A deep percussive pop: decaying low-freq sine with a soft attack."""
    n = int(round(POP_LEN_MS / 1000.0 * SR))
    t = np.arange(n) / SR
    pop = np.sin(2 * np.pi * POP_FREQ * t) * np.exp(-t / POP_TAU)
    atk = max(1, int(round(POP_ATTACK_MS / 1000.0 * SR)))
    pop[:atk] *= np.linspace(0.0, 1.0, atk)
    return (POP_AMP * pop).astype(np.float32)


def synth_audio(eod_times, t0, t_end, out_path):
    """Render mono 16-bit PCM WAV: a deep pop at each EOD in window."""
    duration = (t_end - t0) + (POP_LEN_MS / 1000.0) + 0.050  # small tail
    n_samples = int(round(duration * SR))
    buf = np.zeros(n_samples, dtype=np.float32)

    click = make_pop()
    click_len = len(click)

    in_window = eod_times[(eod_times >= t0) & (eod_times <= t_end)]
    for et in in_window:
        idx = int(round((et - t0) * SR))
        end = min(idx + click_len, n_samples)
        buf[idx:end] += click[: end - idx]

    np.clip(buf, -1.0, 1.0, out=buf)
    pcm = (buf * 32767.0).astype(np.int16)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return len(in_window), duration


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="dir with frame_*.tiff")
    ap.add_argument("--ttl", required=True, help="TTL timestamps file")
    ap.add_argument("--eod", required=True, help="EOD times file")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--crf", default="18", help="x264 CRF (default 18)")
    ap.add_argument("--keep-intermediates", action="store_true")
    ap.add_argument("--audio-only", metavar="EXISTING_MP4",
                    help="reuse the video from EXISTING_MP4 (stream-copy, no "
                         "re-encode) and only regenerate/remux the audio track")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    # --- Step 1: frames + TTL alignment (last N pulses) ---
    frame_files = discover_frames(args.images)
    N = len(frame_files)
    ttl = load_ttl(args.ttl)
    if ttl.ndim != 1:
        ttl = ttl.ravel()
    if len(ttl) < N:
        sys.exit(f"ERROR: fewer TTL pulses ({len(ttl)}) than frames ({N})")

    dropped = len(ttl) - N
    frame_times = ttl[-N:]
    deltas = np.diff(frame_times)
    max_gap = float(deltas.max())
    mean_dt = float(deltas.mean())
    t0 = float(frame_times[0])
    t_end = float(frame_times[-1])
    fps = (N - 1) / (t_end - t0)

    print(f"Frames (TIFFs):        {N}")
    print(f"TTL pulses total:      {len(ttl)}")
    print(f"Dropped leading pulses:{dropped:>6}  (warm-up/arming artifacts)")
    print(f"t0 (first frame):      {t0:.6f} s")
    print(f"t_end (last frame):    {t_end:.6f} s")
    print(f"Span / mean fps:       {t_end - t0:.3f} s / {fps:.4f} fps")
    print(f"Trailing-block max gap:{max_gap * 1000:.3f} ms")

    if max_gap > GAP_THRESH_S:
        sys.exit(
            f"ERROR: trailing TTL block has a {max_gap*1000:.1f} ms gap "
            f"(> {GAP_THRESH_S*1000:.0f} ms). The 'last N pulses == frames' "
            f"assumption is unsafe for this trial; alignment aborted."
        )

    # --- Step 2 (full mode only): concat list with exact per-frame durations ---
    concat_path = os.path.join(out_dir, "frames.ffconcat")
    if not args.audio_only:
        build_concat(frame_files, frame_times, concat_path)

    # --- Step 3: audio (pops at true EOD times relative to t0) ---
    eod = load_eod(args.eod)
    audio_path = os.path.join(out_dir, "audio.wav")
    # extend audio window by one mean frame interval so it covers the last frame
    n_clicks, audio_dur = synth_audio(eod, t0, t_end + mean_dt, audio_path)
    print(f"EOD pops in window:    {n_clicks}")
    print(f"Audio duration:        {audio_dur:.3f} s")

    # --- Step 4: encode (or remux) + mux ---
    if args.audio_only:
        # Reuse already-encoded video; only swap the audio track. Write to a
        # temp file first so --out can equal the source video.
        tmp_out = args.out + ".tmp.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-i", args.audio_only,        # 0: existing video (+old audio)
            "-i", audio_path,             # 1: new audio
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            tmp_out,
        ]
        print("\nRunning:", " ".join(cmd), "\n")
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, args.out)
    else:
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", concat_path,
            "-i", audio_path,
            "-map", "0:v", "-map", "1:a",
            "-fps_mode", "passthrough",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(args.crf),
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            args.out,
        ]
        print("\nRunning:", " ".join(cmd), "\n")
        subprocess.run(cmd, check=True)

    if not args.keep_intermediates:
        for p in (concat_path, audio_path):
            try:
                os.remove(p)
            except OSError:
                pass

    print(f"\nDone -> {args.out}")


if __name__ == "__main__":
    main()
