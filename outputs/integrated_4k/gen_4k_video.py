#!/usr/bin/env python3
"""Native 4K deterministic source clip for the 4K integrated video comparison.

Data source: the SAME deterministic generator as frameflow/scripts/gen_longrun_video.py
(the clip behind data/longrun_deterministic_1080p30_1800f.mp4), parameterized for
W=3840, H=2160. The gradient uses normalized x_grid/y_grid, so it is identical in
relative coordinates; the moving square half-size and sweeping bar width are scaled
by W/1920 (=2) to preserve the same relative geometry as the 1080p clip.

Streamed as raw BGR24 into ffmpeg libx264 qp=0 yuv444p (mathematically lossless).
Every frame is a pure function of its index: byte-for-byte reproducible, no resize
anywhere in the benchmark timing.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

W, H = 3840, 2160
REF_W, REF_H = 1920, 1080
DEFAULTS = dict(frames=1800, fps=30, qp=0)


def render_frame(i, total, y_grid, x_grid):
    t = i / max(total - 1, 1)
    phase = 2.0 * np.pi * t
    scale = W / REF_W

    wave = 0.5 + 0.5 * np.sin(phase + 3.0 * (x_grid + y_grid))
    frame = np.empty((H, W, 3), dtype=np.uint8)
    frame[:, :, 0] = (30 + 120 * wave).astype(np.uint8)          # B
    frame[:, :, 1] = (40 + 150 * (1.0 - wave)).astype(np.uint8)  # G
    frame[:, :, 2] = (60 + 100 * wave).astype(np.uint8)          # R

    half = int(110 * scale)
    cx = int(W * (0.15 + 0.70 * (0.5 - 0.5 * np.cos(phase))))
    cy = int(H * (0.50 + 0.18 * np.sin(phase)))
    x0, x1 = max(0, cx - half), min(W, cx + half)
    y0, y1 = max(0, cy - half), min(H, cy + half)
    frame[y0:y1, x0:x1] = (250, 250, 250)

    bx = int(W * ((1.0 - t) % 1.0))
    bw = int(12 * scale)
    frame[:, bx:min(W, bx + bw)] = (20, 20, 20)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Generate deterministic lossless native 4K FrameFlow clip.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--frames", type=int, default=DEFAULTS["frames"])
    ap.add_argument("--fps", type=int, default=DEFAULTS["fps"])
    ap.add_argument("--qp", type=int, default=DEFAULTS["qp"])
    args = ap.parse_args()
    if args.frames < 1:
        sys.exit("error: --frames must be positive")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cmd = [
        args.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
        "-r", str(args.fps), "-i", "-",
        "-frames:v", str(args.frames),
        "-c:v", "libx264", "-qp", str(args.qp), "-pix_fmt", "yuv444p",
        "-preset", "medium", "-an", args.output,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    y_grid = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x_grid = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    try:
        for i in range(args.frames):
            proc.stdin.write(render_frame(i, args.frames, y_grid, x_grid).tobytes())
            if (i + 1) % 300 == 0:
                print(f"generated {i+1}/{args.frames}", flush=True)
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        sys.exit(f"error: ffmpeg exited {rc}")
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Wrote {args.output}: {W}x{H}, {args.frames} frames @ {args.fps} fps, "
          f"qp={args.qp} (lossless), {size_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
