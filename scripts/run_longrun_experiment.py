#!/usr/bin/env python3
"""Reproducible FrameFlow long-run experiment.

Part 1 (timed): the same deterministic clip, the same config (shared 5x5,
default 16x16 block, warmup 30, 1800 frames), three REAL CLI paths:
    sync_pageable  : frameflow --input ... (default, pageable staging)
    sync_pinned    : frameflow --input ... --pinned-host
    double_pinned  : frameflow --input ... --double-buffer
Each path is run 5 times in a rotated order. Encoding is disabled (no
--output). The program's own LONGRUN line is used for timing: its window is
t0 after warmup to t1 after the last frame / final drain, identical for all
three paths.

Part 2 (separate, NOT timed): the same three paths are run again with
--hash-out, which writes a lossless FNV-1a hash of each raw output edge map at
the emit point, immediately before encoding. Hashes, frame order and count
(including the final drain) are compared across paths; no lossy video and no
--validate are involved.

Everything (config, environment, commands, per-run raw data, statistics and
validation) is written to outputs/FrameFlow_longrun_results.json.
"""

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(REPO, "build")
EXE = os.path.join(BUILD, "frameflow.exe")
CONDA_BIN = os.path.join(REPO, "conda-cpp", "Library", "bin")
VIDEO = os.path.join(REPO, "data", "longrun_deterministic_1080p30_1800f.mp4")
OUT_DIR = os.path.join(REPO, "outputs")
LOG_DIR = os.path.join(OUT_DIR, "logs")
HASH_DIR = os.path.join(OUT_DIR, "hashes")
JSON_PATH = os.path.join(OUT_DIR, "FrameFlow_longrun_results.json")

FRAMES = 1800
WARMUP = 30
KSIZE = 5
SIGMA = 1.4
VARIANT = "shared"
ROUNDS = 5

PATHS = {
    "sync_pageable": [],
    "sync_pinned": ["--pinned-host"],
    "double_pinned": ["--double-buffer"],
}
# Rotate the base order each round so no path always runs first or last.
BASE_ORDER = ["sync_pageable", "sync_pinned", "double_pinned"]

LONGRUN_RE = re.compile(
    r"LONGRUN frames=(\d+) elapsed_ms=([0-9.]+) fps=([0-9.]+)"
)


def child_env():
    env = os.environ.copy()
    env["PATH"] = BUILD + os.pathsep + CONDA_BIN + os.pathsep + env.get("PATH", "")
    return env


def run_cli(args, log_path):
    """Run frameflow.exe with args, tee stdout+stderr to a log file."""
    cmd = [EXE] + args
    proc = subprocess.run(
        cmd, cwd=BUILD, env=child_env(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    return cmd, proc.returncode, proc.stdout


def base_args():
    return [
        "--input", VIDEO,
        "--frames", str(FRAMES),
        "--warmup", str(WARMUP),
        "--kernel", VARIANT,
        "--ksize", str(KSIZE),
        "--sigma", str(SIGMA),
        # No --output: decoding + processing only, no encoding.
        # No --block: use the program default 16x16.
    ]


def parse_longrun(stdout):
    m = LONGRUN_RE.search(stdout)
    if not m:
        raise RuntimeError("LONGRUN line missing from CLI output")
    return {
        "frames": int(m.group(1)),
        "elapsed_ms": float(m.group(2)),
        "fps": float(m.group(3)),
        "raw_line": m.group(0),
    }


def stats(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def probe_environment():
    env = {"collected_at_utc": datetime.now(timezone.utc).isoformat()}
    env["os"] = platform.platform()
    env["python"] = sys.version.split()[0]

    def first_line(cmd):
        try:
            out = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, shell=False,
            ).stdout.strip().splitlines()
            return out[0] if out else ""
        except Exception as e:  # noqa: BLE001 - diagnostic only
            return f"error: {e}"

    env["gpu"] = first_line([
        "nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
        "--format=csv,noheader",
    ])
    nvcc = os.path.join(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"), "bin", "nvcc.exe")
    env["nvcc"] = first_line([nvcc, "--version"])

    cache = os.path.join(BUILD, "CMakeCache.txt")
    if os.path.exists(cache):
        fields = {}
        with open(cache, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                for key in ("CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER",
                            "CMAKE_CUDA_ARCHITECTURES", "CMAKE_GENERATOR",
                            "CMAKE_BUILD_TYPE", "OpenCV_DIR"):
                    if line.startswith(key + ":"):
                        fields[key] = line.split("=", 1)[1].strip()
        env["cmake_cache"] = fields

    # Actual nvcc gencode flags from the generated build graph.
    ninja = os.path.join(BUILD, "build.ninja")
    if os.path.exists(ninja):
        gencode = sorted(set(re.findall(r"arch=compute_\d+,code=\[?[^\s\"]+", open(ninja, encoding="utf-8", errors="ignore").read())))
        env["nvcc_gencode"] = gencode

    return env


def probe_video():
    import cv2
    cap = cv2.VideoCapture(VIDEO)
    result = {
        "path": VIDEO,
        "size_bytes": os.path.getsize(VIDEO),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "reported_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    result["decoded_frames"] = n
    return result


def main():
    ap = argparse.ArgumentParser(description="Run the FrameFlow long-run experiment.")
    ap.add_argument("--skip-generate", action="store_true",
                    help="assume the deterministic clip already exists")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(HASH_DIR, exist_ok=True)

    if not args.skip_generate and not os.path.exists(VIDEO):
        gen = os.path.join(REPO, "scripts", "gen_longrun_video.py")
        subprocess.run([
            sys.executable, gen,
            "--output", VIDEO,
            "--ffmpeg", os.path.join(CONDA_BIN, "ffmpeg.exe"),
            "--frames", str(FRAMES), "--fps", "30", "--qp", "0",
        ], check=True)

    if not os.path.exists(EXE):
        sys.exit(f"error: {EXE} not found; build first")

    result = {
        "experiment": "FrameFlow long-run: three pipelining paths, timed + non-timed validation",
        "config": {
            "clip": os.path.relpath(VIDEO, REPO),
            "frames": FRAMES,
            "resolution": "1920x1080",
            "source_fps": 30,
            "encoding": "libx264 qp=0 yuv444p (mathematically lossless), deterministic from frame index",
            "kernel_variant": VARIANT,
            "ksize": KSIZE,
            "sigma": SIGMA,
            "block": "default 16x16 (no --block flag)",
            "warmup": WARMUP,
            "rounds": ROUNDS,
            "encoding_during_timing": False,
            "timing_window": "t0 after warmup -> t1 after last frame / final drain; no encode",
        },
        "paths": {
            "sync_pageable": "GpuPipeline, pageable H2D/D2H staging (default)",
            "sync_pinned": "GpuPipeline with --pinned-host (cudaMallocHost staging)",
            "double_pinned": "DoubleBufferedPipeline with --double-buffer (two pinned async slots)",
        },
        "environment": probe_environment(),
        "video": probe_video(),
    }

    # ---- Part 1: timed, rotated -------------------------------------------
    timing = {name: [] for name in PATHS}
    order_log = []
    for rnd in range(1, ROUNDS + 1):
        order = [BASE_ORDER[(rnd - 1 + k) % 3] for k in range(3)]
        order_log.append({"round": rnd, "order": order})
        for pos, name in enumerate(order, start=1):
            log = os.path.join(LOG_DIR, f"timing_r{rnd}_{pos}_{name}.log")
            cmd, code, stdout = run_cli(base_args() + PATHS[name], log)
            parsed = parse_longrun(stdout)
            timing[name].append({
                "round": rnd,
                "position": pos,
                "path": name,
                "command": cmd,
                "exit_code": code,
                **parsed,
            })
            print(f"[timed] r{rnd} p{pos} {name:14s} fps={parsed['fps']:.3f} "
                  f"frames={parsed['frames']} exit={code}", flush=True)

    fps_summary = {}
    for name, runs in timing.items():
        fps_values = [x["fps"] for x in runs]
        fps_summary[name] = {
            "runs": fps_values,
            "fps_stats": stats(fps_values),
            "actual_frames": sorted(set(x["frames"] for x in runs)),
            "elapsed_ms": [x["elapsed_ms"] for x in runs],
        }

    result["timing"] = {
        "rotation_order": order_log,
        "per_run": timing,
        "summary": fps_summary,
    }

    # ---- Part 2: non-timed, separate hash validation ----------------------
    hashes = {}
    validation_runs = {}
    for name in BASE_ORDER:
        hpath = os.path.join(HASH_DIR, f"{name}.txt")
        log = os.path.join(LOG_DIR, f"validation_{name}.log")
        cmd, code, stdout = run_cli(base_args() + PATHS[name] + ["--hash-out", hpath], log)
        with open(hpath, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        parsed = []
        for ln in lines:
            idx, h = ln.split(",")
            parsed.append((int(idx), h))
        hashes[name] = parsed
        validation_runs[name] = {
            "command": cmd,
            "exit_code": code,
            "log": os.path.relpath(log, REPO),
            "hash_file": os.path.relpath(hpath, REPO),
            "line_count": len(parsed),
        }
        print(f"[validate] {name:14s} hashes={len(parsed)} exit={code}", flush=True)

    expected = FRAMES
    errors = []
    count_check = {}
    for name, seq in hashes.items():
        expected_idx = list(range(expected))
        got_idx = [i for i, _ in seq]
        count_check[name] = {
            "count": len(seq),
            "expected_count": expected,
            "count_ok": len(seq) == expected,
            "order_ok": got_idx == expected_idx[:len(seq)] and len(seq) == expected,
            "final_drain_present": len(seq) == expected,
        }
        if len(seq) != expected:
            errors.append({"type": "count", "path": name, "got": len(seq), "expected": expected})

    # Compare every path against sync_pageable as reference, frame by frame.
    reference = hashes["sync_pageable"]
    mismatch = []
    for name in BASE_ORDER[1:]:
        seq = hashes[name]
        n = min(len(reference), len(seq))
        for i in range(n):
            if seq[i] != reference[i]:
                mismatch.append({
                    "index": i,
                    "path": name,
                    "reference": f"{reference[i][0]},{reference[i][1]}",
                    "got": f"{seq[i][0]},{seq[i][1]}",
                })
        if len(seq) != len(reference):
            errors.append({
                "type": "length_mismatch_vs_reference",
                "path": name,
                "reference": len(reference),
                "got": len(seq),
            })

    all_equal = (
        all(c["count_ok"] and c["order_ok"] for c in count_check.values())
        and not mismatch
        and not errors
    )
    result["validation"] = {
        "method": "lossless FNV-1a hash of raw output edge map at CLI emit point, before encoding; "
                  "three paths compared frame-by-frame incl. final drain",
        "not_using": ["lossy output video", "--validate"],
        "expected_frames": expected,
        "runs": validation_runs,
        "count_check": count_check,
        "reference_path": "sync_pageable",
        "mismatched_frames": mismatch,
        "mismatch_count": len(mismatch),
        "errors": errors,
        "passed": all_equal,
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {JSON_PATH}")
    print(f"validation passed = {all_equal}, mismatches = {len(mismatch)}")
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())
