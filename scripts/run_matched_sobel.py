#!/usr/bin/env python3
"""Matched-Sobel three-path throughput experiment.

WHY THIS EXISTS / SCOPE
-----------------------
The historical long-run (outputs/FrameFlow_longrun_results.json) used
--kernel shared. In that variant the SYNCHRONOUS path (GpuPipeline::process)
calls launch_sobel_shared(), but the ASYNC double-buffer path
(DoubleBufferedPipeline::submit) unconditionally calls launch_sobel_naive().
So the three historic paths did NOT share one Sobel implementation: the
double-buffer path's extra speed was confounded by a different (cheaper) Sobel.

This experiment fixes the Sobel implementation across all three paths.
It uses --kernel separable, for which BOTH GpuPipeline::process and
DoubleBufferedPipeline::submit execute the SAME separable blur + naive Sobel
(verified in src/pipeline.cu). This is NOT the same blur as the historical
shared Gaussian, so these numbers must NOT be attributed back to that run.

Native rebuild (adding an explicit Sobel flag / fixing the shared async path)
was attempted but blocked: nvcc's MSVC detection invokes reg.exe, which the
sandbox forbids, even with MSVC env vars set manually. Hence the existing
prebuilt build/frameflow.exe is used as-is (its embedded kernels were checked
with cuobjdump: sobelNaive, sobelShared and all blur variants are present).

WHAT IS MEASURED
----------------
Timed: same deterministic clip (1800 frames, 1920x1080), same config
(separable 5x5, default 16x16 block, warmup 30, no --output => decode only).
Three REAL CLI paths, each run 5 times in rotation:
    sync_pageable : frameflow --input ... --kernel separable
    sync_pinned   : frameflow --input ... --kernel separable --pinned-host
    double_pinned : frameflow --input ... --kernel separable --double-buffer
Timing uses the program's own LONGRUN line (t0 after warmup -> t1 after last
frame / final drain; no encoding), identical window for all three paths.

Validation (separate, NOT timed): --hash-out writes a lossless FNV-1a hash of
each raw output edge map at the emit point before encoding. Hashes, frame order
and count are compared frame-by-frame across the three paths.

Output goes ONLY to outputs/matched_sobel/ (never overwrites historical results
or the video). See brief_zh.md for the write-up and caveats.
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
OUT = os.path.join(REPO, "outputs", "matched_sobel")
LOG_DIR = os.path.join(OUT, "logs")
HASH_DIR = os.path.join(OUT, "hashes")
JSON_PATH = os.path.join(OUT, "raw_results.json")

FRAMES = 1800
WARMUP = 30
KSIZE = 5
SIGMA = 1.4
VARIANT = "separable"
ROUNDS = 5

PATHS = {
    "sync_pageable": [],
    "sync_pinned": ["--pinned-host"],
    "double_pinned": ["--double-buffer"],
}
BASE_ORDER = ["sync_pageable", "sync_pinned", "double_pinned"]

LONGRUN_RE = re.compile(r"LONGRUN frames=(\d+) elapsed_ms=([0-9.]+) fps=([0-9.]+)")


def child_env():
    env = os.environ.copy()
    env["PATH"] = BUILD + os.pathsep + CONDA_BIN + os.pathsep + env.get("PATH", "")
    return env


def run_cli(args, log_path, timeout=600):
    cmd = [EXE] + args
    proc = subprocess.run(
        cmd, cwd=BUILD, env=child_env(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=timeout,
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
        # No --output: decode + process only, no encoding.
        # No --block: program default 16x16.
    ]


def parse_longrun(stdout):
    m = LONGRUN_RE.search(stdout)
    if not m:
        raise RuntimeError("LONGRUN line missing from CLI output:\n" + stdout[-1000:])
    return {
        "frames": int(m.group(1)),
        "elapsed_ms": float(m.group(2)),
        "fps": float(m.group(3)),
        "raw_line": m.group(0),
    }


def stats(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def probe_environment():
    env = {"collected_at_utc": datetime.now(timezone.utc).isoformat()}
    env["os"] = platform.platform()
    env["python"] = sys.version.split()[0]

    def first_line(cmd):
        try:
            out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, shell=False, timeout=60).stdout.strip().splitlines()
            return out[0] if out else ""
        except Exception as e:
            return "error: " + str(e)

    env["gpu"] = first_line([
        "nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
        "--format=csv,noheader",
    ])
    nvcc = os.path.join(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"),
                        "bin", "nvcc.exe")
    env["nvcc"] = first_line([nvcc, "--version"])
    cache = os.path.join(BUILD, "CMakeCache.txt")
    if os.path.exists(cache):
        fields = {}
        for line in open(cache, encoding="utf-8", errors="ignore"):
            for key in ("CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER",
                        "CMAKE_CUDA_ARCHITECTURES", "CMAKE_GENERATOR",
                        "CMAKE_BUILD_TYPE", "OpenCV_DIR"):
                if line.startswith(key + ":"):
                    fields[key] = line.split("=", 1)[1].strip()
        env["cmake_cache"] = fields
    ninja = os.path.join(BUILD, "build.ninja")
    if os.path.exists(ninja):
        txt = open(ninja, encoding="utf-8", errors="ignore").read()
        env["nvcc_gencode"] = sorted(set(
            re.findall(r"arch=compute_\d+,code=\[?[^\s\"]+", txt)))
    env["exe_size"] = os.path.getsize(EXE)
    env["exe_mtime"] = os.path.getmtime(EXE)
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
    cap.release()
    return result


def probe_binary_kernels():
    """Record which device kernels are actually embedded in the binary."""
    cu = os.path.join(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"),
                      "bin", "cuobjdump.exe")
    res = {"tool": cu, "tool_exists": os.path.exists(cu)}
    if not os.path.exists(cu):
        return res
    try:
        p = subprocess.run([cu, "--dump-resource-usage", EXE], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=180)
        res["code"] = p.returncode
        txt = p.stdout
        funcs = sorted(set(
            re.findall(r"Function\s+\S+?(\d+[A-Za-z]+)\b", txt)
        ))
        # More robust: collect demangled-ish names containing known kernels.
        names = []
        for ln in txt.splitlines():
            if ln.strip().startswith("Function "):
                names.append(ln.strip())
        res["function_lines"] = names
        for target in ("sobelNaive", "sobelShared", "gaussianBlurNaive",
                       "gaussianBlurHorizontal", "gaussianBlurVertical",
                       "gaussianBlurHorizontalShared", "gaussianBlurVerticalShared",
                       "bgrToGrayscale", "fusedGrayHorizontal"):
            res[target] = any(target in ln for ln in names)
        res["arch_sm89"] = "sm_89" in txt or "compute_89" in txt
    except Exception as e:
        res["error"] = str(e)
    return res


def main():
    ap = argparse.ArgumentParser(description="Matched-Sobel three-path throughput experiment.")
    ap.add_argument("--skip-video-probe", action="store_true",
                    help="skip the full decode count of the video (faster)")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(HASH_DIR, exist_ok=True)

    if not os.path.exists(EXE):
        sys.exit("error: %s not found; build first" % EXE)
    if not os.path.exists(VIDEO):
        sys.exit("error: %s not found" % VIDEO)

    result = {
        "experiment": "Matched-Sobel three-path throughput (separable blur + naive Sobel on all paths)",
        "rationale": (
            "Historical shared run had mismatched Sobel: sync used launch_sobel_shared, "
            "double-buffer used launch_sobel_naive. This run fixes Sobel by using --kernel "
            "separable, where both GpuPipeline::process and DoubleBufferedPipeline::submit "
            "run separable blur + naive Sobel. NOT the same blur as historical shared; "
            "numbers must not be attributed back to that run."
        ),
        "config": {
            "clip": os.path.relpath(VIDEO, REPO),
            "frames": FRAMES,
            "resolution": "1920x1080",
            "source_fps": 30,
            "kernel_variant": VARIANT,
            "sobel": "naive (identical on all three paths)",
            "blur": "separable horizontal+vertical Gaussian (identical on all three paths)",
            "ksize": KSIZE,
            "sigma": SIGMA,
            "block": "default 16x16 (no --block flag)",
            "warmup": WARMUP,
            "rounds": ROUNDS,
            "encoding_during_timing": False,
            "output_flag": "none (decode + process only)",
            "timing_window": "t0 after warmup -> t1 after last frame / final drain; no encode",
        },
        "paths": {
            "sync_pageable": "GpuPipeline, pageable H2D/D2H staging (default)",
            "sync_pinned": "GpuPipeline with --pinned-host (cudaMallocHost staging)",
            "double_pinned": "DoubleBufferedPipeline with --double-buffer (two pinned async slots)",
        },
        "environment": probe_environment(),
        "binary_kernel_check": probe_binary_kernels(),
    }
    if not args.skip_video_probe:
        result["video"] = probe_video()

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
        and not mismatch and not errors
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

    # ---- Part 3: paired round wins + relative medians ---------------------
    # For each round, rank paths by fps (higher = faster), record the winner,
    # and each path's fps relative to that round's median and to the path's
    # own 5-run median.
    per_round = []
    wins = {name: 0 for name in PATHS}
    for rnd in range(1, ROUNDS + 1):
        entries = []
        for name in BASE_ORDER:
            rec = next(x for x in timing[name] if x["round"] == rnd)
            entries.append({"path": name, "fps": rec["fps"], "elapsed_ms": rec["elapsed_ms"]})
        round_median = statistics.median(e["fps"] for e in entries)
        ranked = sorted(entries, key=lambda e: e["fps"], reverse=True)
        winner = ranked[0]["path"]
        wins[winner] += 1
        for e in entries:
            e["rank"] = next(i for i, r in enumerate(ranked, 1) if r["path"] == e["path"])
            e["rel_to_round_median"] = e["fps"] / round_median
            e["rel_to_own_median"] = e["fps"] / fps_summary[e["path"]]["fps_stats"]["median"]
        per_round.append({"round": rnd, "round_median_fps": round_median,
                          "winner": winner, "entries": entries})

    grand = statistics.median([x["fps"] for runs in timing.values() for x in runs])
    rel = {}
    for name, s in fps_summary.items():
        rel[name] = {
            "median_fps": s["fps_stats"]["median"],
            "grand_median_fps": grand,
            "median_over_grand": s["fps_stats"]["median"] / grand,
            "wins": wins[name],
        }
    result["paired_analysis"] = {
        "per_round": per_round,
        "wins": wins,
        "relative_to_grand_median": rel,
        "note": "win = highest fps within a round; higher fps = faster. "
                "rel_to_round_median and median_over_grand are dimensionless ratios.",
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {JSON_PATH}")
    print(f"validation passed = {all_equal}, mismatches = {len(mismatch)}")
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())
