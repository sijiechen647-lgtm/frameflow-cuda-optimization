# -*- coding: utf-8 -*-
"""2x2 operator x scheduling factorial ablation on the SAME integrated video
pipeline (full 1080p/4K decode -> GPU -> mp4v write/flush), real measurements.

This de-confoundes the two factors that were entangled in
scripts/integrated_video.py (base = original kernels + pageable + 1 slot,
opt = C64x2+vert2+fast + pinned + 2 slots):

  Factor O (operator), unified front/back-end and output semantics:
    orig = k_bgr_to_gray + k_horizontal_shared + k_vertical_shared + k_sobel_naive
    opt  = k_fused_gray_horizontal_shared (C64x2) + vert2 + fast
  Factor S (scheduling):
    1x1  = ONE stream, ONE slot, submit -> per-frame wait (synchronize each frame)
    2x2  = TWO streams, TWO slots, ordered recycling (deque; drain when full)

HELD CONSTANT for ALL FOUR cells (this is the point of the ablation):
    * pinned in/out staging: every Slot has a pinned `inp` (H,W,3) and a pinned
      `ret` (H,W); `np.copyto(self.inp, frame)` is ALWAYS executed, H2D reads
      from the pinned `inp`, D2H writes to the pinned `ret`. No pageable path.
    * same gaussian weights (gaussian_1d(5,1.4)), same constants, same grid
      tricks, same grayscale mp4v 30fps output semantics.
    * ONE unified host timer: time.perf_counter() spanning reader open, all
      decoding, all GPU work, final drain, release, and (encode mode) writer
      open + flush. NO CUDA events are used anywhere.
    * 30 warmup frames per cell outside the timer; 1800 frames per run.

Stages (resumable, checkpointed into results_<res>.json after every run):
    python factorial_2x2.py --res 1080p --stage validate
    python factorial_2x2.py --res 1080p --stage rounds --mode with_encode --round-start 1 --round-end 4
    python factorial_2x2.py --res 1080p --stage rounds --mode no_encode
    python factorial_2x2.py --res 1080p --stage finalize
(same with --res 4k; use --stage all only for the fast 1080p case.)

Run with the anaconda3 base interpreter (cupy 13.6.0 / cv2 4.13.0), e.g.
    /c/Users/Sijie/anaconda3/python.exe factorial_2x2.py --res 1080p --stage validate
"""
import argparse
import ast
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from abc_experiment import cp, np, CUDA_SRC, gaussian_1d  # noqa: E402

RESULTS = {
    "1080p": HERE / "results_1080p.json",
    "4k": HERE / "results_4k.json",
}
VIDEO = {
    "1080p": REPO / "data" / "longrun_deterministic_1080p30_1800f.mp4",
    "4k": HERE.parent / "integrated_4k" / "source_4k.mp4",
}
RES = {"1080p": (1920, 1080), "4k": (3840, 2160)}
CELLS = ("orig_1x1", "orig_2x2", "opt_1x1", "opt_2x2")
NSLOT = {"1x1": 1, "2x2": 2}
OPERATOR = {"orig": "orig", "opt": "opt"}
WARMUP = 30
NFRAMES = 1800
FPS = 30
# 4 rounds, each a cyclic rotation => each cell occupies every position once
ORDERS = [
    ("orig_1x1", "orig_2x2", "opt_1x1", "opt_2x2"),
    ("orig_2x2", "opt_1x1", "opt_2x2", "orig_1x1"),
    ("opt_1x1", "opt_2x2", "orig_1x1", "orig_2x2"),
    ("opt_2x2", "orig_1x1", "orig_2x2", "opt_1x1"),
]
FFMPEG = REPO / "conda-cpp" / "Library" / "bin" / "ffmpeg.exe"


# ---------------------------------------------------------------------------
# results helpers
# ---------------------------------------------------------------------------
def base_doc(res):
    w, h = RES[res]
    return {
        "experiment": "factorial_2x2 operator x scheduling ablation",
        "resolution": f"{w}x{h}",
        "source_clip": str(VIDEO[res].relative_to(REPO)),
        "gpu": str(cp.cuda.runtime.getDeviceProperties(0)["name"]),
        "opencv": cv2.__version__,
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "nframes": NFRAMES,
        "warmup_frames_per_cell": WARMUP,
        "rounds_per_condition": 4,
        "round_orders": [list(o) for o in ORDERS],
        "protocol": (
            "All four cells use identical PINNED in/out staging (np.copyto into "
            "a pinned inp buffer, H2D from pinned inp, D2H into pinned ret) and "
            "identical gaussian_1d(5,1.4) weights / output semantics. Operator "
            "factor: orig(gray+shared-H+shared-V+naive-Sobel) vs "
            "opt(C64x2 fused gray+H, vert2, fast). Scheduling factor: 1x1 "
            "(one stream/one slot, submit then per-frame wait) vs 2x2 (two "
            "streams/two slots, ordered recycling). ONE unified host timer "
            "time.perf_counter() spans reader open + all decode + GPU + final "
            "drain + release (+ writer open/flush in encode mode); NO CUDA "
            "events are used. 30 warmup frames outside timer. Balanced Latin-"
            "square round order (4 rounds). mp4v grayscale 30fps."
        ),
        "cells": {
            "orig_1x1": "original operator + single stream/single slot per-frame wait + pinned staging",
            "orig_2x2": "original operator + two streams/two slots ordered recycling + pinned staging",
            "opt_1x1": "C64x2+vert2+fast operator + single stream/single slot per-frame wait + pinned staging",
            "opt_2x2": "C64x2+vert2+fast operator + two streams/two slots ordered recycling + pinned staging",
        },
        "validation": {},
        "rounds": {},
        "summary": {},
    }


def load(res):
    p = RESULTS[res]
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return base_doc(res)


def save(res, r):
    RESULTS[res].write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# CUDA setup (verbatim kernel set from integrated_video.py / integrated_4k.py)
# ---------------------------------------------------------------------------
def setup(w, h):
    extra = next(
        ast.literal_eval(n.value)
        for n in ast.parse((REPO / "scripts/backend_compare.py").read_text(encoding="utf8")).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "EXTRA" for t in n.targets)
    )
    p = cp.cuda.nvrtc.createProgram(CUDA_SRC + extra, "factorial2x2", [], [])
    cp.cuda.nvrtc.compileProgram(p, ["-arch=compute_89"])
    m = cp.cuda.function.Module()
    m.load(cp.cuda.nvrtc.getPTX(p))
    cp.cuda.nvrtc.destroyProgram(p)
    fn = {n: m.get_function(n) for n in (
        "k_bgr_to_gray", "k_horizontal_shared", "k_vertical_shared",
        "k_sobel_naive", "k_fused_gray_horizontal_shared", "vert2", "fast",
    )}
    weights = cp.asarray(gaussian_1d(5, 1.4))
    cp.cuda.Stream.null.synchronize()
    b = (16, 16)
    g = ((w + 15) // 16, (h + 15) // 16)
    wh = (np.int32(w), np.int32(h))
    five = np.int32(5)
    return dict(fn=fn, weights=weights, b=b, g=g, wh=wh, five=five, w=w, h=h)


class Slot:
    """One stream + one device-buffer set + PINNED in/out host buffers.

    `operator` selects the kernel chain; staging is identical for every cell.
    """

    def __init__(self, operator, ctx):
        self.operator = operator
        self.fn = ctx["fn"]
        self.weights = ctx["weights"]
        self.b = ctx["b"]
        self.g = ctx["g"]
        self.wh = ctx["wh"]
        self.five = ctx["five"]
        self.w, self.h = ctx["w"], ctx["h"]
        self.s = cp.cuda.Stream(non_blocking=True)
        self.bgr = cp.empty((self.h, self.w, 3), np.uint8)
        self.gray, self.blur, self.edge = [
            cp.empty((self.h, self.w), np.uint8) for _ in range(3)
        ]
        self.tmp = cp.empty((self.h, self.w), np.float32)
        # pinned staging, ALWAYS present and ALWAYS used (all four cells)
        self.inp = np.ndarray((self.h, self.w, 3), np.uint8,
                              buffer=cp.cuda.alloc_pinned_memory(self.h * self.w * 3))
        self.ret = np.ndarray((self.h, self.w), np.uint8,
                              buffer=cp.cuda.alloc_pinned_memory(self.h * self.w))

    def submit(self, frame):
        s = self.s
        fn = self.fn
        w, h = self.w, self.h
        # unified pinned staging for EVERY cell
        np.copyto(self.inp, frame)
        cp.cuda.runtime.memcpyAsync(self.bgr.data.ptr, self.inp.ctypes.data,
                                    self.inp.nbytes, 1, s.ptr)

        def k(n, gr, bl, args, sm=0):
            fn[n](gr, bl, args, stream=s, shared_mem=sm)

        if self.operator == "opt":
            k("k_fused_gray_horizontal_shared", ((w + 63) // 64, (h + 1) // 2),
              (64, 2), (self.bgr, self.gray, self.tmp, self.weights, self.five, *self.wh), 544)
            k("vert2", (self.g[0], (h + 31) // 32), self.b,
              (self.tmp, self.blur, self.weights, *self.wh))
            k("fast", self.g, self.b, (self.blur, self.edge, *self.wh))
        else:
            k("k_bgr_to_gray", self.g, self.b, (self.bgr, self.gray, *self.wh))
            k("k_horizontal_shared", self.g, self.b,
              (self.gray, self.tmp, self.weights, self.five, *self.wh), 1280)
            k("k_vertical_shared", self.g, self.b,
              (self.tmp, self.blur, self.weights, self.five, *self.wh), 1280)
            k("k_sobel_naive", self.g, self.b, (self.blur, self.edge, *self.wh))
        cp.cuda.runtime.memcpyAsync(self.ret.ctypes.data, self.edge.data.ptr,
                                    self.ret.nbytes, 2, s.ptr)


def build_pools(ctx):
    pools = {}
    for cell in CELLS:
        operator = cell.split("_")[0]
        nslot = NSLOT[cell.split("_")[1]]
        pools[cell] = [Slot(operator, ctx) for _ in range(nslot)]
    cap = cv2.VideoCapture(str(VIDEO[RES_KEY]))
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape[:2] == (ctx["h"], ctx["w"]), (
        "bad source frame", None if not ok else first.shape)
    for cell, pool in pools.items():
        for i in range(WARMUP):
            z = pool[i % len(pool)]
            z.submit(first)
            z.s.synchronize()
    return pools


# ---------------------------------------------------------------------------
# runner: ONE unified host timer, no events
# ---------------------------------------------------------------------------
def run(cell, pool, dest=None, check=False):
    nslot = len(pool)
    w, h = RES[RES_KEY]
    q = deque()
    hashes = []
    n = 0
    t = time.perf_counter()  # single unified host timer (reader open .. release/flush)
    c = cv2.VideoCapture(str(VIDEO[RES_KEY]))
    assert c.isOpened()
    writer = (cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h), False)
              if dest else None)
    assert (not dest) or writer.isOpened()

    def finish():
        z = q.popleft()
        z.s.synchronize()
        if check:
            hashes.append(hashlib.sha256(z.ret).hexdigest())
        if writer:
            writer.write(z.ret)

    while True:
        ok, frame = c.read()
        if not ok:
            break
        z = pool[n % nslot]
        z.submit(frame)
        q.append(z)
        n += 1
        if nslot == 1:
            finish()                 # single stream/slot: per-frame wait
        elif len(q) == nslot:        # two streams/slots: ordered recycling
            finish()
    while q:
        finish()
    if writer:
        writer.release()             # flush inside timer
    c.release()
    dt = time.perf_counter() - t
    assert n == NFRAMES, (cell, n)
    return dict(seconds=dt, fps=n / dt, frames=n), hashes


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def readback(path, w, h):
    c = cv2.VideoCapture(str(path))
    n, bad = 0, 0
    while True:
        ok, img = c.read()
        if not ok:
            break
        if img.shape[:2] != (h, w):
            bad += 1
        n += 1
    c.release()
    rc = fn = None
    err = ""
    if FFMPEG.exists():
        cmd = [str(FFMPEG), "-hide_banner", "-v", "error", "-nostats",
               "-progress", "pipe:1", "-i", str(path), "-f", "null", "-"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        rc = p.returncode
        err = p.stderr.strip()
        for line in p.stdout.splitlines():
            if line.startswith("frame="):
                fn = int(line.split("=", 1)[1])
    return {"frames": n, "shape_mismatch": bad, "resolution": f"{w}x{h}",
            "bytes": path.stat().st_size, "ffmpeg_decode_rc": rc,
            "ffmpeg_decoded_frames": fn, "ffmpeg_stderr": err}


def do_validate(r, pools, ctx):
    w, h = RES[RES_KEY]
    hdir = HERE / "hashes"
    hdir.mkdir(exist_ok=True)
    vdir = HERE / ("validate_" + RES_KEY)
    vdir.mkdir(exist_ok=True)
    val = r["validation"]
    all_hashes = {}
    for cell in CELLS:
        dest = vdir / f"{cell}.mp4"
        stat, hashes = run(cell, pools[cell], dest=dest, check=True)
        (hdir / f"{RES_KEY}_{cell}.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
        all_hashes[cell] = hashes
        rb = readback(dest, w, h)
        assert rb["frames"] == NFRAMES and rb["shape_mismatch"] == 0, (cell, rb)
        assert rb["ffmpeg_decode_rc"] in (None, 0) and rb["ffmpeg_decoded_frames"] in (None, NFRAMES), (cell, rb)
        val[cell] = {
            "hash_count": len(hashes), "frames": stat["frames"],
            "hashlist_sha256": hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
            "readback": rb,
        }
        # free the validation mp4 after evidence is recorded (keep hashes)
        dest.unlink()
        print(f"[{RES_KEY}] validate {cell}: {len(hashes)} hashes, "
              f"readback {rb['frames']} frames, shape_bad={rb['shape_mismatch']}", flush=True)
    ref = all_hashes[CELLS[0]]
    mismatches = {c: sum(a != b for a, b in zip(ref, all_hashes[c])) for c in CELLS}
    cross = {c: hashlib.sha256("\n".join(all_hashes[c]).encode()).hexdigest() for c in CELLS}
    val["compared"] = NFRAMES
    val["four_paths_bit_exact"] = all(v == 0 for v in mismatches.values())
    val["mismatches_vs_orig_1x1"] = mismatches
    val["hashlist_sha256_by_cell"] = cross
    assert val["four_paths_bit_exact"], mismatches
    save(RES_KEY, r)
    print(f"[{RES_KEY}] validation OK: 4 paths bit-exact over {NFRAMES} frames", flush=True)


def do_rounds(r, pools, mode, start, end):
    key = "with_encode" if mode else "no_encode"
    runs = r["rounds"].setdefault(key, {})
    for c in CELLS:
        runs.setdefault(c, [])
    for j in range(start - 1, end):
        order = ORDERS[j % len(ORDERS)]
        row = {}
        for cell in order:
            dest = (HERE / f"{RES_KEY}_{cell}_{key}.mp4") if mode else None
            stat, _ = run(cell, pools[cell], dest=dest)
            row[cell] = stat
            runs[cell].append(stat)
        (HERE / "rounds" / f"{RES_KEY}_{key}_round{int(j + 1):02d}.json").write_text(
            json.dumps({"round": j + 1, "order": list(order), "results": row},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        save(RES_KEY, r)
        print(f"[{RES_KEY}] {key} round {j + 1}: " +
              " ".join(f"{c}={row[c]['fps']:.2f}fps/{row[c]['seconds']:.1f}s" for c in CELLS),
              flush=True)


def do_finalize(r):
    w, h = RES[RES_KEY]
    val = r["validation"]
    for key in ("with_encode", "no_encode"):
        for cell in CELLS:
            runs = r["rounds"].get(key, {}).get(cell, [])
            assert len(runs) >= 4, (key, cell, len(runs))
    # readback of the final encoded videos (one per cell)
    for cell in CELLS:
        path = HERE / f"{RES_KEY}_{cell}_with_encode.mp4"
        if path.exists():
            rb = readback(path, w, h)
            val[f"encoded_video_{cell}"] = rb
            assert rb["frames"] == NFRAMES and rb["shape_mismatch"] == 0, (cell, rb)
            print(f"[{RES_KEY}] readback OK {cell}: {rb['frames']} frames, {rb['bytes']} bytes", flush=True)
    hashes = {}
    for cell in CELLS:
        p = HERE / f"{RES_KEY}_{cell}_with_encode.mp4"
        if p.exists():
            hashes[cell] = hashlib.sha256(p.read_bytes()).hexdigest()
    if hashes:
        val["encoded_video_sha256"] = hashes
        val["encoded_videos_byte_identical"] = len(set(hashes.values())) == 1

    summary = {}
    for key, bycell in r["rounds"].items():
        med = {c: statistics.median(x["seconds"] for x in bycell[c]) for c in CELLS}
        medfps = {c: statistics.median(x["fps"] for x in bycell[c]) for c in CELLS}
        # medians of per-round differences (paired by round index) are also reported raw
        def paired(a, b):  # median of per-round (a - b) in seconds
            n = min(len(bycell[a]), len(bycell[b]))
            return statistics.median(bycell[a][i]["seconds"] - bycell[b][i]["seconds"]
                                     for i in range(n))
        op1 = paired("orig_1x1", "opt_1x1")     # >0 => opt operator faster at 1x1
        op2 = paired("orig_2x2", "opt_2x2")     # >0 => opt operator faster at 2x2
        sco = paired("orig_1x1", "orig_2x2")    # >0 => 2x2 scheduling faster at orig
        scp = paired("opt_1x1", "opt_2x2")      # >0 => 2x2 scheduling faster at opt
        joint = paired("orig_1x1", "opt_2x2")   # total time saved by both factors
        interaction = op1 - op2                 # operator effect difference across scheduling
        summary[key] = {
            "median_seconds": med,
            "median_fps": medfps,
            "median_time_diff_s": {
                "operator_at_1x1_orig_minus_opt": op1,
                "operator_at_2x2_orig_minus_opt": op2,
                "scheduling_at_orig_1x1_minus_2x2": sco,
                "scheduling_at_opt_1x1_minus_2x2": scp,
                "joint_orig_1x1_minus_opt_2x2": joint,
                "interaction_operator_effect_diff_1x1_minus_2x2": interaction,
            },
            "speedup_ratio_from_median_seconds": {
                "operator_at_1x1": med["orig_1x1"] / med["opt_1x1"],
                "operator_at_2x2": med["orig_2x2"] / med["opt_2x2"],
                "scheduling_at_orig": med["orig_1x1"] / med["orig_2x2"],
                "scheduling_at_opt": med["opt_1x1"] / med["opt_2x2"],
                "joint": med["orig_1x1"] / med["opt_2x2"],
            },
            "n_rounds": {c: len(bycell[c]) for c in CELLS},
        }
    r["summary"] = summary
    save(RES_KEY, r)
    print(f"[{RES_KEY}] summary:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    global RES_KEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, choices=["1080p", "4k"])
    ap.add_argument("--stage", required=True, choices=["validate", "rounds", "finalize", "all"])
    ap.add_argument("--mode", choices=["with_encode", "no_encode"], default="with_encode")
    ap.add_argument("--round-start", type=int, default=1)
    ap.add_argument("--round-end", type=int, default=4)
    args = ap.parse_args()
    RES_KEY = args.res
    w, h = RES[RES_KEY]
    r = load(RES_KEY)
    ctx = setup(w, h)
    pools = build_pools(ctx)
    if args.stage in ("validate", "all"):
        do_validate(r, pools, ctx)
    if args.stage == "rounds":
        do_rounds(r, pools, args.mode == "with_encode", args.round_start, args.round_end)
    if args.stage == "all":
        for mode in (True, False):
            do_rounds(r, pools, mode, 1, 4)
    if args.stage in ("finalize", "all"):
        do_finalize(r)


if __name__ == "__main__":
    main()
