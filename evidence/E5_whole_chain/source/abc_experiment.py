# -*- coding: utf-8 -*-
"""A/B/C first-stage CUDA experiment (real measurement on the local RTX 5060).

  A = standalone grayscale kernel + horizontal shared Gaussian
  B = project's existing fusedGrayHorizontal (algorithm reused verbatim)
  C = new fused kernel: collaboratively load grayscale (with halo) into shared

Downstream is IDENTICAL for all three: shared vertical Gaussian, naive Sobel.
Same stream, same device buffers, same block, same filter, same timing.

Compilation note: the sandbox blocks reg.exe, which nvcc needs for MSVC
detection, so the native CMake target cannot be built here. The kernels below
are the project's kernels.cu device code, wrapped with `extern "C"` and with
the constant-memory weights passed as a shared device pointer. They are
compiled at runtime by NVRTC (in-process, no reg.exe) to PTX and loaded via
the CUDA driver, which JITs the PTX to this GPU's native sm_120. Every number
written by this script is a real CUDA-event / host-wall measurement.

Usage:
  python scripts/abc_experiment.py --out outputs/abc_experiment
"""

import argparse
import json
import os
import statistics
import time

import cupy as cp
import numpy as np

KSIZE = 5
SIGMA = 1.4
BLOCK_X = 16
BLOCK_Y = 16
ROUNDS = 5
FRAMES_PER_VARIANT = 4
WARMUP = 30

BENCH_RES = [(1920, 1080, "1920x1080"), (3840, 2160, "3840x2160")]
CHECK_RES = [
    (1920, 1080, "1920x1080"),
    (3840, 2160, "3840x2160"),
    (1919, 1081, "1919x1081_odd"),
    (641, 481, "641x481_odd"),
    (7, 9, "7x9_tiny_halo"),
]

# ---------------------------------------------------------------------------
# Device source. Device code is adapted from frameflow/src/kernels.cu:
#   bgrToGrayscale          -> k_bgr_to_gray
#   gaussianBlurHorizontalShared -> k_horizontal_shared
#   fusedGrayHorizontal     -> k_fused_gray_horizontal   (B, existing)
#   fusedGrayHorizontalShared    -> k_fused_gray_horizontal_shared (C, new)
#   gaussianBlurVerticalShared   -> k_vertical_shared
#   sobelNaive              -> k_sobel_naive
# Only differences: `unsigned char` instead of `uint8_t`, extern "C" linkage,
# and `const float* weights` instead of __constant__ c_weights1d (all three
# variants receive the SAME weights buffer, so the comparison is fair).
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
__device__ __forceinline__ int reflect101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

__device__ __forceinline__ unsigned char to_u8(float v) {
    float r = rintf(v);
    if (r < 0.0f) r = 0.0f;
    if (r > 255.0f) r = 255.0f;
    return (unsigned char)r;
}

// A, stage 1: standalone grayscale.
extern "C" __global__ void k_bgr_to_gray(const unsigned char* bgr,
        unsigned char* gray, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int p = (y * w + x) * 3;
    float gf = 0.114f * (float)bgr[p] + 0.587f * (float)bgr[p+1]
             + 0.299f * (float)bgr[p+2];
    gray[y * w + x] = to_u8(gf);
}

// A, stage 2: existing horizontal shared Gaussian, uint8 in, float out.
extern "C" __global__ void k_horizontal_shared(const unsigned char* src,
        float* dst, const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tileW = blockDim.x + 2 * radius;
    int x0 = blockIdx.x * blockDim.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < h) {
        for (int i = threadIdx.x; i < tileW; i += blockDim.x) {
            int sx = reflect101(x0 - radius + i, w);
            tile[threadIdx.y * tileW + i] = (float)src[y * w + sx];
        }
    }
    __syncthreads();
    int x = x0 + threadIdx.x;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc += weights[k] * tile[threadIdx.y * tileW + threadIdx.x + k];
    dst[y * w + x] = acc;
}

// B: existing fused grayscale + horizontal blur, no shared memory.
extern "C" __global__ void k_fused_gray_horizontal(const unsigned char* bgr,
        unsigned char* gray_dst, float* dst, const float* weights,
        int ksize, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int radius = ksize / 2;
    int row = y * w;
    int cs = (row + x) * 3;
    float cg = 0.114f * (float)bgr[cs] + 0.587f * (float)bgr[cs+1]
             + 0.299f * (float)bgr[cs+2];
    gray_dst[row + x] = to_u8(cg);
    float acc = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int sx = reflect101(x + k, w);
        int s = (row + sx) * 3;
        float gf = 0.114f * (float)bgr[s] + 0.587f * (float)bgr[s+1]
                 + 0.299f * (float)bgr[s+2];
        float gv = (float)to_u8(gf);
        acc += weights[k + radius] * gv;
    }
    dst[row + x] = acc;
}

// C (new): fused grayscale + horizontal blur, grayscale loaded collaboratively
// into shared memory with a halo, then reduced from on-chip data.
extern "C" __global__ void k_fused_gray_horizontal_shared(
        const unsigned char* bgr, unsigned char* gray_dst, float* dst,
        const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tileW = blockDim.x + 2 * radius;
    int x0 = blockIdx.x * blockDim.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < h) {
        int row = y * w;
        for (int i = threadIdx.x; i < tileW; i += blockDim.x) {
            int sx = reflect101(x0 - radius + i, w);
            int s = (row + sx) * 3;
            float gf = 0.114f * (float)bgr[s] + 0.587f * (float)bgr[s+1]
                     + 0.299f * (float)bgr[s+2];
            tile[threadIdx.y * tileW + i] = (float)to_u8(gf);
        }
    }
    __syncthreads();
    int x = x0 + threadIdx.x;
    if (x >= w || y >= h) return;
    int base = threadIdx.y * tileW + threadIdx.x;
    gray_dst[y * w + x] = (unsigned char)tile[base + radius];
    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc += weights[k] * tile[base + k];
    dst[y * w + x] = acc;
}

// Common downstream: shared vertical Gaussian, float in, uint8 out.
extern "C" __global__ void k_vertical_shared(const float* src,
        unsigned char* dst, const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tileH = blockDim.y + 2 * radius;
    int y0 = blockIdx.y * blockDim.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < w) {
        for (int j = threadIdx.y; j < tileH; j += blockDim.y) {
            int sy = reflect101(y0 - radius + j, h);
            tile[j * blockDim.x + threadIdx.x] = src[sy * w + x];
        }
    }
    __syncthreads();
    int y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int k = 0; k < ksize; ++k)
        acc += weights[k] * tile[(threadIdx.y + k) * blockDim.x + threadIdx.x];
    dst[y * w + x] = to_u8(acc);
}

// Common downstream: naive Sobel (sqrt magnitude, saturating).
extern "C" __global__ void k_sobel_naive(const unsigned char* src,
        unsigned char* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float kx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    float ky[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
    float gx = 0.0f, gy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int sy = reflect101(y + dy, h);
        for (int dx = -1; dx <= 1; ++dx) {
            int sx = reflect101(x + dx, w);
            float v = (float)src[sy * w + sx];
            gx += kx[dy+1][dx+1] * v;
            gy += ky[dy+1][dx+1] * v;
        }
    }
    dst[y * w + x] = to_u8(sqrtf(gx * gx + gy * gy));
}
"""

# ---------------------------------------------------------------------------
# Compile the device source to PTX with NVRTC and load it via the driver.
# The driver JITs the PTX to the device's native architecture (sm_120 here).
# ---------------------------------------------------------------------------
def load_module():
    prog = cp.cuda.nvrtc.createProgram(CUDA_SRC, "abc_kernels", [], [])
    try:
        cp.cuda.nvrtc.compileProgram(prog, ["-arch=compute_89"])
        ptx = cp.cuda.nvrtc.getPTX(prog)
    finally:
        cp.cuda.nvrtc.destroyProgram(prog)
    mod = cp.cuda.function.Module()
    mod.load(ptx)
    names = ["k_bgr_to_gray", "k_horizontal_shared", "k_fused_gray_horizontal",
             "k_fused_gray_horizontal_shared", "k_vertical_shared", "k_sobel_naive"]
    return {n: mod.get_function(n) for n in names}, len(ptx)


def gaussian_1d(ksize, sigma):
    """Same formula/normalisation as frameflow::gaussian_kernel_1d."""
    w = np.empty(ksize, dtype=np.float32)
    centre = (ksize - 1) * 0.5
    scale = -0.5 / (sigma * sigma)
    total = 0.0
    for i in range(ksize):
        t = np.exp(scale * (i - centre) ** 2)
        w[i] = t
        total += t
    return (w / total).astype(np.float32)


def make_frame(w, h, idx):
    rng = np.random.default_rng(20261221 + idx * 7919)
    f = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    cols = np.arange(w) % 64
    rows = np.arange(h) % 64
    f[:, cols < 21] = (255, 0, 0)          # pure blue
    f[:, (cols >= 21) & (cols < 42)] = (0, 255, 0)   # pure green
    f[:, cols >= 42] = (0, 0, 255)         # pure red
    band = (rows >= 28) & (rows <= 35)     # rounding canary 127/128
    if band.any():
        pat = (((np.arange(w)[None, :] + np.arange(h)[:, None] + idx) % 2) + 127).astype(np.uint8)
        f[band] = np.repeat(pat[band][:, :, None], 3, axis=2)
    if w <= 16 and h <= 16:
        combos = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [127, 128, 129]],
                          dtype=np.uint8)
        sel = (np.arange(w)[None, :] + np.arange(h)[:, None] + idx) % 4
        f[:] = combos[sel]
    return np.ascontiguousarray(f)


class Resources:
    """Preallocated device buffers for one resolution; reused everywhere."""

    def __init__(self, w, h, weights):
        self.w, self.h = w, h
        n = w * h
        self.d_bgr = cp.empty((h, w, 3), dtype=cp.uint8)
        self.d_gray = cp.empty(n, dtype=cp.uint8)
        self.d_blur = cp.empty(n, dtype=cp.uint8)
        self.d_edges = cp.empty(n, dtype=cp.uint8)
        self.d_tmp = cp.empty(n, dtype=cp.float32)
        self.h_edges = np.empty(n, dtype=np.uint8)
        self.weights = cp.asarray(weights)
        self.grid = ((w + BLOCK_X - 1) // BLOCK_X, (h + BLOCK_Y - 1) // BLOCK_Y)
        self.block = (BLOCK_X, BLOCK_Y)
        radius = KSIZE // 2
        self.shared_h = BLOCK_Y * (BLOCK_X + 2 * radius) * 4
        self.shared_v = (BLOCK_Y + 2 * radius) * BLOCK_X * 4
        self.events = [cp.cuda.Event() for _ in range(6)]
        self.stream = cp.cuda.Stream()
        self.in_bytes = n * 3
        self.out_bytes = n

    def run(self, variant, frame, funcs):
        s = self.stream
        e = self.events
        t0 = time.perf_counter()
        e[0].record(s)
        cp.cuda.runtime.memcpyAsync(self.d_bgr.data.ptr, frame.ctypes.data,
                                    self.in_bytes, 1, s.ptr)  # HostToDevice
        e[1].record(s)

        if variant == "A":
            funcs["k_bgr_to_gray"](self.grid, self.block,
                                   (self.d_bgr, self.d_gray, self.w, self.h), stream=s)
            funcs["k_horizontal_shared"](self.grid, self.block,
                (self.d_gray, self.d_tmp, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_h, stream=s)
        elif variant == "B":
            funcs["k_fused_gray_horizontal"](self.grid, self.block,
                (self.d_bgr, self.d_gray, self.d_tmp, self.weights, KSIZE, self.w, self.h),
                stream=s)
        elif variant == "C":
            funcs["k_fused_gray_horizontal_shared"](self.grid, self.block,
                (self.d_bgr, self.d_gray, self.d_tmp, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_h, stream=s)
        e[2].record(s)

        funcs["k_vertical_shared"](self.grid, self.block,
            (self.d_tmp, self.d_blur, self.weights, KSIZE, self.w, self.h),
            shared_mem=self.shared_v, stream=s)
        e[3].record(s)
        funcs["k_sobel_naive"](self.grid, self.block,
                               (self.d_blur, self.d_edges, self.w, self.h), stream=s)
        e[4].record(s)

        cp.cuda.runtime.memcpyAsync(self.h_edges.ctypes.data, self.d_edges.data.ptr,
                                    self.out_bytes, 2, s.ptr)  # DeviceToHost
        e[5].record(s)
        s.synchronize()
        t1 = time.perf_counter()

        return {
            "stage1_event_ms": cp.cuda.get_elapsed_time(e[1], e[2]),
            "kernel_event_ms": cp.cuda.get_elapsed_time(e[1], e[4]),
            "full_event_ms": cp.cuda.get_elapsed_time(e[0], e[5]),
            "full_wall_ms": (t1 - t0) * 1000.0,
        }

    def download(self):
        return (cp.asnumpy(self.d_gray), cp.asnumpy(self.d_tmp),
                cp.asnumpy(self.d_blur), cp.asnumpy(self.d_edges))


# ---------------------------------------------------------------------------
# Host reference from the mathematical definition (float32 to match kernels).
# ---------------------------------------------------------------------------
def h_reflect(i, n):
    if n == 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i


def host_reference(frame, w, h, weights):
    r = KSIZE // 2
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    rr = frame[:, :, 2].astype(np.float32)
    gray = np.rint(0.114 * b + 0.587 * g + 0.299 * rr).clip(0, 255).astype(np.uint8)

    ix = np.array([[h_reflect(x + k, w) for x in range(w)] for k in range(-r, r + 1)])
    iy = np.array([[h_reflect(y + k, h) for y in range(h)] for k in range(-r, r + 1)])
    tmp = np.zeros((h, w), dtype=np.float32)
    for k in range(KSIZE):
        tmp += np.float32(weights[k]) * np.take(gray, ix[k], axis=1)
    blur = np.zeros((h, w), dtype=np.float32)
    for k in range(KSIZE):
        blur += np.float32(weights[k]) * np.take(tmp, iy[k], axis=0)
    blur_u8 = np.rint(blur).clip(0, 255).astype(np.uint8)

    bx = np.array([[h_reflect(x + k, w) for x in range(w)] for k in range(-1, 2)])
    by = np.array([[h_reflect(y + k, h) for y in range(h)] for k in range(-1, 2)])
    kxs = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    kys = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    fu = blur_u8.astype(np.float32)
    gx = np.zeros((h, w), dtype=np.float32)
    gy = np.zeros((h, w), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            v = np.take(np.take(fu, by[dy], axis=0), bx[dx], axis=1)
            gx += kxs[dy, dx] * v
            gy += kys[dy, dx] * v
    edges = np.rint(np.sqrt(gx * gx + gy * gy)).clip(0, 255).astype(np.uint8)
    return {"gray": gray, "horizontal_float": tmp, "blur": blur_u8, "edge": edges}


def diff(a, b):
    a = np.asarray(a).astype(np.float64).ravel()
    b = np.asarray(b).astype(np.float64).ravel()
    d = np.abs(a - b)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "mismatch": int(np.count_nonzero(a != b)),
        "compared": int(a.size),
    }


def median_of(times, key):
    return statistics.median([t[key] for t in times])


def times_json(times):
    return {
        "stage1_event_ms": median_of(times, "stage1_event_ms"),
        "kernel_event_ms": median_of(times, "kernel_event_ms"),
        "full_event_ms": median_of(times, "full_event_ms"),
        "full_wall_ms": median_of(times, "full_wall_ms"),
        "samples": times,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/abc_experiment")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "rounds"), exist_ok=True)

    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = prop["name"].decode() if isinstance(prop["name"], bytes) else str(prop["name"])
    cc = f"{prop['major']}.{prop['minor']}"
    runtime = cp.cuda.runtime.runtimeGetVersion()
    driver = cp.cuda.runtime.driverGetVersion()
    nvrtc_ver = cp.cuda.nvrtc.getVersion()

    funcs, ptx_len = load_module()
    weights = gaussian_1d(KSIZE, SIGMA)

    print(f"GPU: {gpu_name} | CC {cc} | driver {driver} | runtime {runtime} "
          f"| NVRTC {nvrtc_ver[0]}.{nvrtc_ver[1]} | PTX {ptx_len} bytes")

    # ---- Correctness -------------------------------------------------------
    cases = []
    all_exact = True
    for w, h, label in CHECK_RES:
        res = Resources(w, h, weights)
        frame = make_frame(w, h, 7)
        ref = host_reference(frame, w, h, weights)
        got = {}
        for v in ("A", "B", "C"):
            res.run(v, frame, funcs)
            got[v] = dict(zip(("gray", "horizontal_float", "blur", "edge"), res.download()))
        case = {"resolution": label, "width": w, "height": h}
        exact = True
        for lhs, rhs, key in (("B", "A", "B_vs_A"), ("C", "A", "C_vs_A")):
            case[key] = {name: diff(got[lhs][name], got[rhs][name]) for name in got[lhs]}
            for name in got[lhs]:
                if case[key][name]["mismatch"]:
                    exact = False
        for v in ("A", "B", "C"):
            case[f"{v}_vs_cpu_ref"] = {name: diff(got[v][name], ref[name]) for name in got[v]}
        case["abc_bit_exact"] = exact
        all_exact = all_exact and exact
        cases.append(case)
        print(f"correctness {label:<16} A/B/C bit-exact: {'YES' if exact else 'NO'}")

    with open(os.path.join(args.out, "correctness.json"), "w", encoding="utf-8") as f:
        json.dump({"ksize": KSIZE, "sigma": SIGMA, "block": [BLOCK_X, BLOCK_Y],
                   "cases": cases, "all_abc_bit_exact": all_exact}, f, indent=2, ensure_ascii=False)

    # ---- Performance: 5 rotating rounds -----------------------------------
    orders = [("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B"),
              ("A", "B", "C"), ("B", "C", "A")]
    for ri, order in enumerate(orders):
        per_round = {"round": ri + 1, "order": list(order),
                     "warmup_iterations": WARMUP, "frames_per_variant": FRAMES_PER_VARIANT,
                     "block": [BLOCK_X, BLOCK_Y], "ksize": KSIZE, "sigma": SIGMA,
                     "timing_note": (
                         "stage1_event_ms: H2D-done -> first-stage-done; "
                         "kernel_event_ms: H2D-done -> Sobel-done (all 3 kernels); "
                         "full_event_ms: before H2D -> after D2H incl. stream sync; "
                         "full_wall_ms: host wall clock over the same region. "
                         "NO video decode/encode included."),
                     "results": {}}
        for w, h, label in BENCH_RES:
            res = Resources(w, h, weights)
            frames = [make_frame(w, h, i) for i in range(FRAMES_PER_VARIANT)]
            for v in ("A", "B", "C"):
                for _ in range(WARMUP):
                    res.run(v, frames[0], funcs)
            samples = {v: [] for v in ("A", "B", "C")}
            for v in order:
                for fr in frames:
                    samples[v].append(res.run(v, fr, funcs))
            per_round["results"][label] = {v: times_json(samples[v]) for v in ("A", "B", "C")}
            parts = []
            for v in ("A", "B", "C"):
                t = times_json(samples[v])
                parts.append(f"{v}(s1 {t['stage1_event_ms']:.4f} k {t['kernel_event_ms']:.4f} "
                             f"full {t['full_event_ms']:.4f} wall {t['full_wall_ms']:.4f} ms)")
            print(f"round {ri+1} {label:<10} " + " ".join(parts))
        with open(os.path.join(args.out, "rounds", f"round_{ri+1:02d}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(per_round, f, indent=2, ensure_ascii=False)

    summary = {
        "environment": {
            "gpu": gpu_name,
            "compute_capability": cc,
            "driver": driver,
            "cuda_runtime": runtime,
            "nvrtc_version": f"{nvrtc_ver[0]}.{nvrtc_ver[1]}",
            "compilation": (
                "NVRTC (in-process) -> PTX compute_89 -> CUDA driver JIT to native "
                "sm_120. nvcc/CMake build is blocked by the sandbox's reg.exe ban; "
                "kernel device code is reused from frameflow/src/kernels.cu."),
            "note": "All numbers are real CUDA-event / host-wall measurements on this machine.",
        },
        "parameters": {"block": [BLOCK_X, BLOCK_Y], "ksize": KSIZE, "sigma": SIGMA,
                       "rounds": ROUNDS, "frames_per_variant": FRAMES_PER_VARIANT,
                       "warmup": WARMUP},
        "correctness_all_abc_bit_exact": all_exact,
        "cache_note": (
            "4 or more deterministic BGR frames are generated once and held in host "
            "memory for every configuration; they are not regenerated inside timed "
            "regions. At 4K each frame is ~24.9 MB, far larger than GPU caches, so a "
            "single resident frame cannot be reused from cache; still, this is a "
            "buffer-resident microbenchmark, not a video-decode pipeline."),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nWrote experiment outputs to {args.out}")
    print(f"all A/B/C bit-exact: {all_exact}")


if __name__ == "__main__":
    main()
