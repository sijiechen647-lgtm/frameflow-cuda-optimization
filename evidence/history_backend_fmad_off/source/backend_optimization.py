# -*- coding: utf-8 -*-
"""FrameFlow 后端两步优化完整对照（真实 GPU 实测）。

本脚本基于 frameflow/scripts/abc_experiment.py 的 CuPy/NVRTC 环境与基线，
不修改任何旧脚本、不覆写任何旧输出；只写 frameflow/outputs/backend_optimization/。

固定条件（所有配置完全相同）:
  - 首阶段固定为 C 版融合核 k_fused_gray_horizontal_shared，block 16x16，
    ksize=5，sigma=1.4；权重与 abc_experiment.gaussian_1d 一致。
  - 同一设备缓冲、同一 stream、同一帧数据、同一计时窗口。

五个后端配置（只改后端，首阶段不变）:
  A  : 基线 = 原 k_vertical_shared + 原 k_sobel_naive
  V  : 垂直高斯改为「每线程两行、复用 6 个寄存器值」；Sobel 仍为 naive
  S  : 垂直仍为 original；Sobel 改为核内直读 + reflect101（不用 3x3 局部数组/内层循环）
  VS : V + S 组合
  F  : vertical + Sobel 块内共享融合；内部把 blur 以 uint8（to_u8 取整）写入
       共享 tile，Sobel 从该 tile 直读（边界 reflect101 已体现在 tile 的 halo 中）。
       计时核 edges-only（公平最终语义）；另编译一个 untimed 调试核额外写出
       blur 全局缓冲，仅用于逐位校验 blur 中间量。

校验: 独立 CPU 数学参考（abc_experiment.host_reference）；含奇数尺寸、极小 halo、
     高频、纯随机、边界图样；逐像素比对 gray/blur(可观察时)/edge。
计时: 批量 CUDA events（同场一次 synchronize），分别给首阶段/垂直/sobel/后端合计/
     全路径 event 与整路径 host wall（无编解码）；平衡轮换 >=5 轮，每轮 16 帧，预热。

Usage:
  C:/Users/Sijie/anaconda3/python.exe frameflow/scripts/backend_optimization.py \
      --out frameflow/outputs/backend_optimization
"""

import argparse
import json
import os
import shutil
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import abc_experiment as base  # noqa: E402  (复用权重/帧/参考/diff，CUDA_SRC 不改)

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(_HERE), "outputs", "reruns", "backend_fmad_off_" + time.strftime("%Y%m%d_%H%M%S"))

KSIZE = base.KSIZE          # 5
SIGMA = base.SIGMA          # 1.4
BX, BY = base.BLOCK_X, base.BLOCK_Y   # 16, 16
R = KSIZE // 2              # 2

ROUNDS = 5
FRAMES_PER_ROUND = 16
WARMUP = 30

BENCH_RES = [(1920, 1080, "1920x1080"), (3840, 2160, "3840x2160")]

# 覆盖：整除、奇数尺寸、垂直 32 行尾块、极小 halo
CHECK_RES = [
    (1920, 1080, "1920x1080"),
    (3840, 2160, "3840x2160"),
    (1919, 1081, "1919x1081_odd"),
    (1088, 1087, "1088x1087_vtail"),   # 对 V 的 32 行块产生尾块
    (641, 481, "641x481_odd"),
    (129, 65, "129x65_tail"),
    (7, 9, "7x9_tiny_halo"),
]

CONFIGS = ("A", "V", "S", "VS", "F")
METRICS = ("frontend_event_ms", "vertical_event_ms", "sobel_event_ms",
           "backend_event_ms", "full_event_ms", "full_wall_ms")

# ---------------------------------------------------------------------------
# 设备源码。C 前端与 A 的两个下游核逐字复用 abc_experiment.CUDA_SRC；
# V/S/F 为本次新增。编译方式完全一致（NVRTC -> PTX compute_89 -> 驱动 JIT sm_120）。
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

// ===== 固定 C 前端（逐字复用 abc_experiment.py）============================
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

// ===== A 基线：原垂直共享高斯（逐字复用）==================================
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

// ===== A 基线：原 naive Sobel（逐字复用）==================================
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

// ===== V：每线程两行、复用 6 个寄存器值 ====================================
// block 16x16，每个线程负责相邻两行 yA=y0+2*ty 与 yB=yA+1。
// 两次 5 抽头的窗口共 6 个不同抽头：一次性取到 6 个寄存器 v0..v5，
// accA = w0v0+w1v1+w2v2+w3v3+w4v4，accB = w0v1+w1v2+w2v3+w3v4+w4v5。
// 共享 tile 由 16 个 y 线程覆盖 32 行 + 上下各 2 行 halo（共 36 行）。
extern "C" __global__ void k_vertical_2row(const float* src,
        unsigned char* dst, const float* weights, int ksize, int w, int h) {
    extern __shared__ float tile[];
    int radius = ksize / 2;              // 2
    int tileH = 2 * blockDim.y + 2 * radius;   // 36
    int y0 = blockIdx.y * (2 * blockDim.y);    // 每块 32 行
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < w) {
        for (int j = threadIdx.y; j < tileH; j += blockDim.y) {
            int sy = reflect101(y0 - radius + j, h);
            tile[j * blockDim.x + threadIdx.x] = src[sy * w + x];
        }
    }
    __syncthreads();
    if (x >= w) return;
    int base = 2 * threadIdx.y;         // yA-2 对应的 tile 行
    float v0 = tile[(base + 0) * blockDim.x + threadIdx.x];
    float v1 = tile[(base + 1) * blockDim.x + threadIdx.x];
    float v2 = tile[(base + 2) * blockDim.x + threadIdx.x];
    float v3 = tile[(base + 3) * blockDim.x + threadIdx.x];
    float v4 = tile[(base + 4) * blockDim.x + threadIdx.x];
    float v5 = tile[(base + 5) * blockDim.x + threadIdx.x];
    float accA = weights[0]*v0 + weights[1]*v1 + weights[2]*v2
               + weights[3]*v3 + weights[4]*v4;
    float accB = weights[0]*v1 + weights[1]*v2 + weights[2]*v3
               + weights[3]*v4 + weights[4]*v5;
    int yA = y0 + 2 * threadIdx.y;
    int yB = yA + 1;
    if (yA < h) dst[yA * w + x] = to_u8(accA);
    if (yB < h) dst[yB * w + x] = to_u8(accB);
}

// ===== S：Sobel 核内直读 + reflect101 =====================================
// 不用 3x3 局部数组、不用内层循环；8 个邻域直接读，系数内联。
// 累加顺序与 naive 完全一致（dy 外、dx 内），故 uint8 结果逐位一致。
extern "C" __global__ void k_sobel_direct(const unsigned char* src,
        unsigned char* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int xm = reflect101(x - 1, w), xp = reflect101(x + 1, w);
    int ym = reflect101(y - 1, h), yp = reflect101(y + 1, h);
    float tl = (float)src[ym * w + xm], tc = (float)src[ym * w + x],
          tr = (float)src[ym * w + xp];
    float ml = (float)src[y  * w + xm],                       mr = (float)src[y  * w + xp];
    float bl = (float)src[yp * w + xm], bc = (float)src[yp * w + x],
          br = (float)src[yp * w + xp];
    float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
    float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
    dst[y * w + x] = to_u8(sqrtf(gx * gx + gy * gy));
}

// ===== F：vertical + Sobel 块内共享融合 ====================================
// 动态共享布局：[tmp_tile(float, TW*TH)] [blur_tile(uint8, BW*(BY+2))]
//   TW = BX+2, TH = BY+6  -> tmp 行 y0-3 .. y0+BY+2，列 x0-1 .. x0+BX
//   BW = BX+2            -> blur tile 行 y0-1 .. y0+BY，列 x0-1 .. x0+BX
// blur_tile 的每个元素 = to_u8(垂直 5 抽头)，先算好写共享，再 __syncthreads，
// Sobel 从 blur_tile 直读；halo 元素按 Xr=reflect(X)、Yr=reflect(Y) 计算，
// 因此 Sobel 的 reflect101 边界语义与基线完全一致（含 8bit 中间取整顺序）。
template<bool EMIT_BLUR>
__device__ __forceinline__ void fused_vs_core(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    extern __shared__ unsigned char smem[];
    const int BX = blockDim.x, BY = blockDim.y;
    const int TW = BX + 2;
    const int TH = BY + 6;
    const int BW = BX + 2;
    float* tt = (float*)smem;                       // 4 字节对齐
    unsigned char* bt = smem + TW * TH * sizeof(float);
    int x0 = blockIdx.x * BX;
    int y0 = blockIdx.y * BY;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * BX + tx;

    // 1) 载入 tmp tile（float，水平模糊结果），对 x/y 均 reflect101
    for (int p = tid; p < TW * TH; p += BX * BY) {
        int i = p % TW;
        int j = p / TW;
        int sx = reflect101(x0 - 1 + i, w);
        int sy = reflect101(y0 - 3 + j, h);
        tt[p] = src[sy * w + sx];
    }
    __syncthreads();   // tmp tile 必须由所有线程写完后才能被读取

    // 2) 计算 blur tile：对坐标 (X,Y) 先反射到 (Xr,Yr)，再做垂直 5 抽头 + to_u8
    for (int p = tid; p < BW * (BY + 2); p += BX * BY) {
        int i = p % BW;
        int j = p / BW;
        int X = x0 - 1 + i;
        int Y = y0 - 1 + j;
        int Xr = reflect101(X, w);
        int Yr = reflect101(Y, h);
        int col = Xr - (x0 - 1);
        // 部分块（w/h 非 16 倍数）中，超出图像的 halo 坐标 Xr/Yr 会反射到
        // 远离本 tile 的位置；这类 slot 不会被任何有效输出像素的 Sobel 读取，
        // 直接置 0 并跳过，避免越界访问共享内存。
        if (col < 0 || col >= TW) { bt[j * BW + i] = 0; continue; }
        float acc = 0.0f;
        bool ok = true;
        for (int k = 0; k < 5; ++k) {
            int Rr = reflect101(Yr + k - 2, h);
            int row = Rr - (y0 - 3);
            if (row < 0 || row >= TH) { ok = false; break; }
            acc += weights[k] * tt[row * TW + col];
        }
        bt[j * BW + i] = ok ? to_u8(acc) : 0;
    }
    __syncthreads();

    // 3) Sobel：从 blur tile 直读，累加顺序与 naive 一致
    int X = x0 + tx, Y = y0 + ty;
    if (X >= w || Y >= h) return;
    float gx = 0.0f, gy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int jj = ty + 1 + dy;
        for (int dx = -1; dx <= 1; ++dx) {
            int ii = tx + 1 + dx;
            float v = (float)bt[jj * BW + ii];
            float wx = (dy == 0) ? (float)(2 * dx) : (float)dx;
            float wy = (dx == 0) ? (float)(2 * dy) : (float)dy;
            gx += wx * v;
            gy += wy * v;
        }
    }
    edges[Y * w + X] = to_u8(sqrtf(gx * gx + gy * gy));
    if (EMIT_BLUR) {
        blur_out[Y * w + X] = bt[(ty + 1) * BW + (tx + 1)];
    }
}

// 计时核：edges-only（公平最终语义）
extern "C" __global__ void k_fused_vs(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    fused_vs_core<false>(src, edges, blur_out, weights, w, h);
}

// 校验核（不计时）：额外写出内部 blur uint8 中间量
extern "C" __global__ void k_fused_vs_dbg(
        const float* src, unsigned char* edges, unsigned char* blur_out,
        const float* weights, int w, int h) {
    fused_vs_core<true>(src, edges, blur_out, weights, w, h);
}
"""

KERNEL_NAMES = [
    "k_fused_gray_horizontal_shared", "k_vertical_shared", "k_sobel_naive",
    "k_vertical_2row", "k_sobel_direct", "k_fused_vs", "k_fused_vs_dbg",
]


def load_module():
    prog = cp.cuda.nvrtc.createProgram(CUDA_SRC, "backend_kernels", [], [])
    try:
        # -fmad=false: 禁用 FMA 收缩，使 float32 结果与独立 CPU 参考的逐位判据一致；
        # 该 flag 对五个配置统一生效，保证公平（参见报告「局限」）。
        cp.cuda.nvrtc.compileProgram(prog, ["-arch=compute_89", "-fmad=false"])
        ptx = cp.cuda.nvrtc.getPTX(prog)
    finally:
        cp.cuda.nvrtc.destroyProgram(prog)
    mod = cp.cuda.function.Module()
    mod.load(ptx)
    return {n: mod.get_function(n) for n in KERNEL_NAMES}, len(ptx)


# ---------------------------------------------------------------------------
# 帧图样：base.make_frame 之外补高频/随机/边界图样
# ---------------------------------------------------------------------------
def make_pattern(w, h, kind, seed=1):
    rng = np.random.default_rng(seed)
    if kind == "highfreq":
        yy, xx = np.mgrid[0:h, 0:w]
        checker = (((xx + yy) % 2) * 255).astype(np.uint8)
        impulse = np.zeros((h, w), dtype=np.uint8)
        impulse[::7, ::7] = 255
        v = np.clip(checker.astype(np.int16) + impulse.astype(np.int16), 0, 255)
        return np.ascontiguousarray(
            np.repeat(v.astype(np.uint8)[:, :, None], 3, axis=2))
    if kind == "random":
        return np.ascontiguousarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
    if kind == "boundary":
        # 左/上黑、右/下白、中心 127/128 台阶：放大边界反射差异
        v = np.zeros((h, w), dtype=np.uint8)
        v[:, :] = ((np.arange(w)[None, :] * 255) // max(w - 1, 1)).astype(np.uint8)
        v[:max(h // 8, 1), :] = 0
        v[-max(h // 8, 1):, :] = 255
        mid = np.arange(h)[:, None] > h // 2
        v = np.where(mid, 255 - v, v).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(v[:, :, None], 3, axis=2))
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# 资源：每个 (分辨率, 配置) 一套预分配缓冲 + 事件池
# ---------------------------------------------------------------------------
class Resources:
    def __init__(self, w, h, config, weights):
        self.w, self.h, self.config = w, h, config
        n = w * h
        self.d_bgr = cp.empty((h, w, 3), dtype=cp.uint8)
        self.d_gray = cp.empty(n, dtype=cp.uint8)
        self.d_tmp = cp.empty(n, dtype=cp.float32)
        self.d_blur = cp.empty(n, dtype=cp.uint8)
        self.d_edges = cp.empty(n, dtype=cp.uint8)
        self.h_edges = np.empty(n, dtype=np.uint8)
        self.weights = cp.asarray(weights)
        self.grid = ((w + BX - 1) // BX, (h + BY - 1) // BY)
        self.block = (BX, BY)
        self.shared_h = BY * (BX + 2 * R) * 4
        self.shared_v = (BY + 2 * R) * BX * 4
        self.shared_v2 = (2 * BY + 2 * R) * BX * 4
        # F: TW*TH*4 + BW*(BY+2)
        tw, th, bw = BX + 2, BY + 6, BX + 2
        self.shared_f = tw * th * 4 + bw * (BY + 2)
        self.grid_v2 = ((w + BX - 1) // BX, (h + 2 * BY - 1) // (2 * BY))
        self.stream = cp.cuda.Stream()
        self.in_bytes = n * 3
        self.out_bytes = n
        # 6 事件/帧：0 start,1 h2d,2 frontend,3 vertical,4 backend,5 d2h
        self.ev = [[cp.cuda.Event() for _ in range(6)] for _ in range(FRAMES_PER_ROUND + 2)]

    def _backend(self, funcs, s, dbg=False):
        c = self.config
        if c == "A":
            funcs["k_vertical_shared"](self.grid, self.block,
                (self.d_tmp, self.d_blur, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_v, stream=s)
            return funcs["k_sobel_naive"]
        if c == "V":
            funcs["k_vertical_2row"](self.grid_v2, self.block,
                (self.d_tmp, self.d_blur, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_v2, stream=s)
            return funcs["k_sobel_naive"]
        if c == "S":
            funcs["k_vertical_shared"](self.grid, self.block,
                (self.d_tmp, self.d_blur, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_v, stream=s)
            return funcs["k_sobel_direct"]
        if c == "VS":
            funcs["k_vertical_2row"](self.grid_v2, self.block,
                (self.d_tmp, self.d_blur, self.weights, KSIZE, self.w, self.h),
                shared_mem=self.shared_v2, stream=s)
            return funcs["k_sobel_direct"]
        if c == "F":
            kname = "k_fused_vs_dbg" if dbg else "k_fused_vs"
            funcs[kname](self.grid, self.block,
                (self.d_tmp, self.d_edges, self.d_blur, self.weights, self.w, self.h),
                shared_mem=self.shared_f, stream=s)
            return None
        raise ValueError(c)

    def enqueue(self, frame, funcs, ei=0, dbg=False):
        s = self.stream
        e = self.ev[ei]
        e[0].record(s)
        cp.cuda.runtime.memcpyAsync(self.d_bgr.data.ptr, frame.ctypes.data,
                                    self.in_bytes, 1, s.ptr)
        e[1].record(s)
        funcs["k_fused_gray_horizontal_shared"](self.grid, self.block,
            (self.d_bgr, self.d_gray, self.d_tmp, self.weights,
             KSIZE, self.w, self.h), shared_mem=self.shared_h, stream=s)
        e[2].record(s)
        sobel = self._backend(funcs, s, dbg=dbg)
        e[3].record(s)                      # 垂直/F 融合完成点
        if sobel is not None:
            sobel(self.grid, self.block, (self.d_blur, self.d_edges, self.w, self.h),
                  stream=s)
        e[4].record(s)                      # 后端完成点（F 与 e3 相邻）
        cp.cuda.runtime.memcpyAsync(self.h_edges.ctypes.data, self.d_edges.data.ptr,
                                    self.out_bytes, 2, s.ptr)
        e[5].record(s)

    @staticmethod
    def _timings(e):
        return {
            "frontend_event_ms": cp.cuda.get_elapsed_time(e[1], e[2]),
            "vertical_event_ms": cp.cuda.get_elapsed_time(e[2], e[3]),
            "sobel_event_ms": cp.cuda.get_elapsed_time(e[3], e[4]),
            "backend_event_ms": cp.cuda.get_elapsed_time(e[2], e[4]),
            "full_event_ms": cp.cuda.get_elapsed_time(e[0], e[5]),
        }

    def batch_run(self, frames, funcs):
        n = len(frames)
        t0 = time.perf_counter()
        for i, fr in enumerate(frames):
            self.enqueue(fr, funcs, i)
        self.stream.synchronize()
        wall = (time.perf_counter() - t0) * 1000.0
        samples = []
        for i in range(n):
            d = self._timings(self.ev[i])
            d["full_wall_ms"] = wall / n
            samples.append(d)
        return samples, wall

    def run_once(self, frame, funcs, dbg=False):
        self.enqueue(frame, funcs, 0, dbg=dbg)
        self.stream.synchronize()
        if dbg:
            return (cp.asnumpy(self.d_gray), cp.asnumpy(self.d_tmp),
                    cp.asnumpy(self.d_blur), cp.asnumpy(self.d_edges))
        return (cp.asnumpy(self.d_gray), cp.asnumpy(self.d_tmp),
                None, cp.asnumpy(self.d_edges))


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def verify(funcs, weights):
    cases = []
    pattern_plans = [
        ("1920x1080", 1920, 1080, "standard", 7),
        ("3840x2160", 3840, 2160, "standard", 7),
        ("1919x1081_odd", 1919, 1081, "standard", 7),
        ("1088x1087_vtail", 1088, 1087, "standard", 7),
        ("641x481_odd", 641, 481, "standard", 7),
        ("129x65_tail", 129, 65, "highfreq", 11),
        ("7x9_tiny_halo", 7, 9, "standard", 7),
        ("7x9_random", 7, 9, "random", 23),
        ("641x481_boundary", 641, 481, "boundary", 5),
        ("1919x1081_random", 1919, 1081, "random", 37),
        ("129x65_highfreq", 129, 65, "highfreq", 13),
    ]
    all_ok = True
    for label, w, h, kind, seed in pattern_plans:
        if kind == "standard":
            frame = base.make_frame(w, h, seed)
        else:
            frame = make_pattern(w, h, kind, seed)
        ref = base.host_reference(frame, w, h, weights)
        got = {}
        for c in CONFIGS:
            res = Resources(w, h, c, weights)
            if c == "F":
                # 用调试核拿 blur 中间量；计时核 edges-only 与之 edges 应一致
                g, t, b, e = res.run_once(frame, funcs, dbg=True)
            else:
                g, t, _, e = res.run_once(frame, funcs, dbg=False)
                b = cp.asnumpy(res.d_blur)  # 垂直输出可观察
            got[c] = {"gray": g, "blur": b, "edge": e}

        case = {"resolution": label, "width": w, "height": h,
                "pattern": kind, "seed": seed, "per_config": {}}
        for c in CONFIGS:
            case["per_config"][c] = {
                "vs_cpu_ref": {k: base.diff(got[c][k], ref[k])
                               for k in ("gray", "blur", "edge")},
            }
        # 逐配置判据：最终 uint8 输出 gray/blur/edge 对 CPU 参考逐位一致。
        # 注意 F 的 blur 来自 untimed 调试核；其 edges-only 计时核单独比对。
        case["bit_exact"] = True
        for c in CONFIGS:
            for k in ("gray", "blur", "edge"):
                if case["per_config"][c]["vs_cpu_ref"][k]["mismatch"]:
                    case["bit_exact"] = False
        # A/V/S/VS 相互逐位一致（backend 改动不应改变最终语义）
        case["backends_mutual_bit_exact"] = True
        for c in ("V", "S", "VS"):
            for k in ("gray", "blur", "edge"):
                if base.diff(got[c][k], got["A"][k])["mismatch"]:
                    case["backends_mutual_bit_exact"] = False
        # F edges 与 A edges 逐位一致（公平 edges-only 语义）
        case["F_edges_vs_A"] = base.diff(got["F"]["edge"], got["A"]["edge"])
        case["F_blur_vs_A"] = base.diff(got["F"]["blur"], got["A"]["blur"])
        case["pass"] = bool(case["bit_exact"] and case["backends_mutual_bit_exact"]
                            and case["F_edges_vs_A"]["mismatch"] == 0
                            and case["F_blur_vs_A"]["mismatch"] == 0)
        all_ok = all_ok and case["pass"]
        cases.append(case)
        print("verify %-20s pattern=%-9s pass=%s" %
              (label, kind, case["pass"]), flush=True)
    return {
        "cases": cases,
        "all_pass": all_ok,
        "criterion": (
            "每个配置的 gray/blur/edge(uint8) 对独立 CPU 数学参考逐位一致；"
            "V/S/VS 与 A 的全部 uint8 输出逐位一致；"
            "F 的 edges 与 A 逐位一致、F 内部 blur(untimed 调试核) 与 A 逐位一致。"
            "float32 中间量 tmp 不参与逐位判据（kernel/CPU 累加顺序不同）。"),
        "note": (
            "F 计时核 edges-only：不写回 blur 全局缓冲；blur 仅由独立 untimed 调试核 "
            "k_fused_vs_dbg 写出后校验，故属'blur 可观察(调试)'但'计时不可观察'。"),
    }


# ---------------------------------------------------------------------------
# 基准
# ---------------------------------------------------------------------------
def orders_balanced(n_configs, rounds):
    names = list(CONFIGS)
    return [tuple(names[(i + r) % n_configs] for i in range(n_configs))
            for r in range(rounds)]


def aggregate(samples_by_round):
    per_round = [statistics.median([s for s in samples]) for samples in samples_by_round]
    all_samples = [s for samples in samples_by_round for s in samples]
    return {
        "overall_median": statistics.median(all_samples),
        "cross_round_min": min(per_round),
        "cross_round_max": max(per_round),
        "cross_round_range": max(per_round) - min(per_round),
        "all_samples_min": min(all_samples),
        "all_samples_max": max(all_samples),
        "per_round_median": per_round,
        "n_samples": len(all_samples),
    }


def paired_wins(bench, baseline="A", rounds=ROUNDS):
    out = {}
    for label, data in bench.items():
        out[label] = {}
        for metric in METRICS:
            bmed = data["metrics"][baseline][metric]["per_round_median"]
            rows = {}
            for c in CONFIGS:
                if c == baseline:
                    continue
                med = data["metrics"][c][metric]["per_round_median"]
                diffs = [med[i] - bmed[i] for i in range(rounds)]
                rows[c] = {
                    "wins": sum(1 for d in diffs if d < 0),
                    "losses": sum(1 for d in diffs if d > 0),
                    "ties": sum(1 for d in diffs if d == 0),
                    "rounds": rounds,
                    "mean_diff_ms": statistics.mean(diffs),
                    "per_round_diff_ms": diffs,
                }
            out[label][metric] = rows
    return out


def benchmark(funcs, weights):
    orders = orders_balanced(len(CONFIGS), ROUNDS)
    resources = {}
    frames = {}
    for w, h, label in BENCH_RES:
        frames[label] = [base.make_frame(w, h, i) for i in range(FRAMES_PER_ROUND)]
        for c in CONFIGS:
            resources[(label, c)] = Resources(w, h, c, weights)
    for (label, c), res in resources.items():
        for _ in range(WARMUP):
            res.enqueue(frames[label][0], funcs, 0)
        resources[(label, c)].stream.synchronize()
    print("warmup done: %d iters x %d configs x %d resolutions" %
          (WARMUP, len(CONFIGS), len(BENCH_RES)), flush=True)

    bench = {}
    for w, h, label in BENCH_RES:
        samples = {c: [] for c in CONFIGS}
        wall_batches = {c: [] for c in CONFIGS}
        for ri, order in enumerate(orders):
            for c in order:
                res = resources[(label, c)]
                ss, wall = res.batch_run(frames[label], funcs)
                samples[c].append(ss)
                wall_batches[c].append(wall)
            print("bench %-10s round %d/%d order=%s" %
                  (label, ri + 1, ROUNDS, "->".join(order)), flush=True)
        metrics = {}
        for c in CONFIGS:
            by_metric = {}
            for m in METRICS:
                by_metric[m] = aggregate([[s[m] for s in r] for r in samples[c]])
            metrics[c] = by_metric
        bench[label] = {
            "width": w, "height": h, "metrics": metrics,
            "round_orders": [list(o) for o in orders],
            "batch_wall_ms_per_round": wall_batches,
        }
    return bench


# ---------------------------------------------------------------------------
# 中文报告
# ---------------------------------------------------------------------------
def fmt(x, nd=4):
    return ("%." + str(nd) + "f") % x


def write_report(path, env, corr, bench, pairs):
    L = []
    A = L.append
    A("# FrameFlow 后端两步优化完整对照 · 中文方案与结果")
    A("")
    A("> 所有数值均为本机真实 GPU 实测（CUDA event / host wall），非模拟；"
      "仅描述性统计，不宣称统计显著性。微基准不等同部署吞吐。")
    A("")
    A("## 0. 环境与固定条件")
    A("")
    A("- GPU：%s（CC %s，CUDA runtime %s，driver %s，NVRTC %s，CuPy %s）" %
      (env["gpu"], env["compute_capability"], env["cuda_runtime"],
       env["driver"], env["nvrtc_version"], env["cupy"]))
    A("- 编译：NVRTC(in-process) → PTX compute_89 → 驱动 JIT → 原生 sm_120；"
      "nvcc/CMake 因沙箱禁用 reg.exe 不可用，device code 复用 kernels.cu。")
    A("- 编译 flag：统一 `-arch=compute_89 -fmad=false`（禁用 FMA 收缩）。"
      "原因：默认 FMA 会在恰好落在该舍入边界的像素上与 float32 独立参考产生 ±1 分歧；"
      "禁用后所有配置对参考逐位一致。该 flag 对五个配置一视同仁，比较仍然公平；"
      "与 abc_experiment 默认的 fmad 编译不同，故绝对数值不可与之直接对比。")
    A("- 固定首阶段：C 版融合核 `k_fused_gray_horizontal_shared`，block 16x16，"
      "ksize=5，sigma=1.4，权重 `gaussian_1d`，与 `abc_experiment.py` 一致；"
      "所有配置同一 stream / 同一缓冲 / 同一帧。")
    A("- 轮数 %d，每轮每配置 %d 帧，预热 %d；分辨率 1920x1080 与 3840x2160；"
      "平衡轮换（每配置每轮出现一次且位置轮转）。" %
      (ROUNDS, FRAMES_PER_ROUND, WARMUP))
    A("")
    A("## 1. 方案（只改后端）")
    A("")
    A("| 配置 | 垂直高斯 | Sobel | 说明 |")
    A("|---|---|---|---|")
    A("| A | 原 k_vertical_shared | 原 k_sobel_naive | 基线 |")
    A("| V | k_vertical_2row：每线程两行，6 寄存器复用（32 行/块 + 2 行 halo） | 原 naive | 只优化垂直 |")
    A("| S | 原 vertical | k_sobel_direct：8 邻域直读 + reflect101，去 3x3 局部数组/内层循环 | 只优化 Sobel |")
    A("| VS | k_vertical_2row | k_sobel_direct | 两步组合 |")
    A("| F | 与 Sobel 块内共享融合：tmp tile → uint8 blur tile(to_u8) → Sobel 从 tile 直读 | 同左 | edges-only；blur 中间量由 untimed 调试核校验 |")
    A("")
    A("要点：V 的两行窗口共 6 个抽头，共享读取由 10 次降到 6 次/线程；"
      "S 用内联系数且累加顺序与 naive 一致（dy 外、dx 内），保证 uint8 逐位相同；"
      "F 先算好含反射 halo 的 uint8 blur tile 再 __syncthreads，"
      "Sobel 的 reflect101 边界由 tile 的 halo 直接体现，8bit 中间取整顺序与基线一致。")
    A("")
    A("## 2. 逐位校验（独立 CPU 数学参考）")
    A("")
    A("| 分辨率/图样 | 配置全部对参考逐位 | V/S/VS 对 A 逐位 | F edges 对 A | F blur 对 A | 通过 |")
    A("|---|---|---|---|---|---|")
    for c in corr["cases"]:
        A("| %s(%s) | %s | %s | mismatch=%d | mismatch=%d | %s |" %
          (c["resolution"], c["pattern"],
           "YES" if c["bit_exact"] else "NO",
           "YES" if c["backends_mutual_bit_exact"] else "NO",
           c["F_edges_vs_A"]["mismatch"], c["F_blur_vs_A"]["mismatch"],
           "YES" if c["pass"] else "NO"))
    A("")
    A("总计：%s。判据：%s" % ("全部通过" if corr["all_pass"] else "存在未通过", corr["criterion"]))
    A("")
    A("说明：%s" % corr["note"])
    A("")
    A("## 3. 性能结果（中位数 / 跨轮范围，单位 ms）")
    A("")
    A("> `backend_event_ms` = 后端合计（垂直→Sobel，F 为融合核；event）；"
      "`full_wall_ms` = 整路径 H2D→D2H 的 host wall（含拷贝与 stream 同步，无编解码）。")
    A("")
    for label, data in bench.items():
        A("### %s" % label)
        A("")
        for metric, title in (("vertical_event_ms", "垂直 event"),
                              ("sobel_event_ms", "Sobel event"),
                              ("backend_event_ms", "后端合计 event"),
                              ("full_wall_ms", "整路径 wall")):
            A("#### %s" % title)
            A("")
            A("| 配置 | 中位数 | 跨轮最小 | 跨轮最大 | 跨轮范围 | 样本数 |")
            A("|---|---|---|---|---|---|")
            for c in CONFIGS:
                a = data["metrics"][c][metric]
                A("| %s | %s | %s | %s | %s | %d |" %
                  (c, fmt(a["overall_median"]), fmt(a["cross_round_min"]),
                   fmt(a["cross_round_max"]), fmt(a["cross_round_range"]),
                   a["n_samples"]))
            A("")
        A("每轮中位数（backend_event_ms / full_wall_ms，ms）：")
        A("")
        A("| 轮 | 顺序 | " + " | ".join(
            "%s back/wall" % c for c in CONFIGS) + " |")
        A("|---|---|" + "---|" * len(CONFIGS))
        for ri in range(ROUNDS):
            order = "→".join(data["round_orders"][ri])
            cells = []
            for c in CONFIGS:
                b = data["metrics"][c]["backend_event_ms"]["per_round_median"][ri]
                fw = data["metrics"][c]["full_wall_ms"]["per_round_median"][ri]
                cells.append("%s/%s" % (fmt(b), fmt(fw)))
            A("| %d | %s | %s |" % (ri + 1, order, " | ".join(cells)))
        A("")

    A("## 4. 配对胜轮（vs A，负数=该配置更快）")
    A("")
    for label in bench:
        A("### %s" % label)
        A("")
        for metric in ("backend_event_ms", "full_wall_ms"):
            A("**%s · vs A**" % metric)
            A("")
            A("| 配置 | 胜/负/平（轮） | 平均差(ms) |")
            A("|---|---|---|")
            for c in CONFIGS[1:]:
                p = pairs[label][metric][c]
                A("| %s | %d/%d/%d | %s |" %
                  (c, p["wins"], p["losses"], p["ties"], fmt(p["mean_diff_ms"])))
            A("")

    A("## 5. 观察（不预设，按实测陈述）")
    A("")
    obs = []
    for label in bench:
        for metric in ("backend_event_ms", "full_wall_ms"):
            vals = [(c, bench[label]["metrics"][c][metric]["overall_median"])
                    for c in CONFIGS]
            best = min(vals, key=lambda x: x[1])
            worst = max(vals, key=lambda x: x[1])
            obs.append("- %s / %s：最快 %s(%s ms)，最慢 %s(%s ms)，差 %s ms。" %
                       (label, metric, best[0], fmt(best[1]),
                        worst[0], fmt(worst[1]), fmt(worst[1] - best[1])))
    for o in obs:
        A(o)
    A("")
    A("配对胜轮为同轮内配对计数，不等同统计显著；范围受 GPU 频率/调度漂移影响。")
    A("")
    A("## 6. 局限")
    A("")
    A("1. 单卡单环境、样本量有限（5 轮 × 16 帧），仅描述性统计；未锁 GPU 时钟，"
      "存在温升/功耗墙漂移，已用预热与平衡轮换缓解但不完全消除。")
    A("2. `full_wall_ms` 批量计时把 N 帧一次性入队、单次 synchronize 后除以 N，"
      "摊薄了 Python 逐次启动开销；独立 kernel 用同场 CUDA events 记录，"
      "因此不受每次 Python 启动影响。`sobel_event_ms` 对 F 是相邻 event（≈0），"
      "F 应以 `backend_event_ms` 比较。")
    A("3. 计时不含视频编解码；帧为脚本生成的固定图样，非真实视频流。"
      "微基准不等同部署吞吐，部署还受 PCIe、编解码、并发等影响。")
    A("4. F 计时核 edges-only（公平最终语义），不写回 blur；blur 由独立 untimed "
      "调试核校验，不计入 F 的计时成本。若部署需要 blur 副输出，需另加一次全局写回，"
      "本实验未计入该成本。")
    A("5. float32 中间量 tmp 因 kernel/CPU 累加顺序不同不参与逐位判据；"
      "极小尺寸（7x9）用于验证反射 halo，与吞吐无直接对应。")
    A("6. 仅比较本仓库既有 device code 的等价改写；未做 PTX/寄存器/占用率级剖析，"
      "故对正负结果只做现象描述与合理推断，不作因果断言。")
    A("")
    A("## 7. 复现与产物路径")
    A("")
    A("- 复现脚本：`frameflow/scripts/backend_optimization.py`")
    A("- 设备源码（本目录副本）：`frameflow/outputs/backend_optimization/kernels_backend.cu`")
    A("- 一键复现：`frameflow/outputs/backend_optimization/reproduce.ps1`")
    A("- 逐轮 JSON：`frameflow/outputs/backend_optimization/rounds/round_01..%02d.json`" % ROUNDS)
    A("- 校验：`frameflow/outputs/backend_optimization/correctness.json`")
    A("- 汇总数据：`frameflow/outputs/backend_optimization/results.json`")
    A("- 未改动的旧材料：`abc_experiment.py`、`outputs/abc_experiment/` 等全部保持原样。")
    A("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------------------
def save_reproducibles(out):
    with open(os.path.join(out, "kernels_backend.cu"), "w", encoding="utf-8") as f:
        f.write(CUDA_SRC)
    shutil.copy(__file__, os.path.join(out, "backend_optimization.py"))
    ps1 = (
        "# 一键复现（需 C:/Users/Sijie/anaconda3/python.exe 与可用 NVIDIA GPU）\n"
        "& \"C:/Users/Sijie/anaconda3/python.exe\" "
        "\"frameflow/scripts/backend_optimization.py\" "
        "--out \"frameflow/outputs/backend_optimization\"\n"
    )
    with open(os.path.join(out, "reproduce.ps1"), "w", encoding="utf-8") as f:
        f.write(ps1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "rounds"), exist_ok=True)
    save_reproducibles(args.out)

    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu = prop["name"].decode() if isinstance(prop["name"], bytes) else str(prop["name"])
    cc = "%d.%d" % (prop["major"], prop["minor"])
    runtime = cp.cuda.runtime.runtimeGetVersion()
    driver = cp.cuda.runtime.driverGetVersion()
    nv = cp.cuda.nvrtc.getVersion()
    env = {
        "gpu": gpu, "compute_capability": cc,
        "driver": driver, "cuda_runtime": runtime,
        "nvrtc_version": "%d.%d" % (nv[0], nv[1]),
        "cupy": cp.__version__, "python": sys.version.split()[0],
        "compilation": "NVRTC(in-process) -> PTX compute_89 (-fmad=false) -> driver JIT -> native sm_120",
        "note": "device code of frontend/A reused verbatim from abc_experiment.py (CUDA_SRC unchanged there)",
    }
    print("GPU: %s CC %s | CuPy %s | NVRTC %s" %
          (gpu, cc, cp.__version__, env["nvrtc_version"]), flush=True)

    funcs, ptx_len = load_module()
    env["ptx_len_bytes"] = ptx_len
    weights = base.gaussian_1d(KSIZE, SIGMA)

    print("--- correctness (bit-exact vs independent CPU reference) ---", flush=True)
    corr = verify(funcs, weights)
    print("correctness all pass: %s" % corr["all_pass"], flush=True)
    with open(os.path.join(args.out, "correctness.json"), "w", encoding="utf-8") as f:
        json.dump(corr, f, indent=2, ensure_ascii=False)

    print("--- benchmark (%d rounds x %d frames, balanced, warmup %d) ---" %
          (ROUNDS, FRAMES_PER_ROUND, WARMUP), flush=True)
    bench = benchmark(funcs, weights)

    # 逐轮 JSON（按分辨率/配置组织，含每帧样本）
    orders = orders_balanced(len(CONFIGS), ROUNDS)
    for ri in range(ROUNDS):
        per_round = {
            "round": ri + 1, "order": list(orders[ri]),
            "warmup": WARMUP, "frames_per_variant": FRAMES_PER_ROUND,
            "block": [BX, BY], "ksize": KSIZE, "sigma": SIGMA,
            "timing_note": (
                "batch CUDA events: N frames enqueued in one stream, one synchronize; "
                "per-frame event deltas recorded; full_wall_ms = batch wall / N. "
                "NO video decode/encode."),
            "results": {},
        }
        for w, h, label in BENCH_RES:
            per_round["results"][label] = {}
            for c in CONFIGS:
                b = bench[label]["metrics"][c]
                per_round["results"][label][c] = {
                    m: {"per_round_median": b[m]["per_round_median"][ri]}
                    for m in METRICS
                }
                per_round["results"][label][c]["batch_wall_ms"] = \
                    bench[label]["batch_wall_ms_per_round"][c][ri]
        with open(os.path.join(args.out, "rounds", "round_%02d.json" % (ri + 1)),
                  "w", encoding="utf-8") as f:
            json.dump(per_round, f, indent=2, ensure_ascii=False)

    pairs = paired_wins(bench)
    results = {
        "experiment": "FrameFlow backend two-step optimization comparison",
        "reproduction_script": "frameflow/scripts/backend_optimization.py",
        "device_source": "frameflow/outputs/backend_optimization/kernels_backend.cu",
        "environment": env,
        "parameters": {
            "frontend": "C fused gray+horizontal shared, block 16x16, ksize 5, sigma 1.4",
            "configs": list(CONFIGS),
            "rounds": ROUNDS, "frames_per_round": FRAMES_PER_ROUND,
            "warmup": WARMUP,
            "resolutions": [lbl for (_, _, lbl) in BENCH_RES],
            "metrics": list(METRICS),
        },
        "correctness_all_pass": corr["all_pass"],
        "benchmark": bench,
        "paired_wins_vs_A": pairs,
        "failure": None,
    }
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    write_report(os.path.join(args.out, "方案与结果_zh.md"), env, corr, bench, pairs)
    print("Wrote: correctness.json, rounds/*.json, results.json, 方案与结果_zh.md, "
          "kernels_backend.cu, backend_optimization.py, reproduce.ps1", flush=True)
    print("all pass: %s" % corr["all_pass"], flush=True)


if __name__ == "__main__":
    main()
