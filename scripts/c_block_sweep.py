# -*- coding: utf-8 -*-
"""C 版首阶段形状消融：仅改 fusedGrayHorizontalShared 的 grid/block/动态 shared 字节。

下游垂直高斯 + naive Sobel 始终固定 16x16，与首阶段形状无关。
设备端 kernel 代码、权重、帧数据、CPU 参考与逐位 diff 全部复用 abc_experiment.py，
不覆写其任何输出。本脚本只写 frameflow/outputs/c_block_sweep/。

比较形状：16x16 / 32x8 / 32x16
  stage1 shared = blockDim.y * (blockDim.x + 2*radius) * 4 字节
  下游 shared_v = (16 + 2*radius) * 16 * 4 字节（固定）

计时（与 abc_experiment.py 语义一致）：
  e1->e2  stage1_event_ms  : 首阶段 C fused kernel 子图（H2D 完成 -> 首阶段完成）
  e1->e4  kernel_event_ms  : 三个 kernel 合计（H2D 完成 -> Sobel 完成）
  e0->e5  full_event_ms    : 全路径 event（H2D 前 -> D2H 后，含 stream 同步）
  host wall full_wall_ms   : 同一区间 host wall clock（H2D -> D2H，无编解码）

Usage:
  python frameflow/scripts/c_block_sweep.py --out frameflow/outputs/c_block_sweep
"""

import argparse
import json
import os
import statistics
import sys
import time

# 复用基准脚本的 kernel / 数据 / 参考实现（不修改其源码）
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import abc_experiment as base  # noqa: E402

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(_HERE), "outputs", "c_block_sweep")

# 只比较 C 首阶段的三种 block 形状；(bx, by, 名称)
SHAPES = [
    (16, 16, "16x16"),
    (32, 8, "32x8"),
    (32, 16, "32x16"),
]
BENCH_RES = [(1920, 1080, "1920x1080"), (3840, 2160, "3840x2160")]
# 含尾块（非整除 block）与边界（极小尺寸、halo 反射）的校验分辨率
CHECK_RES = [
    (1920, 1080, "1920x1080"),
    (3840, 2160, "3840x2160"),
    (1919, 1081, "1919x1081_odd"),
    (641, 481, "641x481_odd"),
    (1937, 1083, "1937x1083_tail32"),
    (3855, 2167, "3855x2167_tail32_hi"),
    (33, 17, "33x17_tail"),
    (7, 9, "7x9_tiny_halo"),
]

ROUNDS = 6
FRAMES_PER_ROUND = 16
WARMUP = 30
DN_BX, DN_BY = 16, 16  # 下游固定


class SweepResources:
    """一个 (分辨率, 首阶段形状) 的预分配设备缓冲。

    首阶段用 (bx, by) 的 grid/block/shared；下游永远用 16x16。
    """

    def __init__(self, w, h, weights, bx, by):
        self.w, self.h = w, h
        self.bx, self.by = bx, by
        n = w * h
        self.d_bgr = cp.empty((h, w, 3), dtype=cp.uint8)
        self.d_gray = cp.empty(n, dtype=cp.uint8)
        self.d_blur = cp.empty(n, dtype=cp.uint8)
        self.d_edges = cp.empty(n, dtype=cp.uint8)
        self.d_tmp = cp.empty(n, dtype=cp.float32)
        self.h_edges = np.empty(n, dtype=np.uint8)
        self.weights = cp.asarray(weights)

        r = base.KSIZE // 2
        # 首阶段 C kernel（唯一被消融的部分）
        self.s1_grid = ((w + bx - 1) // bx, (h + by - 1) // by)
        self.s1_block = (bx, by)
        self.shared_h = by * (bx + 2 * r) * 4
        # 下游固定 16x16
        self.dn_grid = ((w + DN_BX - 1) // DN_BX, (h + DN_BY - 1) // DN_BY)
        self.dn_block = (DN_BX, DN_BY)
        self.shared_v = (DN_BY + 2 * r) * DN_BX * 4

        self.events = [cp.cuda.Event() for _ in range(6)]
        self.stream = cp.cuda.Stream()
        self.in_bytes = n * 3
        self.out_bytes = n

    def run(self, frame, funcs):
        s = self.stream
        e = self.events
        t0 = time.perf_counter()
        e[0].record(s)
        cp.cuda.runtime.memcpyAsync(self.d_bgr.data.ptr, frame.ctypes.data,
                                    self.in_bytes, 1, s.ptr)  # HostToDevice
        e[1].record(s)

        # 首阶段：仅此处使用消融后的 grid/block/shared
        funcs["k_fused_gray_horizontal_shared"](self.s1_grid, self.s1_block,
            (self.d_bgr, self.d_gray, self.d_tmp, self.weights,
             base.KSIZE, self.w, self.h), shared_mem=self.shared_h, stream=s)
        e[2].record(s)

        # 下游：垂直高斯 + naive Sobel，固定 16x16
        funcs["k_vertical_shared"](self.dn_grid, self.dn_block,
            (self.d_tmp, self.d_blur, self.weights,
             base.KSIZE, self.w, self.h), shared_mem=self.shared_v, stream=s)
        e[3].record(s)
        funcs["k_sobel_naive"](self.dn_grid, self.dn_block,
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


def shape_meta():
    r = base.KSIZE // 2
    return [{"name": name, "block": [bx, by],
             "stage1_shared_bytes": by * (bx + 2 * r) * 4}
            for bx, by, name in SHAPES]


def verify(funcs, weights):
    """逐位校验：每种形状在含尾块/边界的分辨率上对 CPU 参考逐位一致。"""
    cases = []
    all_exact = True
    for w, h, label in CHECK_RES:
        frame = base.make_frame(w, h, 7)
        ref = base.host_reference(frame, w, h, weights)
        got = {}
        for bx, by, name in SHAPES:
            res = SweepResources(w, h, weights, bx, by)
            res.run(frame, funcs)
            got[name] = dict(zip(("gray", "horizontal_float", "blur", "edge"),
                                 res.download()))
        case = {"resolution": label, "width": w, "height": h}
        for bx, by, name in SHAPES:
            case[name + "_vs_cpu_ref"] = {
                key: base.diff(got[name][key], ref[key]) for key in got[name]
            }
        # 形状不变性：各形状 vs 16x16 基准，逐位一致
        case["shape_invariance_vs_16x16"] = {
            name: {key: base.diff(got[name][key], got["16x16"][key])
                   for key in got[name]}
            for (bx, by, name) in SHAPES if name != "16x16"
        }
        # 判据（与 abc_experiment.py 的 abc_bit_exact 语义一致）：
        #   1) 形状不变性：各形状对 16x16 原 kernel 的全部 buffer 逐位一致；
        #   2) 最终 uint8 输出(gray/blur/edge) 对 CPU 参考逐位一致。
        # horizontal_float 是 float32 中间量，kernel 与 CPU 累加顺序不同，
        # 基准脚本同样存在该差异，故不计入逐位判据（仅如实记录）。
        exact = True
        for name in case["shape_invariance_vs_16x16"]:
            for key in case["shape_invariance_vs_16x16"][name]:
                if case["shape_invariance_vs_16x16"][name][key]["mismatch"]:
                    exact = False
        for bx, by, name in SHAPES:
            for key in ("gray", "blur", "edge"):
                if case[name + "_vs_cpu_ref"][key]["mismatch"]:
                    exact = False
        case["bit_exact"] = exact
        all_exact = all_exact and exact
        cases.append(case)
        flag = "YES" if exact else "NO"
        print(f"verify {label:<20} bit-exact(all shapes): {flag}", flush=True)
    return {
        "cases": cases,
        "all_shapes_bit_exact": all_exact,
        "criterion": (
            "bit_exact = (各形状对 16x16 原 kernel 的全部 buffer 逐位一致) AND "
            "(最终 uint8 输出 gray/blur/edge 对 CPU 参考逐位一致)。"
            "horizontal_float 为 float32 中间量，kernel 与 CPU 累加顺序不同导致差异，"
            "abc_experiment.py 基准同样存在，故不计入判据、仅如实记录其 mismatch 数。"),
    }


def per_round_orders():
    """6 轮平衡轮换：每个形状每轮出现一次，且每个位置恰好出现两次。"""
    orders = []
    names = [s[2] for s in SHAPES]
    for k in range(ROUNDS):
        orders.append(tuple(names[(i + k) % len(names)] for i in range(len(names))))
    return orders


def aggregate(samples_by_round, key):
    """samples_by_round: list[list[sample_dict]]（轮 -> 帧样本）。"""
    per_round = [statistics.median([s[key] for s in samples]) for samples in samples_by_round]
    all_samples = [s[key] for samples in samples_by_round for s in samples]
    return {
        "overall_median": statistics.median(all_samples),
        "per_round_median": per_round,
        "cross_round_min": min(per_round),
        "cross_round_max": max(per_round),
        "cross_round_range": max(per_round) - min(per_round),
        "all_samples_min": min(all_samples),
        "all_samples_max": max(all_samples),
        "n_samples": len(all_samples),
    }


def benchmark(funcs, weights):
    orders = per_round_orders()
    name_to_shape = {name: (bx, by) for bx, by, name in SHAPES}

    # 预分配 (分辨率, 形状) 的所有资源；帧数据每分辨率只生成一次
    resources = {}
    frames = {}
    for w, h, label in BENCH_RES:
        frames[label] = [base.make_frame(w, h, i) for i in range(FRAMES_PER_ROUND)]
        for bx, by, name in SHAPES:
            resources[(label, name)] = SweepResources(w, h, weights, bx, by)

    # 预热：每个 (分辨率, 形状) 各 30 次（在计时区外）
    for (label, name), res in resources.items():
        for _ in range(WARMUP):
            res.run(frames[label][0], funcs)
    print(f"warmup done: {WARMUP} iters x {len(resources)} configs", flush=True)

    bench = {}
    for w, h, label in BENCH_RES:
        metrics = {}
        # samples[shape][key] = list[round] of list[frame] of sample_dict
        samples = {name: [] for (bx, by, name) in SHAPES}
        for ri, order in enumerate(orders):
            for name in order:
                res = resources[(label, name)]
                frame_samples = []
                for fr in frames[label]:
                    frame_samples.append(res.run(fr, funcs))
                samples[name].append(frame_samples)
            print(f"bench {label:<10} round {ri+1}/{ROUNDS} order={order}", flush=True)

        for name in samples:
            metrics[name] = {
                key: aggregate(samples[name], key)
                for key in ("stage1_event_ms", "kernel_event_ms",
                            "full_event_ms", "full_wall_ms")
            }

        # 每轮差异：相对 16x16 基准（16x16 自身为 0）
        per_round_diffs = []
        for ri in range(ROUNDS):
            row = {"round": ri + 1}
            for key in ("stage1_event_ms", "full_wall_ms"):
                base_med = statistics.median([s[key] for s in samples["16x16"][ri]])
                row[key] = {
                    name: statistics.median([s[key] for s in samples[name][ri]]) - base_med
                    for (bx, by, name) in SHAPES
                }
            per_round_diffs.append(row)

        bench[label] = {
            "width": w, "height": h,
            "metrics": metrics,
            "per_round_order": [list(o) for o in orders],
            "per_round_diffs_vs_16x16": per_round_diffs,
        }
    return bench, orders


def fmt_ms(x):
    return f"{x:.4f}"


def write_brief(path, env, corr, bench, orders):
    lines = []
    lines.append("# C 版首阶段形状消融 · 中文简报")
    lines.append("")
    lines.append("仅改动 `k_fused_gray_horizontal_shared`（C 首阶段）的 grid/block/动态 shared 字节；"
                 "下游垂直高斯 + naive Sobel 全程固定 16x16。")
    lines.append("")
    lines.append(f"- GPU：{env['gpu']}（CC {env['compute_capability']}）")
    lines.append(f"- 轮数：{ROUNDS}；每轮每形状帧数：{FRAMES_PER_ROUND}；预热：{WARMUP}")
    lines.append(f"- 对比形状：16x16 / 32x8 / 32x16；下游 block：16x16")
    lines.append(f"- 首阶段动态 shared：16x16=1280B、32x8=1152B、32x16=2304B（radius=2）")
    lines.append(f"- 逐位校验（含尾块/边界）：{'全部通过' if corr['all_shapes_bit_exact'] else '存在不一致'}")
    lines.append(f"- 校验判据：{corr['criterion']}")
    lines.append(f"- 计时：子图 event = H2D 完成→首阶段完成；全路径 wall = H2D 前→D2H 后 host wall clock（无编解码）")
    lines.append("")
    lines.append("> 说明：以下为中位数与 6 轮范围（各轮 16 帧中位数的最小/最大值）。"
                 "仅为本次实测的描述性统计，不宣称统计显著性。")
    lines.append("")

    names = [s[2] for s in SHAPES]
    for label, data in bench.items():
        lines.append(f"## {label}")
        lines.append("")
        for key, title in (("stage1_event_ms", "子图 event（首阶段, ms）"),
                           ("full_wall_ms", "全路径 wall（H2D→D2H, ms）")):
            lines.append(f"### {title}")
            lines.append("")
            lines.append("| 形状 | 中位数 | 跨轮最小 | 跨轮最大 | 跨轮范围 | 样本数 |")
            lines.append("|---|---|---|---|---|---|")
            for name in names:
                m = data["metrics"][name][key]
                lines.append(f"| {name} | {fmt_ms(m['overall_median'])} | "
                             f"{fmt_ms(m['cross_round_min'])} | {fmt_ms(m['cross_round_max'])} | "
                             f"{fmt_ms(m['cross_round_range'])} | {m['n_samples']} |")
            lines.append("")
            # 每轮差异
            lines.append("每轮差异（相对 16x16，负数=更快，ms）：")
            lines.append("")
            lines.append("| 轮 | 顺序 | " + " | ".join(names) + " |")
            lines.append("|---|---|" + "---|" * len(names))
            for ri, row in enumerate(data["per_round_diffs_vs_16x16"]):
                order = "→".join(data["per_round_order"][ri])
                vals = " | ".join(fmt_ms(row[key][name]) for name in names)
                lines.append(f"| {row['round']} | {order} | {vals} |")
            lines.append("")
        lines.append("")

    lines.append("## 校验明细")
    lines.append("")
    lines.append("| 分辨率 | 含尾块/边界 | 全形状逐位一致 |")
    lines.append("|---|---|---|")
    for c in corr["cases"]:
        lines.append(f"| {c['resolution']} | 是 | {'YES' if c['bit_exact'] else 'NO'} |")
    lines.append("")
    lines.append("复现脚本：`frameflow/scripts/c_block_sweep.py`")
    lines.append("")
    lines.append("结果数据：`frameflow/outputs/c_block_sweep/results.json`")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = prop["name"].decode() if isinstance(prop["name"], bytes) else str(prop["name"])
    cc = f"{prop['major']}.{prop['minor']}"
    runtime = cp.cuda.runtime.runtimeGetVersion()
    driver = cp.cuda.runtime.driverGetVersion()
    nvrtc_ver = cp.cuda.nvrtc.getVersion()

    funcs, ptx_len = base.load_module()
    weights = base.gaussian_1d(base.KSIZE, base.SIGMA)

    env = {
        "gpu": gpu_name,
        "compute_capability": cc,
        "driver": driver,
        "cuda_runtime": runtime,
        "nvrtc_version": f"{nvrtc_ver[0]}.{nvrtc_ver[1]}",
        "ptx_len_bytes": ptx_len,
        "compilation": "NVRTC(in-process) -> PTX compute_89 -> driver JIT -> native sm_120",
        "kernel_reuse": ("device code / gaussian weights / frame data / CPU reference / "
                         "bit diff all reused from abc_experiment.py (CUDA_SRC unchanged)"),
        "note": "All numbers are real CUDA-event / host-wall measurements on this machine.",
    }
    print(f"GPU: {gpu_name} CC {cc} | PTX {ptx_len}B", flush=True)

    print("--- correctness (bit-exact, tail blocks + boundaries) ---", flush=True)
    corr = verify(funcs, weights)
    print(f"correctness all bit-exact: {corr['all_shapes_bit_exact']}", flush=True)

    print("--- benchmark (6 rounds x 16 frames, balanced rotation) ---", flush=True)
    bench, orders = benchmark(funcs, weights)

    results = {
        "experiment": "C first-stage shape ablation (fusedGrayHorizontalShared only)",
        "reproduction_script": "frameflow/scripts/c_block_sweep.py",
        "environment": env,
        "parameters": {
            "shapes": shape_meta(),
            "downstream_block": [DN_BX, DN_BY],
            "ksize": base.KSIZE,
            "sigma": base.SIGMA,
            "rounds": ROUNDS,
            "frames_per_round": FRAMES_PER_ROUND,
            "warmup": WARMUP,
            "round_orders": [list(o) for o in orders],
            "resolutions": [label for (_, _, label) in BENCH_RES],
            "timing_note": (
                "stage1_event_ms: H2D-done -> first-stage-done (C fused kernel subgraph); "
                "kernel_event_ms: H2D-done -> Sobel-done (all 3 kernels); "
                "full_event_ms: before H2D -> after D2H incl. stream sync; "
                "full_wall_ms: host wall clock over the same region (H2D -> D2H). "
                "NO video decode/encode included."),
            "statistics_note": (
                "Descriptive only: median and cross-round range (min/max of per-round "
                "medians, each over 16 frames). No claim of statistical significance."),
        },
        "correctness": corr,
        "benchmark": bench,
        "failure": None,
    }

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    write_brief(os.path.join(args.out, "brief_zh.md"), env, corr, bench, orders)

    print(f"\nWrote: {args.out}/results.json, brief_zh.md", flush=True)
    print(f"script: {os.path.join(_HERE, 'c_block_sweep.py')}", flush=True)


if __name__ == "__main__":
    main()
