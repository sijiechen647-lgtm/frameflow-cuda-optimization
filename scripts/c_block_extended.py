# -*- coding: utf-8 -*-
"""C 版线程块形状扩展扫描（基于 c_block_sweep.py，不覆盖上轮输出）。

在原 c_block_sweep.py（CuPy，已跑通）的基础上扩展：
  - 下游垂直高斯 + naive Sobel 全程固定 16x16（与首阶段形状无关）；
  - 同场基线：16x16、32x8；
  - 新形状：32x4、64x2、64x4、64x8、128x2、128x4（含用户点名的 64x4/128x2/32x4/64x2）；
  - 两种分辨率、平衡轮换、预热、每轮每形状至少 16 帧；
  - 含尾块/边界的逐位校验（重点覆盖新形状）；
  - 报告两指标（stage1_event_ms / full_wall_ms）的绝对数值、配对胜轮与局限；
  - 主扫描后按实测中位数筛选最佳新形状，并单独复测「最佳 + 两基线」（如可行）。

设备端 kernel 代码、权重、帧数据、CPU 参考与逐位 diff 全部复用 abc_experiment.py，
不修改其源码、不覆写其输出。本脚本只写 frameflow/outputs/c_block_extended/。

Usage:
  C:/Users/Sijie/anaconda3/python.exe frameflow/scripts/c_block_extended.py \
      --out frameflow/outputs/c_block_extended
"""

import argparse
import json
import os
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import abc_experiment as base  # noqa: E402

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_OUT = os.path.join(os.path.dirname(_HERE), "outputs", "c_block_extended")

# (bx, by, 名称)。前两个为同场基线，其余为本次新增形状。
SHAPES = [
    (16, 16, "16x16"),   # baseline（原 C 版）
    (32, 8, "32x8"),     # baseline（上轮最佳候选）
    (32, 4, "32x4"),     # new
    (64, 2, "64x2"),     # new
    (64, 4, "64x4"),     # new
    (64, 8, "64x8"),     # new
    (128, 2, "128x2"),   # new
    (128, 4, "128x4"),   # new
]
BASELINES = ("16x16", "32x8")
NEW_NAMES = tuple(s[2] for s in SHAPES if s[2] not in BASELINES)

BENCH_RES = [(1920, 1080, "1920x1080"), (3840, 2160, "3840x2160")]

# 校验分辨率：覆盖非整除（尾块）与极小尺寸（halo 反射）。
# 1937/3855/129/127/65 等对 bx>=64/128 均产生 x 尾块；1083/2167/9 等对 by>=4/8 产生 y 尾块。
CHECK_RES = [
    (1920, 1080, "1920x1080"),
    (3840, 2160, "3840x2160"),
    (1919, 1081, "1919x1081_odd"),
    (1937, 1083, "1937x1083_tail"),
    (3855, 2167, "3855x2167_tail_hi"),
    (129, 9, "129x9_tail128"),
    (127, 65, "127x65_tail128"),
    (65, 33, "65x33_tail64"),
    (33, 17, "33x17_tail"),
    (7, 9, "7x9_tiny_halo"),
]

ROUNDS = 8
FRAMES_PER_ROUND = 16
WARMUP = 30
DN_BX, DN_BY = 16, 16  # 下游固定
METRICS = ("stage1_event_ms", "full_wall_ms")

# 单独复测参数（更长的轮次/帧数以提高稳定性）
RETEST_ROUNDS = 12
RETEST_FRAMES = 32
RETEST_WARMUP = 30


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
        self.s1_grid = ((w + bx - 1) // bx, (h + by - 1) // by)
        self.s1_block = (bx, by)
        self.shared_h = by * (bx + 2 * r) * 4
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

        funcs["k_fused_gray_horizontal_shared"](self.s1_grid, self.s1_block,
            (self.d_bgr, self.d_gray, self.d_tmp, self.weights,
             base.KSIZE, self.w, self.h), shared_mem=self.shared_h, stream=s)
        e[2].record(s)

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
             "role": "baseline" if name in BASELINES else "new",
             "stage1_shared_bytes": by * (bx + 2 * r) * 4}
            for bx, by, name in SHAPES]


def _tail_flags(w, h):
    """该分辨率对哪些形状构成尾块（非整除）。"""
    flags = {}
    for bx, by, name in SHAPES:
        flags[name] = (w % bx != 0) or (h % by != 0)
    return flags


def verify(funcs, weights):
    """逐位校验：每种形状在含尾块/边界的分辨率上对 CPU 参考逐位一致。"""
    cases = []
    per_shape_bit_exact = {name: True for (_, _, name) in SHAPES}
    for w, h, label in CHECK_RES:
        frame = base.make_frame(w, h, 7)
        ref = base.host_reference(frame, w, h, weights)
        got = {}
        for bx, by, name in SHAPES:
            res = SweepResources(w, h, weights, bx, by)
            res.run(frame, funcs)
            got[name] = dict(zip(("gray", "horizontal_float", "blur", "edge"),
                                 res.download()))
        case = {"resolution": label, "width": w, "height": h,
                "tail_for_shapes": _tail_flags(w, h)}
        for bx, by, name in SHAPES:
            case[name + "_vs_cpu_ref"] = {
                key: base.diff(got[name][key], ref[key]) for key in got[name]
            }
        case["shape_invariance_vs_16x16"] = {
            name: {key: base.diff(got[name][key], got["16x16"][key])
                   for key in got[name]}
            for (bx, by, name) in SHAPES if name != "16x16"
        }
        # 判据（同 abc_experiment.py 的 abc_bit_exact 语义）：
        #  1) 各形状对 16x16 原 kernel 的全部 buffer 逐位一致；
        #  2) 最终 uint8 输出(gray/blur/edge) 对 CPU 参考逐位一致。
        # horizontal_float 为 float32 中间量，累加顺序不同导致差异，不计入判据。
        case["bit_exact_by_shape"] = {}
        case["bit_exact"] = True
        for bx, by, name in SHAPES:
            ok = True
            if name != "16x16":
                for key in case["shape_invariance_vs_16x16"][name]:
                    if case["shape_invariance_vs_16x16"][name][key]["mismatch"]:
                        ok = False
            for key in ("gray", "blur", "edge"):
                if case[name + "_vs_cpu_ref"][key]["mismatch"]:
                    ok = False
            case["bit_exact_by_shape"][name] = ok
            case["bit_exact"] = case["bit_exact"] and ok
            per_shape_bit_exact[name] = per_shape_bit_exact[name] and ok
        cases.append(case)
        print(f"verify {label:<22} bit-exact(all shapes): "
              f"{'YES' if case['bit_exact'] else 'NO'}", flush=True)
    return {
        "cases": cases,
        "all_shapes_bit_exact": all(c["bit_exact"] for c in cases),
        "new_shapes_bit_exact": all(per_shape_bit_exact[n] for n in NEW_NAMES),
        "per_shape_bit_exact": per_shape_bit_exact,
        "criterion": (
            "bit_exact = (各形状对 16x16 原 kernel 的全部 buffer 逐位一致) AND "
            "(最终 uint8 输出 gray/blur/edge 对 CPU 参考逐位一致)。"
            "horizontal_float 为 float32 中间量，kernel 与 CPU 累加顺序不同导致差异，"
            "abc_experiment.py 基准同样存在，故不计入判据、仅如实记录其 mismatch 数。"),
    }


def per_round_orders(shapes, rounds):
    """平衡轮换：每个形状每轮出现一次，且每个位置出现次数尽量均等。"""
    names = [s[2] for s in shapes]
    k = len(names)
    return [tuple(names[(i + r) % k] for i in range(k)) for r in range(rounds)]


def aggregate(samples_by_round, key):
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


def benchmark(funcs, weights, shapes, rounds, frames_per_round, warmup, resolutions, tag=""):
    name_to_shape = {name: (bx, by) for bx, by, name in shapes}
    orders = per_round_orders(shapes, rounds)

    resources = {}
    frames = {}
    for w, h, label in resolutions:
        frames[label] = [base.make_frame(w, h, i) for i in range(frames_per_round)]
        for bx, by, name in shapes:
            resources[(label, name)] = SweepResources(w, h, weights, bx, by)

    for (label, name), res in resources.items():
        for _ in range(warmup):
            res.run(frames[label][0], funcs)
    print(f"[{tag}] warmup done: {warmup} iters x {len(resources)} configs", flush=True)

    bench = {}
    for w, h, label in resolutions:
        metrics = {}
        samples = {name: [] for (bx, by, name) in shapes}
        for ri, order in enumerate(orders):
            for name in order:
                res = resources[(label, name)]
                samples[name].append([res.run(fr, funcs) for fr in frames[label]])
            print(f"[{tag}] bench {label:<10} round {ri+1}/{rounds} order={order}", flush=True)
        for name in samples:
            metrics[name] = {key: aggregate(samples[name], key)
                             for key in ("stage1_event_ms", "kernel_event_ms",
                                         "full_event_ms", "full_wall_ms")}
        bench[label] = {
            "width": w, "height": h,
            "metrics": metrics,
            "round_orders": [list(o) for o in orders],
        }
    return bench


def paired_wins(bench, shapes, baselines, metrics, rounds):
    """配对胜轮：同一轮内，各形状中位数与基线中位数之差（负=更快）。"""
    out = {}
    for label, data in bench.items():
        out[label] = {}
        for metric in metrics:
            out[label][metric] = {}
            for baseline in baselines:
                bmed = data["metrics"][baseline][metric]["per_round_median"]
                rows = {}
                for bx, by, name in shapes:
                    if name == baseline:
                        continue
                    med = data["metrics"][name][metric]["per_round_median"]
                    diffs = [med[i] - bmed[i] for i in range(rounds)]
                    rows[name] = {
                        "wins": sum(1 for d in diffs if d < 0),
                        "losses": sum(1 for d in diffs if d > 0),
                        "ties": sum(1 for d in diffs if d == 0),
                        "rounds": rounds,
                        "mean_diff_ms": statistics.mean(diffs),
                        "per_round_diff_ms": diffs,
                    }
                out[label][metric][baseline] = rows
    return out


def select_best(bench, shapes, baselines, metrics):
    """按实测中位数排名筛选最佳新形状（排名和越小越好）。"""
    names = [s[2] for s in shapes]
    new_names = [n for n in names if n not in baselines]
    scores = {n: {"total": 0, "by_cell": {}} for n in new_names}
    for label, data in bench.items():
        for metric in metrics:
            ranked = sorted(names, key=lambda n: data["metrics"][n][metric]["overall_median"])
            for n in new_names:
                rank = ranked.index(n)
                scores[n]["total"] += rank
                scores[n]["by_cell"][f"{label}/{metric}"] = {
                    "rank": rank,
                    "median_ms": data["metrics"][n][metric]["overall_median"],
                }
    stage1_sum = {
        n: sum(scores[n]["by_cell"][f"{label}/{metrics[0]}"]["rank"] for label in bench)
        for n in new_names
    }
    best = min(new_names, key=lambda n: (scores[n]["total"], stage1_sum[n]))
    return {"best": best, "scores": scores, "rule": (
        "rank sum over (resolution x metric) using overall_median of all shapes; "
        "lower is better; tie broken by stage1_event_ms rank sum.")}


def fmt(x):
    return f"{x:.4f}"


def write_brief(path, env, corr, bench, pairs, selection, retest):
    L = []
    L.append("# C 版线程块形状扩展扫描 · 中文简报")
    L.append("")
    L.append("基于 `c_block_sweep.py` 扩展。仅改动 `k_fused_gray_horizontal_shared`（C 首阶段）的 "
             "grid/block/动态 shared 字节；下游垂直高斯 + naive Sobel 全程固定 16x16。")
    L.append("")
    L.append(f"- GPU：{env['gpu']}（CC {env['compute_capability']}），CuPy {env['cupy']}")
    L.append(f"- 同场基线：16x16、32x8；新形状：{', '.join(NEW_NAMES)}")
    L.append(f"- 分辨率：1920x1080、3840x2160；轮数：{ROUNDS}；每轮每形状帧数：{FRAMES_PER_ROUND}；"
             f"预热：{WARMUP}（每分辨率每形状）")
    L.append("- 首阶段动态 shared（radius=2）：" + "、".join(
        f"{m['name']}={m['stage1_shared_bytes']}B" for m in shape_meta()))
    L.append("- 两指标：`stage1_event_ms` = H2D 完成→首阶段完成（CUDA event）；"
             "`full_wall_ms` = H2D 前→D2H 后的 host wall clock（含 stream 同步，无编解码）。")
    L.append(f"- 逐位校验（含尾块/边界）：全形状 "
             f"{'通过' if corr['all_shapes_bit_exact'] else '未通过'}；"
             f"新形状 {'通过' if corr['new_shapes_bit_exact'] else '未通过'}")
    L.append("")

    # 1) 逐位校验明细
    L.append("## 1. 逐位校验（含尾块）")
    L.append("")
    L.append("| 分辨率 | 对哪些形状是尾块 | 全形状逐位一致 |")
    L.append("|---|---|---|")
    for c in corr["cases"]:
        tails = [n for n, t in c["tail_for_shapes"].items() if t]
        L.append(f"| {c['resolution']} | {', '.join(tails) if tails else '无'} | "
                 f"{'YES' if c['bit_exact'] else 'NO'} |")
    L.append("")
    L.append("各新形状逐位一致汇总：" + "、".join(
        f"{n}={'YES' if corr['per_shape_bit_exact'][n] else 'NO'}" for n in NEW_NAMES))
    L.append("")
    L.append(f"判据：{corr['criterion']}")
    L.append("")

    # 2) 绝对数值
    L.append("## 2. 主扫描 · 两指标绝对数值")
    L.append("")
    L.append("> 以下均为本次实测的描述性统计（中位数 / 跨轮最小 / 跨轮最大 / 跨轮范围 / 样本数），"
             "非模拟值，也不宣称统计显著性。")
    L.append("")
    for label, data in bench.items():
        L.append(f"### {label}")
        L.append("")
        for metric, title in (("stage1_event_ms", "子图 event（首阶段, ms）"),
                              ("full_wall_ms", "全路径 wall（H2D→D2H, ms）")):
            L.append(f"#### {title}")
            L.append("")
            L.append("| 形状 | 角色 | 中位数 | 跨轮最小 | 跨轮最大 | 跨轮范围 | 样本数 |")
            L.append("|---|---|---|---|---|---|---|")
            for m in shape_meta():
                n = m["name"]
                a = data["metrics"][n][metric]
                L.append(f"| {n} | {m['role']} | {fmt(a['overall_median'])} | "
                         f"{fmt(a['cross_round_min'])} | {fmt(a['cross_round_max'])} | "
                         f"{fmt(a['cross_round_range'])} | {a['n_samples']} |")
            L.append("")
            L.append("每轮中位数绝对值（ms）：")
            L.append("")
            L.append("| 轮 | 顺序 | " + " | ".join(m["name"] for m in shape_meta()) + " |")
            L.append("|---|---|" + "---|" * len(shape_meta()))
            for ri in range(ROUNDS):
                order = "→".join(data["round_orders"][ri])
                vals = " | ".join(fmt(data["metrics"][m["name"]][metric]["per_round_median"][ri])
                                  for m in shape_meta())
                L.append(f"| {ri+1} | {order} | {vals} |")
            L.append("")

    # 3) 配对胜轮
    L.append("## 3. 配对胜轮（同一轮内 vs 基线，负数=更快）")
    L.append("")
    for label in bench:
        L.append(f"### {label}")
        L.append("")
        for metric in METRICS:
            for baseline in BASELINES:
                L.append(f"**{metric} · vs {baseline}**")
                L.append("")
                L.append("| 形状 | 胜/负/平（轮） | 平均差(ms) |")
                L.append("|---|---|---|")
                for n in [m["name"] for m in shape_meta() if m["name"] != baseline]:
                    p = pairs[label][metric][baseline][n]
                    L.append(f"| {n} | {p['wins']}/{p['losses']}/{p['ties']} | "
                             f"{fmt(p['mean_diff_ms'])} |")
                L.append("")

    # 4) 最佳筛选
    L.append("## 4. 最佳新形状筛选（基于主扫描实测中位数）")
    L.append("")
    L.append(f"- 规则：{selection['rule']}")
    L.append(f"- 结果：**{selection['best']}**")
    L.append("")
    L.append("| 新形状 | 排名和 | " + " | ".join(selection["scores"][n]["by_cell"].keys()) + " |")
    L.append("|---|---|" + "---|" * len(next(iter(selection["scores"].values()))["by_cell"]))
    for n, s in selection["scores"].items():
        cells = " | ".join(f"{c['rank']} ({fmt(c['median_ms'])})" for c in s["by_cell"].values())
        L.append(f"| {n} | {s['total']} | {cells} |")
    L.append("")

    # 5) 单独复测
    if retest is not None:
        L.append("## 5. 单独复测（最佳 + 两基线）")
        L.append("")
        L.append(f"复测配置：{', '.join(retest['shapes'])}；"
                 f"轮数 {RETEST_ROUNDS}，每轮每形状帧数 {RETEST_FRAMES}，预热 {RETEST_WARMUP}。")
        L.append("")
        for label, data in retest["bench"].items():
            L.append(f"### {label}（复测）")
            L.append("")
            for metric, title in (("stage1_event_ms", "子图 event（首阶段, ms）"),
                                  ("full_wall_ms", "全路径 wall（H2D→D2H, ms）")):
                L.append(f"#### {title}")
                L.append("")
                L.append("| 形状 | 中位数 | 跨轮最小 | 跨轮最大 | 跨轮范围 | 样本数 |")
                L.append("|---|---|---|---|---|---|")
                for n in retest["shapes"]:
                    a = data["metrics"][n][metric]
                    L.append(f"| {n} | {fmt(a['overall_median'])} | "
                             f"{fmt(a['cross_round_min'])} | {fmt(a['cross_round_max'])} | "
                             f"{fmt(a['cross_round_range'])} | {a['n_samples']} |")
                L.append("")
        L.append("复测配对胜轮（vs 16x16，负数=更快）：")
        L.append("")
        L.append("| 分辨率 | 指标 | 形状 | 胜/负/平（轮） | 平均差(ms) |")
        L.append("|---|---|---|---|---|")
        for label in retest["bench"]:
            for metric in METRICS:
                for n in retest["shapes"]:
                    if n == "16x16":
                        continue
                    p = retest["pairs"][label][metric]["16x16"][n]
                    L.append(f"| {label} | {metric} | {n} | {p['wins']}/{p['losses']}/{p['ties']} | "
                             f"{fmt(p['mean_diff_ms'])} |")
        L.append("")

    # 6) 局限
    L.append("## 6. 局限")
    L.append("")
    L.append("1. 所有数值为单卡单环境实测的描述性统计（中位数与范围），样本量有限，"
             "未做置信区间 / 显著性检验；「胜轮」仅为配对计数，不等于统计显著。")
    L.append("2. 仅在一块 " + env["gpu"] + f"（CC {env['compute_capability']}，CUDA runtime "
             f"{env['cuda_runtime']}，NVRTC {env['nvrtc_version']}，CuPy {env['cupy']}）上测得，"
             "不同架构/驱动/编译版本结论可能不同。")
    L.append("3. `full_wall_ms` 含 H2D/D2H 拷贝与 stream 同步，受内存带宽与主机调度影响，"
             "形状差异可能被内存传输掩盖；`stage1_event_ms` 更直接反映首阶段形状影响。")
    L.append("4. 计时不含视频编解码；帧数据为脚本生成的固定图样，非真实视频流。")
    L.append("5. 未锁定 GPU 时钟频率，温升/功耗墙可能引入轮间漂移；已用平衡轮换与预热缓解，"
             "但不能完全消除。")
    L.append("6. `horizontal_float` 为 float32 中间量，kernel 与 CPU 累加顺序不同导致逐位差异，"
             "基准脚本同样存在，故不计入逐位判据（仅如实记录）。")
    L.append("7. 逐位校验中的极小尺寸（如 7x9）主要用于验证 halo 反射，与吞吐性能无直接对应。")
    L.append("")

    L.append("## 7. 复现与产物路径")
    L.append("")
    L.append("- 脚本：`frameflow/scripts/c_block_extended.py`")
    L.append("- 内核/数据/参考复用：`frameflow/scripts/abc_experiment.py`（CUDA_SRC 未改动）")
    L.append("- 结果数据：`frameflow/outputs/c_block_extended/results.json`")
    L.append("- 简报：`frameflow/outputs/c_block_extended/brief_zh.md`")
    L.append("- 上轮输出（未覆盖）：`frameflow/outputs/c_block_sweep/`")
    L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-retest", action="store_true", help="跳过单独复测")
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
        "cupy": cp.__version__,
        "ptx_len_bytes": ptx_len,
        "compilation": "NVRTC(in-process) -> PTX compute_89 -> driver JIT -> native sm_120",
        "kernel_reuse": ("device code / gaussian weights / frame data / CPU reference / "
                         "bit diff all reused from abc_experiment.py (CUDA_SRC unchanged)"),
        "note": "All numbers are real CUDA-event / host-wall measurements on this machine.",
    }
    print(f"GPU: {gpu_name} CC {cc} | CuPy {cp.__version__} | PTX {ptx_len}B", flush=True)

    print("--- correctness (bit-exact, tail blocks + boundaries) ---", flush=True)
    corr = verify(funcs, weights)
    print(f"correctness all bit-exact: {corr['all_shapes_bit_exact']} | "
          f"new shapes: {corr['new_shapes_bit_exact']}", flush=True)

    print(f"--- main benchmark ({ROUNDS} rounds x {FRAMES_PER_ROUND} frames, balanced) ---", flush=True)
    bench = benchmark(funcs, weights, SHAPES, ROUNDS, FRAMES_PER_ROUND, WARMUP, BENCH_RES, tag="main")
    pairs = paired_wins(bench, SHAPES, BASELINES, METRICS, ROUNDS)
    selection = select_best(bench, SHAPES, BASELINES, METRICS)
    print(f"selected best new shape: {selection['best']}", flush=True)

    retest = None
    if not args.no_retest:
        shapes_retest = [(bx, by, name) for bx, by, name in SHAPES
                         if name in BASELINES or name == selection["best"]]
        print(f"--- retest ({RETEST_ROUNDS} rounds x {RETEST_FRAMES} frames): "
              f"{[s[2] for s in shapes_retest]} ---", flush=True)
        rb = benchmark(funcs, weights, shapes_retest, RETEST_ROUNDS, RETEST_FRAMES,
                       RETEST_WARMUP, BENCH_RES, tag="retest")
        rp = paired_wins(rb, shapes_retest, BASELINES, METRICS, RETEST_ROUNDS)
        retest = {"shapes": [s[2] for s in shapes_retest], "bench": rb, "pairs": rp}
    else:
        retest = None

    results = {
        "experiment": "C block-shape extended sweep (stage1 only; downstream fixed 16x16)",
        "reproduction_script": "frameflow/scripts/c_block_extended.py",
        "based_on": "frameflow/scripts/c_block_sweep.py",
        "environment": env,
        "parameters": {
            "shapes": shape_meta(),
            "baselines": list(BASELINES),
            "new_shapes": list(NEW_NAMES),
            "downstream_block": [DN_BX, DN_BY],
            "ksize": base.KSIZE,
            "sigma": base.SIGMA,
            "rounds": ROUNDS,
            "frames_per_round": FRAMES_PER_ROUND,
            "warmup": WARMUP,
            "resolutions": [label for (_, _, label) in BENCH_RES],
            "metrics": list(METRICS),
            "retest": None if retest is None else {
                "rounds": RETEST_ROUNDS, "frames_per_round": RETEST_FRAMES,
                "warmup": RETEST_WARMUP, "shapes": retest["shapes"],
            },
            "timing_note": (
                "stage1_event_ms: H2D-done -> first-stage-done (C fused kernel subgraph); "
                "kernel_event_ms: H2D-done -> Sobel-done (all 3 kernels); "
                "full_event_ms: before H2D -> after D2H incl. stream sync; "
                "full_wall_ms: host wall clock over the same region (H2D -> D2H). "
                "NO video decode/encode included."),
            "statistics_note": (
                "Descriptive only: median and cross-round range (min/max of per-round "
                "medians, each over >=16 frames). No claim of statistical significance."),
        },
        "correctness": corr,
        "benchmark": bench,
        "paired_wins": pairs,
        "selection": selection,
        "retest": retest,
        "failure": None,
    }

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    write_brief(os.path.join(args.out, "brief_zh.md"), env, corr, bench, pairs, selection, retest)

    print(f"\nWrote: {args.out}/results.json, brief_zh.md", flush=True)
    print(f"script: {os.path.join(_HERE, 'c_block_extended.py')}", flush=True)


if __name__ == "__main__":
    main()
