# FrameFlow 视频边缘检测的 CUDA 并行优化

CUDA operator optimization and double-buffered video processing, based on [TD1171/FrameFlow](https://github.com/TD1171/FrameFlow/tree/b41ab8073f22de32ce21d3e350119ef9a93f78bd).

本项目研究如何减少视频边缘检测中的重复访存与逐帧等待，提高单帧计算和完整视频处理效率。输入依次经过灰度、高斯模糊和 Sobel，输出边缘图。上游已经实现 CUDA 核函数，本项目在其上进行算子改写、双缓冲流水线和受控对照实验。

## 上游与本项目的边界

- **上游基线**：提交 `b41ab8073f22de32ce21d3e350119ef9a93f78bd`，包含原生 C++/CUDA 流水线、naive/separable/shared Gaussian、Sobel、CPU/NPP 对照。
- **本项目增量**：灰度与水平高斯共享加载融合、垂直两行复用、Sobel 寻址改写、双缓冲流水线，以及统一输入/计时的组合实验。
- **性能结果来源**：主要使用 Python/CuPy 调用自定义 CUDA 代码，通过 NVRTC 编译 PTX；不能将这些数字称为原生 C++ CLI 的吞吐。
- 上游历史说明保存在 [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)。本项目保持上游 Git 历史，不把已有实现归为新增工作。

## 主要结果

硬件：RTX 5060 Laptop GPU。单卡、固定随机帧和确定性合成视频；以下均为实测描述性统计。

### 完整单帧 GPU 计算链（E5 新增同场实验）

输入驻留 GPU，单条 CUDA 流串行执行，不含传输及视频编解码。每配置预热100次，8轮循环次序；每轮64次完整计算的 event 平均值，再取跨轮中位数。

| 分辨率 | 原算子 ms | 两组改写合并 ms | 加速比 |
|---|---:|---:|---:|
| 1080p | 0.2047 | 0.1424 | **1.438×** |
| 4K | 0.9653 | 0.6403 | **1.508×** |

两组改写分别是“灰度与水平高斯”和“垂直高斯与Sobel”。加入逐帧上传/下载与同步后，加速比分别缩小到1.099×、1.087×。完整组合直接测量，不由旧分段百分比拼接。

### 完整视频（E3，含解码与编码）

1800帧，四格均使用同样的 pinned 暂存，4轮中位耗时。加速比统一相对“原算子＋逐帧等待”。

| 配置 | 1080p 秒 | 加速比 | 4K 秒 | 加速比 |
|---|---:|---:|---:|---:|
| 原算子＋逐帧等待 | 46.59 | 1.000× | 177.21 | 1.000× |
| 只改算子 | 45.84 | 1.016× | 171.45 | 1.034× |
| 只改流水线 | 32.07 | **1.453×** | 119.21 | **1.487×** |
| 算子＋流水线都改 | 33.31 | **1.398×** | 125.62 | **1.411×** |

联合优化提高了效率，但这组含编码测试中仅改流水线的中位数略好。局部计算与完整视频的加速比来自不同测量窗口，不能相乘。4K 含编码约14–15 fps，尚未达到30 fps。

## 快速核验（不需要 GPU）

```bash
git clone https://github.com/sijiechen647-lgtm/frameflow-cuda-optimization.git
cd frameflow-cuda-optimization
python verify_evidence.py
```

该命令只使用Python标准库：检查文件指纹、重算E1/E2/E3/E5统计，并核对保存的正确性结果。它不重新执行GPU程序，不把核对存档视作独立复现实验。

## 重新运行实验

需要 NVIDIA GPU、兼容驱动、CUDA 12.x NVRTC 运行库、Python/CuPy，以及视频实验使用的 FFmpeg。原测量环境为 Windows，详情见 [REPRODUCE.md](REPRODUCE.md)。

```bash
python -m pip install -r requirements.txt
python scripts/whole_chain_experiment.py --out outputs/recheck_whole_chain
```

`--out` 必须是新的目录。完整视频先生成测试片，再执行校验与计时；所有命令在 [REPRODUCE.md](REPRODUCE.md)。大型视频、环境目录、预编译二进制与课程提交文档不放入仓库。

## 文件导航

| 路径 | 用途 |
|---|---|
| `src/`、`include/` | 原生 C++/CUDA 代码及本地扩展 |
| `scripts/abc_experiment.py` | E1 灰度与水平高斯 A/B/C 实验 |
| `scripts/backend_compare.py` | E2 垂直高斯与 Sobel 对照 |
| `outputs/factorial_2x2/factorial_2x2.py` | E3 完整视频四格实验 |
| `scripts/c_block_extended.py` | E4 线程块选择 |
| `scripts/whole_chain_experiment.py` | E5 完整单帧组合对照 |
| `evidence/` | 冻结 JSON、原始轮次、帧哈希、源代码快照与协议 |
| `verify_evidence.py` | 无GPU的存档验证入口 |

E2采用默认FMA、20次预热的 `backend_compare.py` 版本。较早关闭FMA、30次预热的另一版放在 `evidence/history_backend_fmad_off/`，不能用其正确性证明替代当前E2的检查。E1–E4保留原记录；E5为后续新增实测，E3视频未重测。

## 正确性与局限

E1保存独立CPU参考及A/B/C阶段比较；E2保存同次GPU基线检查，F没有blur副输出检查；E3在1080p和4K各保存四路径1800帧哈希；E5覆盖7个尺寸、13张输入，各改写对原GPU链的四个中间/输出数组无失配。结论限于测试输入与参数。

没有锁定GPU时钟，未用时间线量化纯传输/计算重叠。只有单卡、合成输入、有限轮次，不主张统计显著性或跨设备通用加速。

## 参考资料

1. [FrameFlow 上游项目与基线提交](https://github.com/TD1171/FrameFlow/tree/b41ab8073f22de32ce21d3e350119ef9a93f78bd)
2. [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
3. [NVRTC Documentation](https://docs.nvidia.com/cuda/nvrtc/)
4. [OpenCV Video I/O](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html)
