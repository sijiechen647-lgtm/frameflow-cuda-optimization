# 证据核验与实验复现

## 1 先核验存档

在仓库根目录运行：

```text
python verify_evidence.py
```

只需Python标准库。它检查代码/证据文件清单，重新计算E1/E2/E3统计，并比较已保存的逐帧哈希；不会运行GPU或写改存档数据。

## 2 环境与工作副本

性能实验需要NVIDIA GPU和兼容CUDA驱动、Python、CuPy、NumPy、OpenCV，以及含libx264的FFmpeg。原存档记录：RTX 5060 Laptop GPU、CuPy 13.6.0、视频实验OpenCV 4.13.0；NVRTC编译compute_89 PTX。根据本机CUDA版本安装相容CuPy，其他GPU的绝对性能不保证一致。主实验不要求nvcc/CMake重新构建。

在新的仓库克隆目录执行下列命令。不要在evidence/中写入任何重测结果。仓库不包含大型视频和本地conda/vcpkg依赖。

## 3 E1与E2

```text
python scripts/abc_experiment.py --out outputs/recheck_frontend
python scripts/abc_aggregate.py outputs/recheck_frontend
python scripts/backend_compare.py --out outputs/recheck_backend
```

E1：30次预热、5轮、每配置4帧，固定16×16。
E2：20次预热、5轮、每配置16帧，固定C前端16×16。它使用默认FMA，校验以同次GPU base为参考，F没有blur副输出校验。

backend_compare.py本次只增加--out与已有结果保护，核函数和计时逻辑未改。backend_optimization.py是另一套关闭FMA的历史协议，默认输出也改为独立reruns目录；它不生成PPT中的E2数字。

## 4 E3完整视频

FFmpeg可执行文件应位于PATH，或将命令中的ffmpeg替换为本机绝对路径。生成器不在计时窗口内运行。

```text
python scripts/gen_longrun_video.py --output data/longrun_deterministic_1080p30_1800f.mp4 --ffmpeg ffmpeg --frames 1800 --fps 30 --qp 0
python outputs/integrated_4k/gen_4k_video.py --output outputs/integrated_4k/source_4k.mp4 --ffmpeg ffmpeg --frames 1800 --fps 30 --qp 0
python outputs/factorial_2x2/factorial_2x2.py --res 1080p --stage validate
python outputs/factorial_2x2/factorial_2x2.py --res 1080p --stage rounds --mode with_encode --round-start 1 --round-end 4
python outputs/factorial_2x2/factorial_2x2.py --res 1080p --stage rounds --mode no_encode --round-start 1 --round-end 4
python outputs/factorial_2x2/factorial_2x2.py --res 1080p --stage finalize
```

4K重复最后四条命令，将--res 1080p改为--res 4k。每个工作副本内同一个rounds阶段只执行一次；若中断，确认已保存轮次后用round-start/round-end续跑，不要重复追加同轮结果。需要全新重复测量时另建工作副本。

四格均采用相同pinned暂存和wall-clock区间。含编码模式包括writer flush。每格30帧预热、4轮循环顺序、每轮1800帧。源片是确定性合成视频，不是自然视频集合。

原runner在存在conda-cpp/Library/bin/ffmpeg.exe时额外做FFmpeg独立读回，否则仍执行OpenCV读回与逐帧哈希。仓库不附该二进制；如需完全相同的额外读回检查，可在新工作副本中配置该路径。此差异不进入性能计时。

## 5 证据位置

evidence/manifest.json记录文件身份；E1/E2/E3各自source/和protocol.json说明对应入口。旧backend目录历史上混放两版，已分为E2_backend_compare与history_backend_fmad_off。所有汇报主数据都有自己的统计和正确性记录，不跨版本借用验证。

本次新增E5完整单帧组合的GPU测量；E1–E4仍为历史记录，E3视频未重测，也没有重新执行全部视频读回。上游引用：https://github.com/TD1171/FrameFlow/tree/b41ab80 。本地新增代码由本仓库提供。


## E5 新增完整单帧组合实验

在仓库根目录运行：

```text
python scripts/whole_chain_experiment.py --out outputs/recheck_whole_chain
```

输出目录必须不存在。脚本复用E3的CUDA核代码和launch配置，比较原算子、只改灰度与水平高斯、只改垂直高斯与Sobel、两组合并。单stream、单组中间缓冲、100次预热、8轮循环次序。驻留GPU的计算链计时为每轮64次串行执行的event平均值，再取跨轮中位数；含传输wall每轮16次，取轮内及跨轮中位数。输入为固定随机帧，不含视频编解码，不使用双缓冲。

E5实测在evidence/E5_whole_chain/results.json，记录采集时间、环境、每轮值、两类计时窗口和7个尺寸的逐位一致性检查。采用同次原GPU链为参考，不声称新增CPU参考。E3视频联合加速比由已有四格秒数直接计算，没有用E5预测视频吞吐。


## 原生 C++ 可选构建

主结果使用上面的NVRTC入口。若另外构建原生CLI，需要CMake、C++编译器、CUDA Toolkit及带videoio的OpenCV。

```text
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89 -DOpenCV_DIR=<OpenCV的CMake配置目录>
cmake --build build --config Release
```

架构89加PTX对应本地历史构建；支持sm_120的工具链也可自行配置120。不要把新构建的性能与存档NVRTC数字直接混比。
