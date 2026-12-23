import csv
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "frameflow.exe"
VIDEO = ROOT / "data" / "sample_1920x1080_60.mp4"
DLL = ROOT / "conda-cpp" / "Library" / "bin"
CUDA = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")
ENV = os.environ.copy()
ENV["PATH"] = str(DLL) + os.pathsep + str(CUDA) + os.pathsep + ENV.get("PATH", "")


def run(args):
    p = subprocess.run([str(EXE), "--input", str(VIDEO), "--frames", "30", *args],
                       cwd=ROOT, env=ENV, text=True, capture_output=True, check=True)
    text = p.stdout
    def val(label):
        m = re.search(rf"{re.escape(label)}:\s+([0-9.]+) ms", text)
        return float(m.group(1)) if m else None
    return {"kernel_ms": val("Kernel total"), "gpu_total_ms": val("GPU total"),
            "end_to_end_ms": val("End-to-end"), "h2d_ms": val("H2D / D2H"),
            "stdout": text}

results = {"video": str(VIDEO), "frames": 30, "block_sweep": {}, "transfer": {},
           "end_to_end": {}}
for shape in [(16, 16), (32, 8), (32, 16)]:
    key = f"{shape[0]}x{shape[1]}"
    results["block_sweep"][key] = run(["--kernel", "shared", "--block", str(shape[0]), str(shape[1])])
for mode, extra in [("pageable", []), ("pinned", ["--pinned-host"])]:
    results["transfer"][mode] = run(["--kernel", "shared", *extra])
for mode, extra in [("shared", ["--kernel", "shared"]), ("fused", ["--kernel", "fused"]),
                    ("fused_sobel_candidate", ["--kernel", "shared"])]:
    results["end_to_end"][mode] = run(extra)

out = ROOT / "results" / "course_experiments.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(out)
for group, values in results.items():
    if isinstance(values, dict):
        for k, v in values.items():
            if isinstance(v, dict):
                print(group, k, v["kernel_ms"], v["gpu_total_ms"], v["end_to_end_ms"])
