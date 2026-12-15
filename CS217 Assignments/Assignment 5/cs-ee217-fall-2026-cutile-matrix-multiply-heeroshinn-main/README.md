# CS217 A5 · Tiled Matrix Multiplication with cuTile

I tested a tile-based Python implementation of matrix multiplication against
my A3 CUDA tiled kernel on a Colab NVIDIA A100-SXM4-40GB. Each cuTile block
computes one output tile. It loads tiles of A and B, accumulates their products
with `ct.mma`, and stores the tile of C. Zero-padded loads and bounded stores
handle matrix dimensions that leave partial tiles.

## Results at a glance

- **Correctness.** Square, rectangular, and custom-tile tests passed. Compute
  Sanitizer reported **0 errors** on the 33 × 17 by 17 × 65 edge case.
- **Q1 comparison.** Default cuTile was faster at 512 and 4096 in these runs.
  A3 CUDA was faster at 1024 and 2048.
- **Q2 tile sweep.** At 2048, **128 × 64 × 32** had the fastest mean at
  **2.9631 ms**, about **1.36×** as fast as the default. The flipped rectangular
  shape was within 0.5%.
- **SASS.** At matching 16 × 16 × 16 tiles, CUDA used separate `LDG` and
  `STS` instructions. cuTile emitted `LDGSTS` for direct global-to-shared
  copies. Both emitted `FFMA`, and neither dump contained `HMMA`.

| Square dimension | A3 CUDA (ms) | A5 cuTile (ms) | A3 / A5 |
| ---: | ---: | ---: | ---: |
| 512 | 0.231 | 0.1362 | 1.70× |
| 1024 | 0.700 | 0.7916 | 0.88× |
| 2048 | 3.913 | 4.4831 | 0.87× |
| 4096 | 34.931 | 30.2182 | 1.16× |

![Q1 matrix multiplication timing on the Colab A100](plots/q1_kernel_time.png)

A3 uses a single synchronized launch time. A5 reports the median kernel time
separately from compilation. The ratios use the reported times. See
[A5Report.md](A5Report.md) for raw Q2 timings, opcode counts, and answers to
the course questions. [A5Report.txt](A5Report.txt) is the plain-text version.
[REPORT.md](REPORT.md) is the original course template.

## Files

| File | Purpose |
| --- | --- |
| `tilemm.py` | Tile-based kernel and launch grid |
| `main.py` | Generates inputs, verifies output, times the kernel, and dumps compiled code |
| `requirements.txt` | Course Python dependencies |
| `plots/q1_kernel_time.png` | Q1 benchmark plot |
| `A5Report.md` and `A5Report.txt` | Validation results and course question answers |

## Reproduce the results on Colab

Keep Assignment 3 and Assignment 5 in the same checkout. In Colab, select an
**A100** runtime. The run reported here used driver 580.82.07, Python 3.13.18,
and system CUDA 13.0. Exact Python package versions from that run were
unrecorded. A fresh run can capture its versions with `pip freeze`.

### 1. Check the runtime and install dependencies

Paste the absolute paths from the Colab Files sidebar. Run these commands
in a code cell.

```python
from pathlib import Path

a5 = Path("/content/PATH_TO_A5")
a3 = Path("/content/PATH_TO_A3")
py = "/content/a5-venv/bin/python"

!nvidia-smi
!python --version
!nvcc --version
!python -m venv --without-pip /content/a5-venv
!python -m pip --python "$py" install "cuda-tile[tileiras]>=1.8" cupy-cuda13x numpy
!python -m pip --python "$py" freeze
```

The `tileiras` extra provides the TileIR compiler for this runtime. The
`--without-pip` setup uses Colab's existing pip because the default venv
bootstrap failed in the recorded session.

### 2. Verify the kernel

```python
main = str(a5 / "main.py")
! "$py" "$main" 128
! "$py" "$main" 120 201 250
! "$py" "$main"
! "$py" "$main" 128 --block-m 32 --block-n 64 --block-k 16
! TILEMM_NO_GUARD=1 compute-sanitizer "$py" "$main" 33 17 65
```

The expected element counts are 16,384, 30,000, 1,000,000, 16,384, and
2,145. The last run should also report `ERROR SUMMARY: 0 errors`.
Use regular runs for performance measurements.

### 3. Run Q1 and regenerate the plot

Build A3 with the default CUDA tile size and run both kernels on the same
GPU. The A3 4096 verification took over 14 minutes in the recorded session.

```python
!make -C "$a3" sgemm-tiled
a3_exe = str(a3 / "sgemm-tiled")
sizes = [512, 1024, 2048, 4096]

for n in sizes:
    print(f"\nMatrix dimension {n}", flush=True)
    ! "$a3_exe" {n}
    ! "$py" "$main" {n}
```

Check `TEST PASSED` for each run. Multiply A3's `Launching kernel` time
in seconds by 1,000 and record A5's median `Kernel time` in milliseconds.
Speedup is A3 time divided by A5 time. Throughput in GFLOP/s is
`2 * M * N * K / (time_ms * 1e6)`.

```python
import matplotlib.pyplot as plt

# Recorded values. Replace these with your measurements for a new run.
cuda_ms = [0.231, 0.700, 3.913, 34.931]
cutile_ms = [0.1362, 0.7916, 4.4831, 30.2182]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sizes, cuda_ms, "o-", label="A3 CUDA, single synchronized launch")
ax.plot(sizes, cutile_ms, "s-", label="A5 cuTile, median")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(sizes, labels=[str(n) for n in sizes])
ax.set(xlabel="Square matrix dimension", ylabel="Time (ms)",
       title="Tiled matrix multiplication on the Colab A100")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
plot = a5 / "plots" / "q1_kernel_time.png"
plot.parent.mkdir(exist_ok=True)
fig.savefig(plot, dpi=180)
plt.show()
```

### 4. Reproduce the Q2 tile sweep

```python
import re
import subprocess
from statistics import mean

shapes = [(16,16,16), (32,32,32), (64,64,32),
          (128,128,32), (128,64,32), (64,128,32)]

for bm, bn, bk in shapes:
    times = []
    for _ in range(3):
        output = subprocess.check_output(
            [py, main, "2048", "--block-m", str(bm),
             "--block-n", str(bn), "--block-k", str(bk)],
            text=True,
        )
        timing = re.search(r"Kernel time:\s+([\d.]+)\s+ms", output)
        if "TEST PASSED 4194304" not in output or timing is None:
            raise RuntimeError(output)
        times.append(float(timing.group(1)))
    print((bm, bn, bk), times, f"mean {mean(times):.4f} ms", flush=True)
```

### 5. Reproduce the Q2 SASS comparison

```python
import tempfile

scratch = Path(tempfile.mkdtemp(prefix="a5-sass-"))
dump = scratch / "dump"

subprocess.run(
    [py, main, "1024", "--block-m", "16", "--block-n", "16",
     "--block-k", "16", "--dump", str(dump)],
    check=True,
)
cubins = sorted(dump.glob("*.cubin"))
if not cubins:
    raise RuntimeError(f"No cuTile binaries in {dump}")

opcodes = ("LDG", "STS", "LDGSTS", "LDS", "BAR", "FFMA", "FMUL", "FADD", "HMMA")
for label, binaries in {"cuda": [a3_exe], "cutile": cubins}.items():
    sass = subprocess.check_output(["cuobjdump", "-sass", *binaries], text=True)
    (scratch / f"{label}.sass").write_text(sass)
    instructions = re.findall(
        r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9]*)\b",
        sass, re.MULTILINE,
    )
    print(label, {op: instructions.count(op) for op in opcodes})
```

These are static opcode counts. Loops and predication affect how many times
an instruction executes. The temporary dumps stay outside the checkout.
