# N-body Optimization Journal

**Benchmark:** Colab A100-SXM4-40GB · 16,384 bodies · 20 steps · seed 1

Times are unprofiled `simulate()` measurements. Speedup is relative to
the baseline median. Kernel share comes from the preceding version’s
Nsight Systems GPU Kernel Summary.

| Version | Three runs (ms) | Median (ms) | Speedup vs. baseline | Target kernel | GPU kernel share before change |
| --- | --- | ---: | ---: | --- | ---: |
| Baseline | 941.226, 888.225, 888.319 | 888.319 | 1.000× | — | — |
| Opt1 | 741.224, 736.464, 737.159 | 737.159 | 1.205× | `compute_accelerations` | 57.6% |
| Opt2 | 649.740, 643.663, 645.375 | 645.375 | 1.376× | `compute_potential` | 51.7% |
| Opt3 | 462.190, 450.202, 450.316 | 450.316 | 1.973× | `compute_accelerations` | 55.9% |

**Correctness.** Every timed run passed against the supplied golden output.
The 1,025-body check also passed with zero reported error for Opt1 against
Baseline and for Opt2 against Opt1.

## Opt1 — Reuse source particles during acceleration

Each block loads source positions and masses into shared memory once per
tile, so its threads can reuse those values while computing acceleration.
The force formula and interaction order stay the same. Profiled
acceleration time fell from 495.324 to 343.280 ms (30.7%).
Median simulation time fell **17.0%** from Baseline.

## Opt2 — Extend tiling to potential energy

Applied the same source-particle reuse to `compute_potential`. Each thread
accumulates its potential locally and writes it once. Profiled potential
time fell from 370.901 to 266.590 ms (28.1%).
Median simulation time fell **12.5%** from Opt1.

## Opt3 — Simplify the distance calculation

Replaced `pow(dist2, 1.5)` with `dist2 * sqrt(dist2)` in the acceleration
kernel’s inner loop, keeping double precision.
Median simulation time fell **30.2%** from Opt2.

The reusable scripts reproduced Opt3 on an A100-SXM4-80GB at **450.868 ms**
median, with zero reported error across all three runs. The preceding
Opt2 profile on that GPU attributed **56.0%** of kernel time to
`compute_accelerations`.