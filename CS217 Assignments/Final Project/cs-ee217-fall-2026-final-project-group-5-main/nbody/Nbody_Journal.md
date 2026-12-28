# N-body Optimization Journal

**Benchmark:** Colab A100-SXM4 · 16,384 bodies · 20 steps · seed 1

Times are unprofiled `simulate()` measurements. Speedup is relative to
the baseline median. Kernel share comes from the preceding version’s
Nsight Systems GPU Kernel Summary on the same GPU model.

| Version | GPU | Three runs (ms) | Median (ms) | Speedup vs. baseline | Target kernel | GPU kernel share before change |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Baseline | 40GB | 941.226, 888.225, 888.319 | 888.319 | 1.000× | — | — |
| Opt1 | 40GB | 741.224, 736.464, 737.159 | 737.159 | 1.205× | `compute_accelerations` | 57.6% |
| Opt2 | 40GB | 649.740, 643.663, 645.375 | 645.375 | 1.376× | `compute_potential` | 51.7% |
| Opt3 | 40GB | 462.190, 450.202, 450.316 | 450.316 | 1.973× | `compute_accelerations` | 55.9% |
| Opt4 | 80GB | 271.854, 260.114, 260.091 | 260.114 | 3.415× (cross-model) | `compute_potential` | 64.8% |
| Opt5 | 80GB | 209.331, 200.876, 200.332 | 200.876 | 4.422× (cross-model) | `compute_accelerations` | 64.4% |
| Opt6 | 80GB | 206.713, 196.603, 197.313 | 197.313 | 4.502× (cross-model) | `compute_accelerations` | 51.8% |
| Opt7 | 80GB | 142.204, 134.298, 134.341 | 134.341 | 6.612× (cross-model) | `compute_accelerations` + `compute_potential` | 100.0% |
| Opt8 | 40GB | 132.654, 115.582, 115.950 | 115.950 | 7.661× | `compute_interactions` | 100.0% |
| Opt9 | 40GB | 136.019, 112.442, 112.280 | 112.442 | 7.900× | Device buffer allocation | — |
| Opt10 | 40GB | 114.436, 111.956, 110.878 | 111.956 | 7.935× | `compute_interactions` | 100.0% |
| Opt11 | 40GB | 114.284, 102.842, 103.475 | 103.475 | 8.585× | `compute_interactions` | 100.0% |
| Opt12 | 40GB | 105.731, 99.237, 99.973 | 99.973 | 8.886× | `compute_interactions` | 100.0% |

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

## Opt3 — Simplify the acceleration distance calculation

Replaced `pow(dist2, 1.5)` with `dist2 * sqrt(dist2)` in the acceleration
kernel’s inner loop, keeping double precision.
Median simulation time fell **30.2%** from Opt2 on the 40GB A100.

The reusable scripts reproduced Opt3 on the 80GB A100 at **450.868 ms**
median, with zero reported error across all three runs. The preceding
Opt2 trace on that GPU attributed 56.0% of GPU kernel time to
`compute_accelerations`.

## Opt4 — Simplify the potential distance calculation

Replaced `pow(dist2, 0.5)` with `sqrt(dist2)` in the potential kernel’s
inner loop. That kernel took 284.744 ms in the preceding Opt3 trace.
On the 80GB A100, median simulation time fell from 450.868 to 260.114 ms,
a **42.3% reduction (1.733× speedup)** from Opt3. All three runs passed
with zero reported error.

## Opt5 — Reuse the reciprocal across acceleration components

Computed `1.0 / dist3` once per interaction and reused it for the x, y,
and z acceleration updates. In the preceding Opt4 trace,
`compute_accelerations` took 171.548 ms. On the 80GB A100, median
simulation time fell **22.8% (1.295× speedup)** from Opt4.

## Opt6 — Reuse the force scale across acceleration components

Computed `G * source_mass[offset] * inv_dist3` once per interaction
and reused it for the x, y, and z acceleration updates. In the
preceding Opt5 trace, `compute_accelerations` took 91.017 ms.
On the 80GB A100, median simulation time fell from 200.876 to
197.313 ms, a **1.8% reduction (1.018× speedup)** from Opt5.
All three runs passed with zero reported error.

## Opt7 — Fuse acceleration and potential across timesteps

Fused the two pairwise kernels when they use the same particle positions.
After each intermediate position update, one pass computes both the
completed step’s potential energy and the next step’s acceleration.
The fused kernel shares the particle tile, coordinate differences,
and square root. For 20 steps, this reduces the full-size pairwise
passes from 40 to 21, including the initial acceleration-only pass
and the final potential-only pass.
On the 80GB A100, median simulation time fell from 197.313 to
134.341 ms, a **31.9% reduction (1.469× speedup)** from Opt6.
All three runs passed against the golden output with zero reported error.

## Opt8 — Share one reciprocal distance in the fused kernel

Computed `1.0 / sqrt(dist2)` once per particle pair. Potential energy
uses the reciprocal directly, and acceleration uses its cube. This
replaces two divisions with one reciprocal calculation and multiplications.

Median simulation time was **115.950 ms**. All three runs passed against
the golden output with zero reported error.

## Opt9 — Reuse device buffers across timesteps

Moved particle and acceleration buffer allocation into `simulate()`.
The buffers are allocated once and reused across all timesteps.
The interaction kernel and transfer schedule stay the same.

On the 40GB A100, the observed median fell from 115.950 to 112.442 ms,
a **3.0% reduction (1.031× speedup)** from Opt8. All three runs passed
against the golden output with zero reported error.

Nsight Systems confirmed that cudaMalloc and cudaFree each fell 
from 45 calls to 5, while the transfer count stayed at 66.
The observed unprofiled median improved by 3.0% on the 40GB A100.

## Opt10 — Tune the fused kernel’s block size

Swept 256, 128, and 64 threads per block on the 40GB A100. Median times
were 114.064, 111.426, and 112.458 ms, respectively. The 128-thread
configuration had the lowest median in the sweep, 2.3% below the
256-thread control.

A separate 128-thread rerun measured 111.956 ms, 0.4% below the
recorded Opt9 median. All timed runs passed against the golden
output with zero reported error.

## Opt11 — Specialize the fused kernel by output mode

Replaced runtime flags in `compute_interactions` with three compile-time
variants: acceleration only, potential only, and both. The host selects
the variant once per launch, allowing each kernel to omit checks and
arithmetic for outputs it does not compute.

On the 40GB A100, median simulation time fell from 111.956 to 103.475 ms,
a **7.6% reduction (1.082× speedup)** from Opt10. All three timed runs
passed against the golden output with zero reported error.

## Opt12 — Coalesce particle loads with a structure of arrays

Packed positions and masses into contiguous x, y, z, and mass arrays
so neighboring threads load neighboring values when filling shared
memory. Potential energy uses a separate output array, so the host
copies back only that field for the energy sum.

On the 40GB A100, median simulation time fell from 103.475 to 99.973 ms,
a **3.4% reduction (1.035× speedup)** from Opt11. All three runs passed
against the golden output with zero reported error.

In the Nsight traces, combined interaction kernel time fell 16.9%
and GPU transfer time fell 64.1%, with the same 66 copies.
The separate unprofiled benchmark improved 3.4%.


