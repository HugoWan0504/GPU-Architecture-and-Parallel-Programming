# N-body optimization journal

**Benchmark:** Colab A100-SXM4-40GB · 16,384 bodies · 20 steps · seed 1

Each row reports three unprofiled timings of `simulate()`. Speedup is
relative to the baseline median. The GPU kernel time share comes from
the `Time (%)` column in the preceding version's Nsight Systems
CUDA GPU Kernel Summary.

| Version | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) | Speedup vs. baseline | Target kernel | GPU kernel time before change |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Baseline | 941.226 | 888.225 | 888.319 | 888.319 | 1.000× | — | — |
| Opt1 | 741.224 | 736.464 | 737.159 | 737.159 | 1.205× | `compute_accelerations` | 57.6% |
| Opt2 | 649.740 | 643.663 | 645.375 | 645.375 | 1.376× | `compute_potential` | 51.7% |

## Opt1 — Tile acceleration inputs in shared memory

- **Evidence:** `compute_accelerations` was the largest GPU kernel in the
  baseline profile, at 495.324 ms.
- **Change:** Each thread block in `nbody/src/nbody.cu` cooperatively loads
  a tile of source positions and masses into shared memory. Threads reuse
  the tile to compute acceleration for their own target bodies. The force
  formula and interaction order stay the same.
- **Result:** In the first Opt1 profile, acceleration kernel time fell to
  343.280 ms, a 30.7% reduction. Median simulation time fell from
  888.319 ms to 737.159 ms, a 17.0% reduction.
- **Verification:** All three 16,384-body runs passed against the supplied
  golden output. The 1,025-body check passed against the original baseline
  with zero reported error.

## Opt2 — Tile potential-energy inputs in shared memory

- **Evidence:** In the Opt1 profile,
  `compute_potential` was the largest GPU kernel at 370.901 ms.
  `compute_accelerations` took 347.175 ms in the same trace.
- **Change:** Applied shared-memory tiling to `compute_potential` in
  `nbody/src/nbody.cu`. Threads reuse source positions and masses,
  accumulate potential locally, and write the final value once.
  The potential formula and interaction order stay the same.
- **Result:** The latest median was 645.375 ms, down 91.784 ms (12.5%)
  from the recorded Opt1 median. That is 1.142× faster than Opt1
  and 1.376× faster than baseline. Opt2 kernel profiling is pending.
- **Verification:** All three 16,384-body runs passed against the supplied
  golden output with zero reported error. The 1,025-body check against
  Opt1 is pending.