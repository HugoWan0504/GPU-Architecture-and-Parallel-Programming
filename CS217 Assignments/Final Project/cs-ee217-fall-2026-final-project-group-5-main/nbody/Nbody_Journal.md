# N-body Optimization Journal

**Benchmark:** Colab A100-SXM4 · 16,384 bodies · 20 steps · seed 1

Each row contains three unprofiled `simulate()` runs. Speedup is relative
to the 40GB baseline. Ratios marked cross-model span two A100 variants.
Prior GPU kernel share comes from the preceding version’s Nsight Systems
trace on the indicated GPU model.

| Version | GPU | Three runs (ms) | Median (ms) | Speedup vs. baseline | Target | Prior GPU kernel share |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Baseline | 40GB | 941.226, 888.225, 888.319 | 888.319 | 1.000× | — | — |
| Opt1 | 40GB | 741.224, 736.464, 737.159 | 737.159 | 1.205× | `compute_accelerations` | 57.6% |
| Opt2 | 40GB | 649.740, 643.663, 645.375 | 645.375 | 1.376× | `compute_potential` | 51.7% |
| Opt3 | 40GB | 462.190, 450.202, 450.316 | 450.316 | 1.973× | `compute_accelerations` | 55.9% |
| Opt4 | 80GB | 271.854, 260.114, 260.091 | 260.114 | 3.415× (cross-model) | `compute_potential` | 64.8% |
| Opt5 | 80GB | 209.331, 200.876, 200.332 | 200.876 | 4.422× (cross-model) | `compute_accelerations` | 64.4% |
| Opt6 | 80GB | 206.713, 196.603, 197.313 | 197.313 | 4.502× (cross-model) | `compute_accelerations` | 51.8% |
| Opt7 | 80GB | 142.204, 134.298, 134.341 | 134.341 | 6.612× (cross-model) | Acceleration + potential | 100.0% |
| Opt8 | 40GB | 132.654, 115.582, 115.950 | 115.950 | 7.661× | `compute_interactions` | 100.0% |
| Opt9 | 40GB | 136.019, 112.442, 112.280 | 112.442 | 7.900× | Device buffer allocation | — |
| Opt10 | 40GB | 114.436, 111.956, 110.878 | 111.956 | 7.935× | `compute_interactions` | 100.0% |
| Opt11 | 40GB | 114.284, 102.842, 103.475 | 103.475 | 8.585× | `compute_interactions` | 100.0% |
| Opt12 | 40GB | 105.731, 99.237, 99.973 | 99.973 | 8.886× | `compute_interactions` | 100.0% |
| Opt13 (reverted) | 40GB | 124.416, 114.106, 106.979 | 114.106 | 7.785× | `compute_interactions` | 100.0% |
| Opt14 | 40GB | 99.466, 94.553, 94.620 | 94.620 | 9.388× | `compute_interactions` | 100.0% |
| Opt15 | 40GB | 47.461, 45.059, 44.975 | 45.059 | 19.715× | `compute_interactions` | 100.0% |
| Opt16 | 40GB | 46.143, 42.949, 42.902 | 42.949 | 20.683× | `compute_interactions` | 100.0% |

**Correctness.** Every timed run passed the supplied golden-output check.
The 1,025-body case passed with zero reported error for Opt1 against
Baseline and for Opt2 against Opt1.

## Optimization notes

- **Opt1 · Tile acceleration.** Load each source tile’s positions and
  masses into shared memory for reuse across target threads. Profiled
  acceleration time fell from 495.324 to 343.280 ms (30.7%).

- **Opt2 · Tile potential energy.** Reuse source tiles and accumulate
  each thread’s potential locally before one final write. Profiled
  potential time fell from 370.901 to 266.590 ms (28.1%).

- **Opt3 · Simplify the acceleration distance.** Replace
  `pow(dist2, 1.5)` with `dist2 * sqrt(dist2)` in double precision.
  The 80GB rerun passed all three checks and measured 450.868 ms
  median, providing the same-model reference for Opt4.

- **Opt4 · Simplify the potential distance.** Replace `pow(dist2, 0.5)`
  with `sqrt(dist2)`. The median improved 42.3% from the 80GB Opt3
  rerun. Profiled potential time fell from 284.744 to 94.652 ms.

- **Opt5 · Reuse the reciprocal.** Compute `1.0 / dist3` once per pair
  and multiply all three acceleration components by it. Profiled
  acceleration time fell from 171.548 to 91.017 ms (46.9%).

- **Opt6 · Reuse the force scale.** Compute
  `G * source_mass[offset] * inv_dist3` once per pair and reuse it
  across the three components. Median time improved 1.8% from Opt5.

- **Opt7 · Fuse the two pairwise passes.** After each intermediate
  position update, compute the completed step’s potential and the
  next step’s acceleration together. The fused pass shares tile loads,
  coordinate differences, and the square root. Over 20 steps, the
  number of full-size pairwise passes fell from 40 to 21.

- **Opt8 · Share one reciprocal distance.** Compute `1.0 / sqrt(dist2)`
  once per pair. Potential uses it directly and acceleration uses
  its cube. This replaces two divisions with one reciprocal and
  multiplications.

- **Opt9 · Reuse device buffers.** Allocate particle and acceleration
  buffers once per `simulate()` call. Nsight showed `cudaMalloc` and
  `cudaFree` falling from 45 calls each to 5, with 66 transfers in
  both traces. The observed median improved 3.0% from Opt8.

- **Opt10 · Tune block size.** Sweep 256, 128, and 64 threads per block.
  Their medians were 114.064, 111.426, and 112.458 ms. The 128-thread
  setting was fastest in the sweep. A separate rerun measured 111.956 ms.

- **Opt11 · Specialize kernel modes.** Use compile-time variants for
  acceleration only, potential only, and both. The unprofiled median
  improved 7.6%, while combined kernel time in the separate traces
  rose from 97.881 to 108.073 ms.

- **Opt12 · Coalesce particle loads.** Store positions and masses in
  contiguous field arrays and copy back only the potential array for
  the energy sum. Combined interaction kernel time fell from 108.073
  to 89.804 ms (16.9%). GPU transfer time fell from 4.455 to 1.601 ms
  (64.1%) across the same 66 copies.

- **Opt13 · Unroll full source tiles (reverted).** Split full and
  partial tiles and unroll the full-tile loop by four. All runs
  passed, but the median rose 14.1% from Opt12. Restored Opt12
  and rebuilt before continuing.

- **Opt14 · Use mixed precision for pairwise geometry.** Compute
  coordinate differences from FP64 positions, then use FP32 for the
  squared distance and reciprocal square root. Keep particle state,
  masses, and accumulators in FP64. On the 40GB A100, the median fell
  from 99.973 to 94.620 ms (5.4%, 1.057× over Opt12). All three
  16,384-body runs passed with a maximum relative error of 1.086e-6
  against the 1e-3 tolerance.

- **Opt15 · Cooperate across four lanes per target.** Split each target’s
  source interactions across four CUDA lanes, then combine their partial
  acceleration and potential sums with a two-step shuffle reduction.
  At 16,384 bodies, the grid grew from 128 to 512 blocks. The median fell
  from 94.620 to 45.059 ms, a 52.4% reduction (2.100× speedup) from Opt14.
  All three runs passed with a maximum relative error of 1.086e-6
  against the 1e-3 tolerance.

- **Opt16 · Tune the reduction group to eight lanes.** Increased the
  group from four to eight lanes per target and generalized the shuffle
  reduction to use the configured width. This reduces the source work
  per lane and adds one shuffle step. At 16,384 bodies, the median fell
  from 45.059 to 42.949 ms (4.7%, 1.049× over Opt15). All three runs
  passed with a maximum relative error of 1.086e-6.

## Reproduce a comparison

1. In Colab, record the assigned GPU model with
   `nvidia-smi --query-gpu=name,memory.total --format=csv`.
   Use the same runtime for both versions when measuring a change.
2. From `nbody/`, check out the preceding version and run
   `python profile_nbody.py PREV PREV_MEDIAN_MS /tmp/nbody-prev.json`.
   Supply its unprofiled median for the same GPU model.
3. Apply the change and run
   `python benchmark_nbody.py NEXT /tmp/nbody-prev.json`.
   The script builds the code, verifies all three runs against the
   supplied golden output, and prints a journal row.
4. Profile the candidate separately. Compare absolute GPU kernel and
   transfer times, CUDA API call counts, and the unprofiled simulation
   median. Use Git history to inspect the source diff between versions.