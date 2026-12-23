## N-body results

Colab A100-SXM4-40GB · 16,384 bodies · 20 steps · seed 1
Times are medians of three runs of `simulate()`.

| Version | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 941.226 | 888.225 | 888.319 | 888.319 | 1.000× |
| Opt1 | 741.224 | 736.464 | 737.159 | 737.159 | 1.205× |

### Opt1 — Tile acceleration inputs in shared memory

- **Evidence:** In the baseline Nsight Systems profile,
  `compute_accelerations` accounted for 57.6% of GPU kernel time.
- **Change:** In `nbody/src/nbody.cu`, each block now loads a tile of
  source positions and masses into shared memory for reuse by its
  target threads. The force formula and interaction order are preserved.
- **Result:** Median simulation time fell by 151.160 ms (17.0%).
- **Verification:** All three 16,384-body runs passed against the supplied
  golden output. The 1,025-body run passed against the baseline with
  zero reported error.