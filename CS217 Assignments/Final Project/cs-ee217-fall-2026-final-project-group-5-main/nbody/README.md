# N-body

All-pairs gravitational N-body simulation. Each body feels the softened gravity of
every other body. Velocities and positions are advanced with a fixed time step.
`harness/nbody.h` gives the exact equations.

## Build, run, verify

On Bender:

```
make
./bench --n 131072 --steps 20 --seed 1 --output out.bin
./verify out.bin tests/golden_n131072_steps20_seed1.bin
```

`bench` prints one line, `TIME_MS: <milliseconds>`, on stdout, and writes the final
state to the output file. Everything else goes to stderr. `verify` prints the
errors, then `PASS` or `FAIL`, and exits with 0 on pass.

Pick an idle GPU, for example `export CUDA_VISIBLE_DEVICES=0`. Run `nvidia-smi`
first to see whether someone else is using it, because shared GPUs make timings
noisy.

Profile the program before you change it. You should use Nsight Compute (`ncu`, in
`/usr/local/cuda/bin`), which reports the details of each kernel, such as its memory
throughput and occupancy.

## What you may change

- `src/` is yours. You can edit, add, split or rewrite files there. The only
  requirement is that it defines `simulate()` exactly as declared in
  `harness/nbody.h`.
- `src/flags.mk` holds your compiler flags (`NVCCFLAGS`). Every `.cu` and `.cpp` file
  in `src/` is compiled with `nvcc`. `-arch=sm_80` is always added. Options that link
  libraries, add include paths or pass options to the linker are ignored. Options for
  the host compiler are limited to `-Xcompiler` with `-fopenmp`, `-O1`, `-O2`, `-O3`,
  `-march=native` or `-mtune=native`. The build prints any option it ignores.
- No libraries: the force calculation and every other part of the computation must
  be your own CUDA code. Thrust, CUB, cuBLAS and the other libraries listed in the
  top-level README are not permitted, and the nightly build checks for them.
- `harness/` and the `Makefile` belong to the course staff. The nightly build
  replaces them with the official copies, so any changes you make there are lost.

The time measured is the single call to `simulate()`, including any memory
allocation and host-device copies inside it. Input generation, file output and an
earlier small warm-up call are not timed.

## How it is graded

Every night, your repository is cloned and built. The build is then:

- **checked for correctness** with hidden seeds and several body counts (not only
  131072). The output must match the reference output within the `verify`
  tolerance.
- **timed** with `--n 131072 --steps 20` on hidden seeds.

An incorrect result is not ranked, however fast it is.

`tests/` contains golden outputs made with the original code. You can make more:
build the original code, run it with the arguments you want, and keep the output
file as a golden.
