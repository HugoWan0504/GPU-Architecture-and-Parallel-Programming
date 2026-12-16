# Sparse solver

The conjugate-gradient method, run for a fixed number of iterations, on a large sparse
symmetric positive-definite matrix with several right-hand sides. The matrix and the
right-hand sides are generated from a seed. `harness/spsolve.h` gives the input
format and the exact iteration.

## Build, run, verify

On Bender:

```
make
./bench --n 100000 --rhs 2 --iters 40 --seed 1 --output out.bin
./verify out.bin tests/golden_n100000_rhs2_seed1.bin
```

`tests/golden_n20000_rhs2_seed1.bin` is a smaller check (`--n 20000`). The graded
size is `--n 1000000 --rhs 24 --iters 40`. To check your code at that size, run the
original code once with the same arguments and keep its output as a golden.

`bench` prints one line, `TIME_MS: <milliseconds>`, on stdout, and writes the
solutions and residual norms to the output file. Everything else goes to stderr.
`--kind 1` gives a diagonal matrix, and `--kind 2` adds a row coupled to every other
row.

`verify` compares two result files. Results must match the double-precision
reference output: the solution to a relative 1e-9, and every recorded residual norm
to a relative 1e-6. These tolerances allow floating-point sums to be computed in any
order. `verify` prints the largest errors and exits with 0 on pass.

Pick an idle GPU, for example `export CUDA_VISIBLE_DEVICES=0`. Run `nvidia-smi` first
to see whether someone else is using it, because shared GPUs make timings noisy.

Profile the program before you change it. You should use Nsight Compute (`ncu`, in
`/usr/local/cuda/bin`), which reports the details of each kernel, such as its memory
throughput and occupancy.

## What you may change

- `src/` is yours. You can edit, add, split or rewrite files there. The only
  requirement is that it defines `solve()` exactly as declared in
  `harness/spsolve.h`.
- `src/flags.mk` holds your compiler flags (`NVCCFLAGS`). Every `.cu` and `.cpp` file
  in `src/` is compiled with `nvcc`. `-arch=sm_80` is always added. Options that link
  libraries, add include paths or pass options to the linker are ignored. Options for
  the host compiler are limited to `-Xcompiler` with `-fopenmp`, `-O1`, `-O2`, `-O3`,
  `-march=native` or `-mtune=native`. The build prints any option it ignores.
- No libraries: the solver, including the sparse matrix-vector product, must be your
  own CUDA code. cuSPARSE and the other libraries listed in the top-level README are
  not permitted, and the nightly build checks for them.
- `harness/` and the `Makefile` belong to the course staff. The nightly build replaces
  them with the official copies, so any changes you make there are lost.

The time measured is the single call to `solve()`. It includes any data conversion,
memory allocation and host-device copies inside it. Problem generation, file output
and an earlier small warm-up call are not timed.

## How it is graded

Every night, your repository is cloned and built. The build is then:

- **checked for correctness** on hidden seeds and several problem sizes and matrix
  kinds.
- **timed** with `--n 1000000 --rhs 24 --iters 40` on hidden seeds.

An incorrect result is not ranked, however fast it is.
