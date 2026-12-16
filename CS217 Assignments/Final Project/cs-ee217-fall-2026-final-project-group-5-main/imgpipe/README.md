# Image pipeline

A sequence of RGB frames goes through a fixed pipeline: grayscale, a 13 x 13 blur,
Sobel gradient magnitude, and histogram equalization of the gradient. A summary is
also produced for each frame. Every stage is defined exactly, in integer arithmetic,
in `harness/imgpipe.h`.

## Build, run, verify

On Bender:

```
make
./bench --frames 800 --width 1280 --height 720 --seed 1 --output out.bin
./verify out.bin tests/golden_f800_1280x720_seed1.bin
```

`tests/golden_f20_1280x720_seed1.bin` is a quicker check (`--frames 20`).

`bench` prints one line, `TIME_MS: <milliseconds>`, on stdout, and writes a result
file. Everything else goes to stderr. The result file holds a hash of every output
frame and every frame summary.

`verify` compares two result files exactly. The stages use only integer arithmetic,
so a correct program reproduces the reference output bit for bit, whatever order it
does the work in. When frames differ, `verify` tells you how many, and whether the
gradient histogram (stages 1 to 3) already differs.

To see which pixels differ, write the frames themselves with `--dump`, from your
build and from the original code, and compare the two dumps:

```
./bench --frames 2 --width 1280 --height 720 --seed 1 --output a.bin --dump a.raw
./verify --raw a.raw b.raw
```

Pick an idle GPU, for example `export CUDA_VISIBLE_DEVICES=0`. Run `nvidia-smi` first
to see whether someone else is using it, because shared GPUs make timings noisy.
Other users' jobs may leave only a little GPU memory free.

Profile the program before you change it. You should use Nsight Compute (`ncu`, in
`/usr/local/cuda/bin`), which reports the details of each kernel, such as its memory
throughput and occupancy.

## What you may change

- `src/` is yours. You can edit, add, split or rewrite files there. The only
  requirement is that it defines `process()` exactly as declared in
  `harness/imgpipe.h`.
- `src/flags.mk` holds your compiler flags (`NVCCFLAGS`). Every `.cu` and `.cpp` file
  in `src/` is compiled with `nvcc`. `-arch=sm_80` is always added. Options that link
  libraries, add include paths or pass options to the linker are ignored. Options for
  the host compiler are limited to `-Xcompiler` with `-fopenmp`, `-O1`, `-O2`, `-O3`,
  `-march=native` or `-mtune=native`. The build prints any option it ignores.
- No libraries: every stage of the pipeline must be your own CUDA code. NPP and the
  other libraries listed in the top-level README are not permitted, and the nightly
  build checks for them.
- `harness/` and the `Makefile` belong to the course staff. The nightly build
  replaces them with the official copies, so any changes you make there are lost.

The time measured is the single call to `process()`. It includes any memory
allocation and host-device copies inside it. Input generation, hashing, file output
and an earlier small warm-up call are not timed.

## How it is graded

Every night, your repository is cloned and built. The build is then:

- **checked for correctness** on hidden seeds and several frame counts and sizes,
  including odd sizes and very small images. Every frame must match exactly.
- **timed** with `--frames 800 --width 1280 --height 720` on hidden seeds.

An incorrect result is not ranked, however fast it is.
