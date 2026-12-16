# Graph search

Breadth-first search from several source vertices on a large directed graph. For every
source, the program finds the level of every vertex (the number of edges on a shortest
path from the source) and a summary per source: how many vertices it reaches, and the
largest level. The graph and the sources are generated from a seed.
`harness/graph.h` gives the input format and the exact definition of the result.

The graph has `n` vertices. Most of them form a random graph with a skewed degree
distribution (R-MAT): a few vertices have very many edges and many have none. The
other `--chain` vertices form a path, linked in both directions, that is attached to
the rest of the graph. The edges are given as an unordered list of
(source, destination) pairs; `harness/common.h` has the generator.

## Build, run, verify

On Bender:

```
make
./bench --n 100000 --degree 16 --chain 1000 --sources 4 --seed 1 --output out.bin
./verify out.bin tests/golden_n100000_s4_seed1.bin
```

`tests/golden_n20000_s4_seed1.bin` is a smaller check (`--n 20000 --degree 16 --chain
200 --sources 4`). The graded size is `--n 2097152 --degree 16 --chain 16384
--sources 8`. To check your code at that size, run the original code once with the
same arguments and keep its output as a golden.

`bench` prints one line, `TIME_MS: <milliseconds>`, on stdout, and writes the levels
and summaries to the output file. Everything else goes to stderr. `--kind 1` chooses
the sources differently: the first source has no outgoing edges, and the last source
repeats an earlier one.

`verify` compares two result files. The levels are unique, so the result must match
exactly: every level of every vertex for every source, and every summary. `verify`
prints the number of mismatched levels and the first one, and exits with 0 on pass.

Pick an idle GPU, for example `export CUDA_VISIBLE_DEVICES=0`. Run `nvidia-smi` first
to see whether someone else is using it, because shared GPUs make timings noisy.

Profile the program before you change it. You should use Nsight Compute (`ncu`, in
`/usr/local/cuda/bin`), which reports the details of each kernel, such as its memory
throughput and occupancy.

## What you may change

- `src/` is yours. You can edit, add, split or rewrite files there. The only
  requirement is that it defines `bfs()` exactly as declared in `harness/graph.h`.
- `src/flags.mk` holds your compiler flags (`NVCCFLAGS`). Every `.cu` and `.cpp` file
  in `src/` is compiled with `nvcc`. `-arch=sm_80` is always added. Options that link
  libraries, add include paths or pass options to the linker are ignored. Options for
  the host compiler are limited to `-Xcompiler` with `-fopenmp`, `-O1`, `-O2`, `-O3`,
  `-march=native` or `-mtune=native`. The build prints any option it ignores.
- No libraries: the graph traversal and the construction of any graph representation
  must be your own CUDA code. Graph libraries such as cuGraph, nvGRAPH and Gunrock, and
  the other libraries listed in the top-level README, are not permitted, and the
  nightly build checks for them.
- `harness/` and the `Makefile` belong to the course staff. The nightly build replaces
  them with the official copies, so any changes you make there are lost.

The time measured is the single call to `bfs()`. It includes building any graph
representation from the edge list, memory allocation and host-device copies inside
it. Graph generation, file output and an earlier small warm-up call are not timed.

## How it is graded

Every night, your repository is cloned and built. The build is then:

- **checked for correctness** on hidden seeds and several graph sizes, path lengths
  and source choices.
- **timed** with `--n 2097152 --degree 16 --chain 16384 --sources 8` on hidden seeds.

An incorrect result is not ranked, however fast it is.
