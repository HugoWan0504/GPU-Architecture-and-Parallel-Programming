# CS/EE217 Final Project

Pick one of the programs below and make it faster on Bender's A30 GPU while
keeping its output correct.

## No libraries: optimize your own CUDA code

The purpose of the project is to optimize CUDA code that your team writes, not to
replace the computation with a call to an optimized library. Every kernel that
performs the computation (for example the force calculation, the blur, the sparse
matrix-vector product, the graph traversal or the convolution) must be your team's own
CUDA code, even where a library would be the usual choice in practice.

Libraries are not permitted. Examples, by category (the list is not complete):

| Category | Examples |
|----------|----------|
| Deep learning | cuDNN, TensorRT |
| Dense linear algebra | cuBLAS, cuSOLVER, MAGMA, CUTLASS |
| Sparse linear algebra | cuSPARSE, AmgX |
| Graph analytics | cuGraph, nvGRAPH, Gunrock |
| Image and signal processing | NPP, cuFFT |
| Parallel algorithms | Thrust, CUB |
| Other | cuRAND, and any other GPU, numerical or third-party library |

Only the following are permitted:

- the CUDA runtime API;
- CUDA's own C++ headers: libcu++ (`<cuda/...>` and `<cuda/std/...>`), cooperative
  groups, and the headers for CUDA's built-in types and intrinsics (for example
  `<cuda_fp16.h>` and `<mma.h>`). The exceptions are `<cuda/buffer>` and
  `<cuda/execution>`, which include CUB and count as a library;
- NVTX, for annotating profiles;
- the C and C++ standard libraries;
- host OpenMP (`-Xcompiler -fopenmp` in `src/flags.mk`).

Anything not named as permitted is not permitted, whether it is linked, included as
headers, or copied into `src/`. The nightly run checks every build. A build that uses
a library gets the status "disallowed library" and is not ranked.

If you use a coding agent, state this rule in its instruction file (for example
`CLAUDE.md` or `AGENTS.md`). An agent asked to make a program faster may introduce a
library without being asked.

## Programs

| Directory | What it computes |
|-----------|------------------|
| `nbody/` | All-pairs gravitational N-body simulation: a fixed number of time steps for a cluster of bodies, plus the final kinetic and potential energy. |
| `imgpipe/` | Image pipeline over a sequence of RGB frames: grayscale, a 13 x 13 blur, Sobel gradient magnitude, histogram equalization, and a summary per frame. |
| `spsolve/` | Conjugate-gradient solver: a fixed number of iterations on a large sparse symmetric positive-definite matrix, for several right-hand sides. |
| `graph/` | Breadth-first search from several source vertices on a large directed graph: the level of every vertex from each source, plus a summary per source. |
| `cnn/` | Inference with a small convolutional neural network: six 3 x 3 convolution layers with ReLU and max pooling, then two fully connected layers, producing the logits and the predicted class of every image in a batch. |

Each directory has the same layout and is used the same way:

```
cd nbody            # or imgpipe, spsolve, graph, cnn
make                # builds ./bench and ./verify
./bench ...         # runs the program; prints TIME_MS: <milliseconds>
./verify out.bin tests/golden_....bin   # checks a result; exits 0 on pass
```

Its README gives the exact arguments, the public test files, and how correctness is
judged.

## Rules

1. Write the name of the program you chose (`nbody`, `imgpipe`, `spsolve`, `graph` or
   `cnn`) in `CODEBASE`. One program is expected. Listing more is optional: put one
   name per line, and each listed program is built, checked and timed separately.
   Programs not listed are not built. Text after `#` on a line is ignored.
2. Change only the `src/` directories of the programs you list. Compiler flags go in
   each program's `src/flags.mk`. Each program's `harness/` directory and `Makefile`
   are replaced with the official copies before every nightly run.
3. Use no libraries. See "No libraries: optimize your own CUDA code" above.

Every night, the course scripts take the latest commit on your repository's default
branch and, for each program listed in `CODEBASE`, check it for libraries, build it,
check it on hidden inputs, time it, and update that program's leaderboard.

Build on Bender with the default toolkit (`/usr/local/cuda`, CUDA 13.4). The Makefiles
always compile for the A30 with `-arch=sm_80`, because Bender's driver cannot run code
built only as PTX by this toolkit. If you build by other means, add that flag yourself.
