# CNN inference

Forward inference of a small, fixed convolutional neural network on a batch of
images: six 3x3 convolution layers with ReLU and 2x2 max pooling, then two fully
connected layers that produce 10 logits per image. The images and the weights are
generated from a seed. `harness/cnn.h` gives the exact architecture, the memory
layout of the inputs and the weights, and the operations of every layer.

## Build, run, verify

On Bender:

```
make
./bench --batch 4096 --seed 1 --output out.bin
./verify out.bin tests/golden_batch4096_seed1.bin
```

`tests/golden_batch256_seed1.bin` is a smaller check (`--batch 256`). The graded size
is `--batch 4096`.

`bench` prints one line, `TIME_MS: <milliseconds>`, on stdout, and writes the logits
and the predicted class of every image to the output file. Everything else goes to
stderr.

`verify` compares two result files. The logits must match the float reference: the
largest difference, divided by the root mean square of all reference logits, must be
at most 3e-4. This tolerance allows floating-point sums to be computed in any order.
Each predicted class must match the reference, except for images whose two largest
reference logits are so close that the tolerance allows either. `verify` prints the
largest error and the number of class mismatches, and exits with 0 on pass.

Pick an idle GPU, for example `export CUDA_VISIBLE_DEVICES=0`. Run `nvidia-smi` first
to see whether someone else is using it, because shared GPUs make timings noisy.

Profile the program before you change it. You should use Nsight Compute (`ncu`, in
`/usr/local/cuda/bin`), which reports the details of each kernel, such as its memory
throughput and occupancy.

## What you may change

- `src/` is yours. You can edit, add, split or rewrite files there. The only
  requirement is that it defines `infer()` exactly as declared in `harness/cnn.h`.
- `src/flags.mk` holds your compiler flags (`NVCCFLAGS`). Every `.cu` and `.cpp` file
  in `src/` is compiled with `nvcc`. `-arch=sm_80` is always added. Options that link
  libraries, add include paths or pass options to the linker are ignored. Options for
  the host compiler are limited to `-Xcompiler` with `-fopenmp`, `-O1`, `-O2`, `-O3`,
  `-march=native` or `-mtune=native`. The build prints any option it ignores.
- No libraries: every layer, including the convolutions and the fully connected
  layers, must be your own CUDA code. cuDNN, cuBLAS and the other libraries listed in
  the top-level README are not permitted, and the nightly build checks for them.
- `harness/` and the `Makefile` belong to the course staff. The nightly build replaces
  them with the official copies, so any changes you make there are lost.

The time measured is the single call to `infer()`. It includes any data conversion,
memory allocation and host-device copies inside it. Generating the images and the
weights, file output and an earlier small warm-up call are not timed. The weights
differ from seed to seed, and the warm-up call uses different images and weights.

## How it is graded

Every night, your repository is cloned and built. The build is then:

- **checked for correctness** on hidden seeds and several batch sizes, including a
  single image and batches of odd sizes.
- **timed** with `--batch 4096` on hidden seeds.

An incorrect result is not ranked, however fast it is.
