# CS217 A5 · Report answers

## Validation

The four regular tests passed for 16,384, 30,000, 1,000,000, and
16,384 output elements, respectively. The rectangular case exercises
partial tiles along M, N, and K. The sanitizer test passed for all
2,145 elements and reported zero errors. I used sanitizer for memory
checking and collected performance data in regular runs.

## Q1. cuTile vs. CUDA
I built A3 with make sgemm-tiled on the same Colab A100 and used its
default 16 x 16 x 16 tiling. For each N below I ran ./sgemm-tiled N
from A3 and python main.py N from A5. The A5 default was 64 x 64 x 32.
All four sizes passed verification with both implementations.

| Matrix dimension | A3 CUDA (ms) | A5 cuTile (ms) | A3 / A5 | Faster in this run |
| --- | --- | --- | --- | --- |
| 512 | 0.231 | 0.1362 | 1.70 | cuTile, 1.70x |
| 1024 | 0.700 | 0.7916 | 0.88 | CUDA, 1.13x |
| 2048 | 3.913 | 4.4831 | 0.87 | CUDA, 1.15x |
| 4096 | 34.931 | 30.2182 | 1.16 | cuTile, 1.16x |

A3 measures elapsed time around one basicSgemm call and
cudaDeviceSynchronize(). I multiplied the reported seconds by 1,000.
Allocation, transfers, and reference verification were timed outside
that interval. A5 reports a median kernel time separately from its
first call, which includes compilation. The ratios compare these
reported times and reflect the different timing methods. Throughput
for an M x K by K x N multiply is 2*M*N*K / (time_ms * 1e6) GFLOP/s.

Each element of A is logically requested once per output tile column,
giving ceil(N / BLOCK_N) requests. Each element of B is requested once
per output tile row, giving ceil(M / BLOCK_M) requests. For these
square cases A3 requests each input element 32, 64, 128, and 256
times, while A5 requests it 8, 16, 32, and 64 times. The larger output
tile gives 4x fewer logical input requests across blocks. Cache hits
can serve some requests. The measured winner varies with size because
the tile shape also changes the number of blocks, work per block, and
resource use. Q2.2 examines the generated instructions at equal tiles.

## Q2.1. cuTile block sizes
I ran python main.py 2048 --block-m BM --block-n BN --block-k BK
three times per shape. Each run verified all 4,194,304 output values.
I took the arithmetic mean of the three reported median kernel times.

| Tile shape | Blocks | Run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Mean (ms) |
| --- | --- | --- | --- | --- | --- |
| 16 x 16 x 16 | 16384 | 17.6712 | 17.6737 | 17.6620 | 17.6690 |
| 32 x 32 x 32 | 4096 | 8.2652 | 8.2099 | 8.2253 | 8.2335 |
| 64 x 64 x 32 | 1024 | 4.0182 | 4.0172 | 4.0202 | 4.0185 |
| 128 x 128 x 32 | 256 | 5.9709 | 4.7519 | 4.7432 | 5.1553 |
| 128 x 64 x 32 | 512 | 3.4749 | 2.7059 | 2.7085 | 2.9631 |
| 64 x 128 x 32 | 512 | 3.4908 | 2.7233 | 2.7218 | 2.9786 |

The fastest mean was 128 x 64 x 32, about 1.36x as fast as the
default. The two rectangular shapes were within about 0.5%. The
slowest was 16 x 16 x 16. The 128 x 128 tile accumulates 16,384
values per block, twice as many as 128 x 64 and four times as many
as 64 x 64. More live accumulator values can increase register
pressure and reduce the number of resident blocks per SM. At 2048,
the largest tile also launches 256 blocks versus 512 for the
rectangular tiles. On the A30's 56 SMs, these grids would provide
about 4.6 and 9.1 blocks per SM over the entire run, respectively.
Actual occupancy and register usage were not measured. All three
shapes with a 128-wide dimension had a slower first recorded run.
I kept those runs in the mean and the ranking held in runs 2 and 3.

## Q2.2. SASS at matching 16 x 16 x 16 tiles
From A5 I ran:

```bash
python main.py 1024 --block-m 16 --block-n 16 --block-k 16 --dump dump
cuobjdump -sass dump/*.cubin > cutile.sass
```

From A3 I ran:

```bash
cuobjdump -sass sgemm-tiled > cuda.sass
```

I counted static opcode mnemonics in the SASS, including predicated
instructions and matching the full mnemonic before any dot suffix.
For example, LDGSTS was counted separately from LDG.

| Opcode | A3 CUDA | A5 cuTile |
| --- | --- | --- |
| LDG | 2 | 0 |
| STS | 2 | 2 |
| LDGSTS | 0 | 8 |
| LDS | 20 | 112 |
| BAR | 2 | 9 |
| FFMA | 16 | 128 |
| FMUL | 0 | 0 |
| FADD | 0 | 8 |
| HMMA | 0 | 0 |

A3 stages input with separate LDG and STS instructions, with a
register intermediate. cuTile emits LDGSTS, which can move data
asynchronously from global to shared memory. Both use LDS to read
shared memory and FFMA for fused FP32 multiply-adds. cuTile also
emits FADD. Neither has an HMMA instruction in this comparison, so
these dumps provide no evidence of a Tensor Core arithmetic peak
advantage. Static instructions can execute repeatedly in loops,
and their counts alone do not give executed operations or throughput.

Equal output tile sizes imply equal logical input reuse here.
cuTile's staging strategy can affect performance, but Q1 also
changes the cuTile tile sizes to 64 x 64 x 32. These SASS counts
cannot isolate how much staging or tile size contributed in Q1.

## Q3. Reflection
In A3 I worked at the thread level. Each thread computes its
indices, stages input into shared memory, synchronizes with other
threads, and accumulates its output value. The cuTile kernel works
at the block level. It selects an output tile, loads A and B with
zero padding, accumulates the tile with ct.mma, and stores through
ct.store. The compiler handles thread mapping, staging, and the
required synchronization. The cuTile kernel body has 11 nonblank,
noncomment source lines when I exclude its decorator and signature.
I did not record an equivalent A3 source line count or comparable
implementation times.

I started A5 with the kernel already filled in, so my time went
into reviewing, running, and benchmarking it. The setup problems I
debugged were a Colab virtual environment that failed to bootstrap
pip, a CUDA 13.0 system toolkit that needed the packaged TileIR
compiler, and a path with spaces that needed quoting. I used the
rectangular test and Compute Sanitizer to exercise edge handling.
I would still choose CUDA when I need direct control of thread
mapping, the shared-memory layout, or where synchronization occurs.
