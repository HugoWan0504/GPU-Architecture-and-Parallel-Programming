// Benchmark driver. Course staff owned.
// Usage: ./bench --n N --steps S --seed K --output out.bin
#include "common.h"
#include "cuda_check.h"
#include <chrono>
#include <cuda_runtime.h>
#include <string>

static void usage() {
    std::fprintf(stderr, "usage: bench --n N --steps S --seed K --output FILE\n");
    std::exit(2);
}

static void fail_cuda(const char* what, cudaError_t err) {
    std::fprintf(stderr, "bench: CUDA error %s\n", what);
    harness_cuda_fail(err, __FILE__, __LINE__);
}

static void check_cuda(const char* what) {
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) fail_cuda(what, err);
}

__global__ void preflight_kernel(int* flag) { *flag = 42; }

// Checks that kernels built by this toolchain actually run on this GPU.
static void preflight() {
    int* d_flag = nullptr;
    int h_flag = 0;
    cudaError_t err = cudaMalloc(&d_flag, sizeof(int));
    if (err != cudaSuccess) fail_cuda("initializing the GPU", err);
    preflight_kernel<<<1, 1>>>(d_flag);
    check_cuda("in the harness preflight kernel");
    err = cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess || h_flag != 42) fail_cuda("in the harness preflight kernel", err);
    cudaFree(d_flag);
}

int main(int argc, char** argv) {
    int n = 0, steps = 0;
    unsigned long long seed = 1;
    const char* output = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 >= argc) usage();
        if (a == "--n") n = std::atoi(argv[++i]);
        else if (a == "--steps") steps = std::atoi(argv[++i]);
        else if (a == "--seed") seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--output") output = argv[++i];
        else usage();
    }
    if (n <= 0 || steps <= 0 || !output) usage();

    preflight();

    // Untimed warm-up on a small, unrelated input (excludes CUDA context creation).
    {
        const int wn = 256;
        std::vector<Body> win(wn), wout(wn);
        harness::generate_input(wn, seed + 0x9E3779B9ull, win.data());
        Energy we;
        simulate(harness::make_params(wn, 1), win.data(), wout.data(), &we);
        check_cuda("in the warm-up call to simulate()");
    }

    std::vector<Body> in(n), out(n);
    harness::generate_input(n, seed, in.data());
    SimParams p = harness::make_params(n, steps);
    Energy e = {0.0, 0.0};

    auto t0 = std::chrono::steady_clock::now();
    simulate(p, in.data(), out.data(), &e);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    check_cuda("in simulate()");

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!harness::write_output(output, n, steps, seed, e, out.data())) {
        std::fprintf(stderr, "cannot write %s\n", output);
        return 1;
    }
    std::fprintf(stderr, "n=%d steps=%d seed=%llu kinetic=%.9e potential=%.9e\n", n, steps, seed,
                 e.kinetic, e.potential);
    std::printf("TIME_MS: %.3f\n", ms);
    return 0;
}
