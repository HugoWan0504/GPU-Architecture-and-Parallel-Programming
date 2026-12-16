// Benchmark driver. Course staff owned.
// Usage: ./bench --n N --rhs M --iters K --seed S --output out.bin [--kind 0|1|2]
#include "common.h"
#include "cuda_check.h"
#include <chrono>
#include <cuda_runtime.h>
#include <string>

static void usage() {
    std::fprintf(stderr, "usage: bench --n N --rhs M --iters K --seed S --output FILE [--kind 0|1|2]\n");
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
    int n = 0, nrhs = 0, iters = 0, kind = 0;
    unsigned long long seed = 1;
    const char* output = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 >= argc) usage();
        if (a == "--n") n = std::atoi(argv[++i]);
        else if (a == "--rhs") nrhs = std::atoi(argv[++i]);
        else if (a == "--iters") iters = std::atoi(argv[++i]);
        else if (a == "--seed") seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--kind") kind = std::atoi(argv[++i]);
        else if (a == "--output") output = argv[++i];
        else usage();
    }
    if (n <= 0 || nrhs <= 0 || iters <= 0 || kind < 0 || kind > 2 || !output) usage();

    preflight();

    // Untimed warm-up on a small, unrelated problem (excludes CUDA context creation).
    {
        std::vector<Entry> wa;
        std::vector<double> wb, wx, wr;
        harness::generate_matrix(500, 0, seed + 0x9E3779B9ull, wa);
        harness::generate_rhs(500, 1, seed + 0x9E3779B9ull, wb);
        wx.resize(500);
        wr.resize(2);
        Problem wp = {500, (int64_t)wa.size(), 1, 2};
        solve(wp, wa.data(), wb.data(), wx.data(), wr.data());
        check_cuda("in the warm-up call to solve()");
    }

    std::vector<Entry> A;
    std::vector<double> B;
    harness::generate_matrix(n, kind, seed, A);
    harness::generate_rhs(n, nrhs, seed, B);
    std::vector<double> X((size_t)n * nrhs, 0.0), resid((size_t)iters * nrhs, 0.0);
    Problem p = {n, (int64_t)A.size(), nrhs, iters};

    auto t0 = std::chrono::steady_clock::now();
    solve(p, A.data(), B.data(), X.data(), resid.data());
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    check_cuda("in solve()");

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    harness::FileHeader h;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, "SPSOLVE1", 8);
    h.n = n;
    h.nrhs = nrhs;
    h.iters = iters;
    h.kind = kind;
    h.seed = seed;
    h.nnz = p.nnz;
    if (!harness::write_output(output, h, X.data(), resid.data())) {
        std::fprintf(stderr, "cannot write %s\n", output);
        return 1;
    }
    std::fprintf(stderr, "n=%d nnz=%lld rhs=%d iters=%d kind=%d seed=%llu final residual[0]=%.6e\n", n,
                 (long long)p.nnz, nrhs, iters, kind, seed, resid[iters - 1]);
    std::printf("TIME_MS: %.3f\n", ms);
    return 0;
}
