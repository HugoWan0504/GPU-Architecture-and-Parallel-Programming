// Benchmark driver. Course staff owned.
// Usage: ./bench --n N --degree D --chain L --sources K --seed S --output out.bin [--kind 0|1]
#include "common.h"
#include "cuda_check.h"
#include <chrono>
#include <cuda_runtime.h>
#include <string>

static void usage() {
    std::fprintf(stderr,
                 "usage: bench --n N --degree D --chain L --sources K --seed S --output FILE [--kind 0|1]\n"
                 "       (1 <= n, 0 <= degree, 0 <= chain <= n, 1 <= sources)\n");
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
    long long n = 0, degree = -1, chain = -1, nsrc = 0;
    int kind = 0;
    unsigned long long seed = 1;
    const char* output = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 >= argc) usage();
        if (a == "--n") n = std::atoll(argv[++i]);
        else if (a == "--degree") degree = std::atoll(argv[++i]);
        else if (a == "--chain") chain = std::atoll(argv[++i]);
        else if (a == "--sources") nsrc = std::atoll(argv[++i]);
        else if (a == "--seed") seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--kind") kind = std::atoi(argv[++i]);
        else if (a == "--output") output = argv[++i];
        else usage();
    }
    if (n <= 0 || n > (1 << 30) || degree < 0 || degree > 1000 || chain < 0 || chain > n || nsrc <= 0 ||
        nsrc > 4096 || kind < 0 || kind > 1 || !output)
        usage();

    preflight();

    // Untimed warm-up on a small, unrelated problem (excludes CUDA context creation).
    {
        std::vector<Edge> we;
        std::vector<int32_t> ws, wl;
        harness::generate_graph(1000, 8, 20, seed + 0x9E3779B9ull, we);
        harness::generate_sources(1000, 2, 0, seed + 0x9E3779B9ull, we, ws);
        wl.resize(2 * 1000);
        std::vector<Summary> wsum(2);
        Problem wp = {1000, (int64_t)we.size(), 2};
        bfs(wp, we.data(), ws.data(), wl.data(), wsum.data());
        check_cuda("in the warm-up call to bfs()");
    }

    std::vector<Edge> E;
    std::vector<int32_t> S;
    harness::generate_graph((int)n, (int)degree, (int)chain, seed, E);
    harness::generate_sources((int)n, (int)nsrc, kind, seed, E, S);
    std::vector<int32_t> level((size_t)n * nsrc, 0);
    std::vector<Summary> summary((size_t)nsrc, Summary{0, 0});
    Problem p = {(int)n, (int64_t)E.size(), (int)nsrc};

    auto t0 = std::chrono::steady_clock::now();
    bfs(p, E.data(), S.data(), level.data(), summary.data());
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    check_cuda("in bfs()");

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    harness::FileHeader h;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, "GRAPHBF1", 8);
    h.n = (int32_t)n;
    h.degree = (int32_t)degree;
    h.chain = (int32_t)chain;
    h.nsrc = (int32_t)nsrc;
    h.kind = kind;
    h.seed = seed;
    h.m = p.m;
    if (!harness::write_output(output, h, summary.data(), level.data())) {
        std::fprintf(stderr, "cannot write %s\n", output);
        return 1;
    }
    std::fprintf(stderr, "n=%lld m=%lld sources=%lld degree=%lld chain=%lld kind=%d seed=%llu "
                 "source 0: reached %d, max level %d\n",
                 n, (long long)p.m, nsrc, degree, chain, kind, seed, summary[0].reached, summary[0].max_level);
    std::printf("TIME_MS: %.3f\n", ms);
    return 0;
}
