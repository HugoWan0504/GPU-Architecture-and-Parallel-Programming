// Benchmark driver. Course staff owned.
// Usage: ./bench --batch N --seed S --output out.bin
#include "common.h"
#include "cuda_check.h"
#include <chrono>
#include <cuda_runtime.h>
#include <string>

static void usage() {
    std::fprintf(stderr, "usage: bench --batch N --seed S --output FILE\n");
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
    int batch = 0;
    unsigned long long seed = 1;
    const char* output = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 >= argc) usage();
        if (a == "--batch") batch = std::atoi(argv[++i]);
        else if (a == "--seed") seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--output") output = argv[++i];
        else usage();
    }
    if (batch <= 0 || !output) usage();

    preflight();

    // Untimed warm-up on a small, unrelated input (excludes CUDA context creation).
    {
        const int wb = 2;
        std::vector<float> wimg((size_t)wb * kImageChannels * kImageSize * kImageSize), ww, wl(wb * kNumClasses);
        std::vector<int32_t> wc(wb);
        harness::generate_images(wb, seed + 0x9E3779B9ull, wimg.data());
        harness::generate_weights(seed + 0x9E3779B9ull, ww);
        CnnParams wp = {wb};
        infer(wp, wimg.data(), ww.data(), wl.data(), wc.data());
        check_cuda("in the warm-up call to infer()");
    }

    std::vector<float> images((size_t)batch * kImageChannels * kImageSize * kImageSize), weights;
    harness::generate_images(batch, seed, images.data());
    harness::generate_weights(seed, weights);
    std::vector<float> logits((size_t)batch * kNumClasses, 0.0f);
    std::vector<int32_t> classes((size_t)batch, -1);
    CnnParams p = {batch};

    auto t0 = std::chrono::steady_clock::now();
    infer(p, images.data(), weights.data(), logits.data(), classes.data());
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    check_cuda("in infer()");

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    harness::FileHeader h;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, "CNNINFR1", 8);
    h.batch = batch;
    h.classes = kNumClasses;
    h.seed = seed;
    if (!harness::write_output(output, h, logits.data(), classes.data())) {
        std::fprintf(stderr, "cannot write %s\n", output);
        return 1;
    }
    std::fprintf(stderr, "batch=%d seed=%llu logits[0]=%.6e class[0]=%d\n", batch, seed, logits[0], classes[0]);
    std::printf("TIME_MS: %.3f\n", ms);
    return 0;
}
