// Benchmark driver. Course staff owned.
// Usage: ./bench --frames F --width W --height H --seed K --output out.bin [--dump frames.raw]
#include "common.h"
#include "cuda_check.h"
#include <chrono>
#include <cuda_runtime.h>
#include <string>

static void usage() {
    std::fprintf(stderr,
                 "usage: bench --frames F --width W --height H --seed K --output FILE "
                 "[--dump RAWFILE]\n");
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
    PipeParams p = {0, 0, 0};
    unsigned long long seed = 1;
    const char* output = nullptr;
    const char* dump = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (i + 1 >= argc) usage();
        if (a == "--frames") p.frames = std::atoi(argv[++i]);
        else if (a == "--width") p.width = std::atoi(argv[++i]);
        else if (a == "--height") p.height = std::atoi(argv[++i]);
        else if (a == "--seed") seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--output") output = argv[++i];
        else if (a == "--dump") dump = argv[++i];
        else usage();
    }
    if (p.frames <= 0 || p.width <= 0 || p.height <= 0 || !output) usage();

    preflight();

    // Untimed warm-up on a small, unrelated input (excludes CUDA context creation).
    {
        PipeParams wp = {1, 64, 48};
        std::vector<uint8_t> win((size_t)wp.width * wp.height * 3), wout((size_t)wp.width * wp.height);
        std::vector<FrameSummary> ws(1);
        harness::generate_input(wp, seed + 0x9E3779B9ull, win.data());
        process(wp, win.data(), wout.data(), ws.data());
        check_cuda("in the warm-up call to process()");
    }

    const size_t pixels = (size_t)p.width * p.height;
    std::vector<uint8_t> rgb(pixels * 3 * p.frames), out(pixels * p.frames);
    std::vector<FrameSummary> summary(p.frames);
    harness::generate_input(p, seed, rgb.data());
    std::memset(summary.data(), 0, sizeof(FrameSummary) * p.frames);

    auto t0 = std::chrono::steady_clock::now();
    process(p, rgb.data(), out.data(), summary.data());
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    check_cuda("in process()");

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<harness::FrameRecord> rec(p.frames);
    for (int f = 0; f < p.frames; f++) {
        rec[f].hash = harness::hash_frame(out.data() + pixels * f, pixels);
        rec[f].summary = summary[f];
    }
    if (!harness::write_file(output, harness::make_header("IMGPIPE1", p, seed), rec.data(),
                             sizeof(harness::FrameRecord) * rec.size())) {
        std::fprintf(stderr, "cannot write %s\n", output);
        return 1;
    }
    if (dump && !harness::write_file(dump, harness::make_header("IMGDUMP1", p, seed), out.data(),
                                     out.size())) {
        std::fprintf(stderr, "cannot write %s\n", dump);
        return 1;
    }
    std::fprintf(stderr, "frames=%d width=%d height=%d seed=%llu\n", p.frames, p.width, p.height,
                 seed);
    std::printf("TIME_MS: %.3f\n", ms);
    return 0;
}
