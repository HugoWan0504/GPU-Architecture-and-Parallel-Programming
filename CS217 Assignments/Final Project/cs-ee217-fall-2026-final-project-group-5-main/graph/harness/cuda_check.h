// CUDA error checking. Course staff owned; you may include it from src/.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

inline void harness_cuda_fail(cudaError_t err, const char* file, int line) {
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), file, line);
    if (err == cudaErrorUnsupportedPtxVersion || err == cudaErrorNoKernelImageForDevice ||
        err == cudaErrorInvalidPtx || err == cudaErrorJitCompilerNotFound ||
        err == cudaErrorInvalidKernelImage || err == cudaErrorInvalidSource)
        std::fprintf(stderr,
                     "The GPU code in this build cannot run on this GPU. Build every .cu file with\n"
                     "-arch=sm_80 (the Makefile adds it). Bender's driver cannot JIT-compile PTX\n"
                     "produced by CUDA 13.4.\n");
    std::exit(1);
}

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) harness_cuda_fail(err_, __FILE__, __LINE__); \
    } while (0)
