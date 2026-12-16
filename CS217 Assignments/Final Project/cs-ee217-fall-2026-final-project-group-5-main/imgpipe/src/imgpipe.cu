// Image pipeline: grayscale, blur, gradient magnitude, histogram equalization.
#include "../harness/cuda_check.h"
#include "../harness/imgpipe.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256
#define BLUR_RADIUS 6
#define BLUR_SIZE (2 * BLUR_RADIUS + 1)

__constant__ int blur_weights[BLUR_SIZE] = {1, 12, 66, 220, 495, 792, 924, 792, 495, 220, 66, 12, 1};

__global__ void grayscale_row(const uint8_t* rgb, uint8_t* gray, int width, int y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        int i = y * width + x;
        int r = rgb[3 * i + 0];
        int g = rgb[3 * i + 1];
        int b = rgb[3 * i + 2];
        gray[i] = (uint8_t)((77 * r + 150 * g + 29 * b + 128) / 256);
    }
}

__global__ void blur_row(const uint8_t* gray, uint8_t* blurred, int width, int height, int y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        double sum = 0.0;
        for (int t = 0; t < BLUR_SIZE * BLUR_SIZE; t++) {
            int i = t / BLUR_SIZE;
            int j = t % BLUR_SIZE;
            int yy = y + i - BLUR_RADIUS;
            int xx = x + j - BLUR_RADIUS;
            if (yy < 0) yy = 0;
            if (yy > height - 1) yy = height - 1;
            if (xx < 0) xx = 0;
            if (xx > width - 1) xx = width - 1;
            double weight = (double)blur_weights[i] * blur_weights[j];
            sum += weight * gray[yy * width + xx];
        }
        blurred[y * width + x] = (uint8_t)floor((sum + 8388608.0) / 16777216.0);
    }
}

__global__ void gradient_column(const uint8_t* blurred, uint8_t* mag, int width, int height, int x) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y < height) {
        int xm = x > 0 ? x - 1 : 0;
        int xp = x < width - 1 ? x + 1 : width - 1;
        int ym = y > 0 ? y - 1 : 0;
        int yp = y < height - 1 ? y + 1 : height - 1;
        int gx = blurred[ym * width + xp] + 2 * blurred[y * width + xp] + blurred[yp * width + xp] -
                 blurred[ym * width + xm] - 2 * blurred[y * width + xm] - blurred[yp * width + xm];
        int gy = blurred[yp * width + xm] + 2 * blurred[yp * width + x] + blurred[yp * width + xp] -
                 blurred[ym * width + xm] - 2 * blurred[ym * width + x] - blurred[ym * width + xp];
        int m = (abs(gx) + abs(gy)) / 4;
        mag[y * width + x] = (uint8_t)(m > 255 ? 255 : m);
    }
}

__global__ void histogram_row(const uint8_t* mag, unsigned int* hist, int width, int y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) atomicAdd(&hist[mag[y * width + x]], 1u);
}

__global__ void remap_row(const uint8_t* mag, const uint8_t* lut, uint8_t* eq, int width, int y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) eq[y * width + x] = lut[mag[y * width + x]];
}

static void to_grayscale(const uint8_t* rgb, std::vector<uint8_t>& gray, int width, int height) {
    int n = width * height;
    uint8_t *d_rgb, *d_gray;
    CUDA_CHECK(cudaMalloc(&d_rgb, 3 * n));
    CUDA_CHECK(cudaMalloc(&d_gray, n));
    CUDA_CHECK(cudaMemcpy(d_rgb, rgb, 3 * n, cudaMemcpyHostToDevice));
    int blocks = (width + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int y = 0; y < height; y++) {
        grayscale_row<<<blocks, THREADS_PER_BLOCK>>>(d_rgb, d_gray, width, y);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(gray.data(), d_gray, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_gray));
}

static void blur(const std::vector<uint8_t>& gray, std::vector<uint8_t>& blurred, int width,
                 int height) {
    int n = width * height;
    uint8_t *d_gray, *d_blurred;
    CUDA_CHECK(cudaMalloc(&d_gray, n));
    CUDA_CHECK(cudaMalloc(&d_blurred, n));
    CUDA_CHECK(cudaMemcpy(d_gray, gray.data(), n, cudaMemcpyHostToDevice));
    int blocks = (width + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int y = 0; y < height; y++) {
        blur_row<<<blocks, THREADS_PER_BLOCK>>>(d_gray, d_blurred, width, height, y);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(blurred.data(), d_blurred, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_blurred));
}

static void gradient(const std::vector<uint8_t>& blurred, std::vector<uint8_t>& mag, int width,
                     int height) {
    int n = width * height;
    uint8_t *d_blurred, *d_mag;
    CUDA_CHECK(cudaMalloc(&d_blurred, n));
    CUDA_CHECK(cudaMalloc(&d_mag, n));
    CUDA_CHECK(cudaMemcpy(d_blurred, blurred.data(), n, cudaMemcpyHostToDevice));
    int blocks = (height + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int x = 0; x < width; x++) {
        gradient_column<<<blocks, THREADS_PER_BLOCK>>>(d_blurred, d_mag, width, height, x);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(mag.data(), d_mag, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_blurred));
    CUDA_CHECK(cudaFree(d_mag));
}

static void histogram(const std::vector<uint8_t>& mag, std::vector<unsigned int>& hist, int width,
                      int height) {
    int n = width * height;
    uint8_t* d_mag;
    unsigned int* d_hist;
    CUDA_CHECK(cudaMalloc(&d_mag, n));
    CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(d_mag, mag.data(), n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, 256 * sizeof(unsigned int)));
    int blocks = (width + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int y = 0; y < height; y++) {
        histogram_row<<<blocks, THREADS_PER_BLOCK>>>(d_mag, d_hist, width, y);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(hist.data(), d_hist, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_mag));
    CUDA_CHECK(cudaFree(d_hist));
}

static void equalize(const std::vector<uint8_t>& mag, const std::vector<unsigned int>& hist,
                     std::vector<uint8_t>& eq, int width, int height) {
    int n = width * height;
    std::vector<unsigned long long> cdf(256);
    unsigned long long total = 0;
    for (int v = 0; v < 256; v++) {
        total += hist[v];
        cdf[v] = total;
    }
    unsigned long long cmin = 0;
    for (int v = 0; v < 256; v++) {
        if (hist[v] > 0) {
            cmin = cdf[v];
            break;
        }
    }
    std::vector<uint8_t> lut(256);
    for (int v = 0; v < 256; v++) {
        if ((unsigned long long)n == cmin || cdf[v] < cmin)
            lut[v] = 0;
        else
            lut[v] = (uint8_t)((cdf[v] - cmin) * 255 / (n - cmin));
    }

    uint8_t *d_mag, *d_lut, *d_eq;
    CUDA_CHECK(cudaMalloc(&d_mag, n));
    CUDA_CHECK(cudaMalloc(&d_lut, 256));
    CUDA_CHECK(cudaMalloc(&d_eq, n));
    CUDA_CHECK(cudaMemcpy(d_mag, mag.data(), n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lut, lut.data(), 256, cudaMemcpyHostToDevice));
    int blocks = (width + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int y = 0; y < height; y++) {
        remap_row<<<blocks, THREADS_PER_BLOCK>>>(d_mag, d_lut, d_eq, width, y);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(eq.data(), d_eq, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_mag));
    CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_eq));
}

void process(const PipeParams& p, const uint8_t* rgb, uint8_t* out, FrameSummary* summary) {
    int width = p.width, height = p.height;
    size_t n = (size_t)width * height;
    for (int f = 0; f < p.frames; f++) {
        std::vector<uint8_t> gray(n), blurred(n), mag(n), eq(n);
        std::vector<unsigned int> hist(256);

        to_grayscale(rgb + 3 * n * f, gray, width, height);
        blur(gray, blurred, width, height);
        gradient(blurred, mag, width, height);
        histogram(mag, hist, width, height);
        equalize(mag, hist, eq, width, height);

        unsigned long long sum = 0;
        for (size_t i = 0; i < n; i++) sum += eq[i];
        for (int v = 0; v < 256; v++) summary[f].grad_hist[v] = hist[v];
        summary[f].eq_sum = sum;
        memcpy(out + n * f, eq.data(), n);
    }
}
