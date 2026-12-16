// Forward pass of a small convolutional network (see harness/cnn.h).
#include "../harness/cnn.h"
#include "../harness/cuda_check.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

static int blocks_for(long long n) { return (int)((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK); }

// Activations are stored pixel by pixel, with the channels of a pixel next to each other:
// value (c, y, x) of a size x size map with C channels is at (y * size + x) * C + c.

// 3x3 convolution with zero padding, bias and ReLU. One thread per output value.
__global__ void conv3x3_relu(const float* in, const float* w, const float* bias, float* out, int cin, int cout,
                             int size) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)cout * size * size) return;
    int co = (int)(idx / (size * size));
    int pix = (int)(idx % (size * size));
    int y = pix / size, x = pix % size;
    double sum = bias[co];
    for (int ci = 0; ci < cin; ci++)
        for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++) {
                int yy = y + ky - 1, xx = x + kx - 1;
                if (yy >= 0 && yy < size && xx >= 0 && xx < size)
                    sum += (double)w[((co * cin + ci) * 3 + ky) * 3 + kx] * (double)in[(yy * size + xx) * cin + ci];
            }
    out[(y * size + x) * cout + co] = sum > 0.0 ? (float)sum : 0.0f;
}

// 2x2 max pooling with stride 2.
__global__ void maxpool2x2(const float* in, float* out, int channels, int size) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int half = size / 2;
    if (idx >= (long long)channels * half * half) return;
    int c = (int)(idx / (half * half));
    int pix = (int)(idx % (half * half));
    int y = pix / half, x = pix % half;
    float m = in[((2 * y) * size + 2 * x) * channels + c];
    m = fmaxf(m, in[((2 * y) * size + 2 * x + 1) * channels + c]);
    m = fmaxf(m, in[((2 * y + 1) * size + 2 * x) * channels + c]);
    m = fmaxf(m, in[((2 * y + 1) * size + 2 * x + 1) * channels + c]);
    out[(y * half + x) * channels + c] = m;
}

// Fully connected layer. Input j is value (j / (side * side), (j / side) % side, j % side)
// of a side x side map with `channels` channels.
__global__ void fully_connected(const float* in, const float* w, const float* bias, float* out, int nin, int nout,
                                int channels, int side, int relu) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= nout) return;
    double sum = bias[o];
    for (int j = 0; j < nin; j++) {
        int c = j / (side * side), y = (j / side) % side, x = j % side;
        sum += (double)w[(long long)o * nin + j] * (double)in[(y * side + x) * channels + c];
    }
    if (relu && sum < 0.0) sum = 0.0;
    out[o] = (float)sum;
}

static std::vector<float> conv_layer(const std::vector<float>& in, const float* w, const float* bias,
                                     const ConvLayer& L) {
    size_t n_in = in.size(), n_out = (size_t)L.cout * L.size * L.size, n_w = (size_t)L.cout * L.cin * 9;
    std::vector<float> out(n_out);
    float *d_in, *d_w, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, n_w * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, L.cout * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n_out * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, w, n_w * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, bias, L.cout * sizeof(float), cudaMemcpyHostToDevice));
    conv3x3_relu<<<blocks_for(n_out), THREADS_PER_BLOCK>>>(d_in, d_w, d_b, d_out, L.cin, L.cout, L.size);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    return out;
}

static std::vector<float> pool_layer(const std::vector<float>& in, int channels, int size) {
    size_t n_out = (size_t)channels * (size / 2) * (size / 2);
    std::vector<float> out(n_out);
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, in.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n_out * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice));
    maxpool2x2<<<blocks_for(n_out), THREADS_PER_BLOCK>>>(d_in, d_out, channels, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return out;
}

static std::vector<float> fc_layer(const std::vector<float>& in, const float* w, const float* bias,
                                   const FcLayer& L, int channels, int side) {
    size_t n_w = (size_t)L.nout * L.nin;
    std::vector<float> out(L.nout);
    float *d_in, *d_w, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, in.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, n_w * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, L.nout * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, L.nout * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, w, n_w * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, bias, L.nout * sizeof(float), cudaMemcpyHostToDevice));
    fully_connected<<<blocks_for(L.nout), THREADS_PER_BLOCK>>>(d_in, d_w, d_b, d_out, L.nin, L.nout, channels, side,
                                                              L.relu);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, L.nout * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    return out;
}

void infer(const CnnParams& p, const float* images, const float* weights, float* logits, int32_t* classes) {
    const int S = kImageSize, C = kImageChannels;
    for (int i = 0; i < p.batch; i++) {
        const float* img = images + (size_t)i * C * S * S;
        std::vector<float> act((size_t)C * S * S);
        for (int c = 0; c < C; c++)
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++) act[(y * S + x) * C + c] = img[(c * S + y) * S + x];

        int channels = C, side = S;
        for (int l = 0; l < kNumConv; l++) {
            act = conv_layer(act, weights + conv_weight_offset(l), weights + conv_bias_offset(l), kConv[l]);
            channels = kConv[l].cout;
            if (kConv[l].pool) {
                act = pool_layer(act, channels, side);
                side /= 2;
            }
        }
        for (int l = 0; l < kNumFc; l++) {
            act = fc_layer(act, weights + fc_weight_offset(l), weights + fc_bias_offset(l), kFc[l], channels, side);
            channels = kFc[l].nout;
            side = 1;
        }

        int best = 0;
        for (int k = 0; k < kNumClasses; k++) {
            logits[(size_t)i * kNumClasses + k] = act[k];
            if (act[k] > act[best]) best = k;
        }
        classes[i] = best;
    }
}
