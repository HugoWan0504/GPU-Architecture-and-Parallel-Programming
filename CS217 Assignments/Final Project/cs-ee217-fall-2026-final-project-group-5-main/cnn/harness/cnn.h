// CNN inference interface. Owned by the course staff; do not modify.
// The nightly build replaces this directory with the official copy.
#pragma once
#include <cstdint>

// The network is fixed. Each input image is 3 x 64 x 64 (channels, height, width).
//
//   layer   operation                                    output (C x H x W)
//   conv1   3x3 convolution 3 -> 32,    bias, ReLU         32 x 64 x 64
//   conv2   3x3 convolution 32 -> 32,   bias, ReLU, pool   32 x 32 x 32
//   conv3   3x3 convolution 32 -> 64,   bias, ReLU         64 x 32 x 32
//   conv4   3x3 convolution 64 -> 64,   bias, ReLU, pool   64 x 16 x 16
//   conv5   3x3 convolution 64 -> 128,  bias, ReLU        128 x 16 x 16
//   conv6   3x3 convolution 128 -> 128, bias, ReLU, pool  128 x  8 x  8
//   fc1     fully connected 8192 -> 256, bias, ReLU       256
//   fc2     fully connected 256 -> 10, bias               10 (the logits)
//
// 3x3 convolution with C_in input and C_out output channels, stride 1, zero padding 1
// (the output has the same height and width as the input):
//
//   out[co][y][x] = bias[co] + sum over ci < C_in, 0 <= ky, kx < 3 of
//                   w[co][ci][ky][kx] * in[ci][y + ky - 1][x + kx - 1]
//
// where in[ci][y'][x'] = 0 outside 0 <= y', x' < H, W.
// ReLU: v = max(v, 0).
// pool: 2x2 max pooling with stride 2, applied after the ReLU:
//   out[c][y][x] = max of in[c][2y + dy][2x + dx] over dy, dx in {0, 1}.
// fc1 reads the conv6 output flattened in (channel, row, column) order, so input j of
// fc1 is in[j / 64][(j / 8) % 8][j % 8]:
//   out[o] = bias[o] + sum over j < n_in of w[o][j] * in[j]
//
// Sums may be evaluated in any order. Results must be at least as accurate as float
// arithmetic (see verify.cpp).

constexpr int kImageChannels = 3;
constexpr int kImageSize = 64;  // height and width
constexpr int kNumClasses = 10;

struct ConvLayer {
    int cin;   // input channels
    int cout;  // output channels
    int size;  // input height and width (the output has the same size before pooling)
    int pool;  // 1 if a 2x2 max pooling follows the ReLU
};
constexpr int kNumConv = 6;
constexpr ConvLayer kConv[kNumConv] = {
    {3, 32, 64, 0}, {32, 32, 64, 1}, {32, 64, 32, 0}, {64, 64, 32, 1}, {64, 128, 16, 0}, {128, 128, 16, 1},
};

struct FcLayer {
    int nin;   // inputs
    int nout;  // outputs
    int relu;  // 1 if a ReLU follows
};
constexpr int kNumFc = 2;
constexpr FcLayer kFc[kNumFc] = {{128 * 8 * 8, 256, 1}, {256, kNumClasses, 0}};

// The weights are one array of floats. For every layer, in the order conv1 .. conv6,
// fc1, fc2, it holds the layer's weights and then its biases:
//   conv weights: C_out x C_in x 3 x 3, w[co][ci][ky][kx] at ((co * C_in + ci) * 3 + ky) * 3 + kx
//   fc weights:   n_out x n_in, w[o][j] at o * n_in + j
//   biases:       C_out (or n_out) values
// conv_weight_offset() and the other helpers below give the positions.
constexpr int64_t conv_weight_count(int l) { return (int64_t)kConv[l].cout * kConv[l].cin * 9; }
constexpr int64_t fc_weight_count(int l) { return (int64_t)kFc[l].nout * kFc[l].nin; }
constexpr int64_t conv_weight_offset(int l) {
    return l == 0 ? 0 : conv_weight_offset(l - 1) + conv_weight_count(l - 1) + kConv[l - 1].cout;
}
constexpr int64_t conv_bias_offset(int l) { return conv_weight_offset(l) + conv_weight_count(l); }
constexpr int64_t fc_weight_offset(int l) {
    return l == 0 ? conv_bias_offset(kNumConv - 1) + kConv[kNumConv - 1].cout
                  : fc_weight_offset(l - 1) + fc_weight_count(l - 1) + kFc[l - 1].nout;
}
constexpr int64_t fc_bias_offset(int l) { return fc_weight_offset(l) + fc_weight_count(l); }
constexpr int64_t kNumWeights = fc_bias_offset(kNumFc - 1) + kFc[kNumFc - 1].nout;  // 2,386,986

struct CnnParams {
    int batch;  // number of images
};

// Implemented in src/. All arrays live in host memory.
//   images:  batch x 3 x 64 x 64 floats; image i, channel c, row y, column x is
//            images[((i * 3 + c) * 64 + y) * 64 + x].
//   weights: kNumWeights floats, laid out as described above.
//   logits:  batch x 10 floats; logits[i * 10 + k] is output k of fc2 for image i.
//   classes: batch values; classes[i] is the index k of the largest logits[i * 10 + k]
//            (the smallest such k if several are equal).
void infer(const CnnParams& p, const float* images, const float* weights, float* logits, int32_t* classes);
