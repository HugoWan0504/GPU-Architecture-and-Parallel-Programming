// Input generation and file I/O shared by bench and verify. Course staff owned.
#pragma once
#include "cnn.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace harness {

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Uniform in [0, 1) from a key (splitmix64 finalizer), identical on every platform.
inline double unit(uint64_t key) { return (mix64(key) >> 11) * (1.0 / 9007199254740992.0); }

// Images: every channel is a smooth pattern, the sum of three products of sine waves
// with random frequencies, phases and amplitudes, plus uniform noise, clamped to [0, 1].
inline void generate_images(int batch, uint64_t seed, float* images) {
    const int S = kImageSize;
    const uint64_t key = mix64(seed * 0x2545F4914F6CDD1Dull + 0x1A6E5);
    std::vector<double> sx(3 * S), sy(3 * S), amp(3);
    for (int64_t ic = 0; ic < (int64_t)batch * kImageChannels; ic++) {
        const uint64_t k = mix64(key + (uint64_t)ic * 0x9E3779B97F4A7C15ull);
        const double base = 0.2 + 0.6 * unit(k + 1);
        for (int t = 0; t < 3; t++) {
            double fx = 0.05 + 0.45 * unit(k + 10 + t), px = 6.283185307179586 * unit(k + 20 + t);
            double fy = 0.05 + 0.45 * unit(k + 30 + t), py = 6.283185307179586 * unit(k + 40 + t);
            amp[t] = 0.25 * unit(k + 50 + t);
            for (int i = 0; i < S; i++) {
                sx[t * S + i] = std::sin(fx * i + px);
                sy[t * S + i] = std::sin(fy * i + py);
            }
        }
        float* out = images + ic * S * S;
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                double v = base + 0.2 * (unit(k + 1000 + (uint64_t)(y * S + x)) - 0.5);
                for (int t = 0; t < 3; t++) v += amp[t] * sx[t * S + x] * sy[t * S + y];
                out[y * S + x] = (float)std::min(1.0, std::max(0.0, v));
            }
    }
}

constexpr double kWeightGain = 1.1;  // weight standard deviation in units of sqrt(2 / fan_in)
constexpr double kBiasRange = 0.05;  // biases are uniform in [-kBiasRange, kBiasRange)

// Weights: uniform with standard deviation kWeightGain * sqrt(2 / fan_in) (He scaling),
// where fan_in is C_in * 9 for a convolution and n_in for a fully connected layer. Then
// the mean of every filter (every row of an fc layer) is subtracted, so that the response
// to the average brightness, and the large common offset it would give every logit,
// cancel. Biases are uniform in [-kBiasRange, kBiasRange).
inline void generate_weights(uint64_t seed, std::vector<float>& w) {
    w.assign((size_t)kNumWeights, 0.0f);
    const uint64_t key = mix64(seed * 0x9E3779B97F4A7C15ull + 0xC0FFEE);
    auto fill = [&](int64_t off, int64_t count, int64_t fan_in, double bias_range, int64_t nbias) {
        const double a = kWeightGain * std::sqrt(3.0) * std::sqrt(2.0 / (double)fan_in);
        for (int64_t i = 0; i < count; i++) w[off + i] = (float)(a * (2.0 * unit(key + off + i) - 1.0));
        for (int64_t i = 0; i < nbias; i++)
            w[off + count + i] = (float)(bias_range * (2.0 * unit(key + off + count + i) - 1.0));
    };
    for (int l = 0; l < kNumConv; l++)
        fill(conv_weight_offset(l), conv_weight_count(l), (int64_t)kConv[l].cin * 9, kBiasRange, kConv[l].cout);
    for (int l = 0; l < kNumFc; l++) fill(fc_weight_offset(l), fc_weight_count(l), kFc[l].nin, kBiasRange, kFc[l].nout);
    auto center = [&](int64_t off, int rows, int64_t len) {
        for (int o = 0; o < rows; o++) {
            float* row = &w[off + (int64_t)o * len];
            double mean = 0;
            for (int64_t j = 0; j < len; j++) mean += row[j];
            mean /= (double)len;
            for (int64_t j = 0; j < len; j++) row[j] = (float)(row[j] - mean);
        }
    };
    for (int l = 0; l < kNumConv; l++) center(conv_weight_offset(l), kConv[l].cout, (int64_t)kConv[l].cin * 9);
    for (int l = 0; l < kNumFc; l++) center(fc_weight_offset(l), kFc[l].nout, kFc[l].nin);
}

// Result file: header, logits (batch x 10 floats), classes (batch int32).
struct FileHeader {
    char magic[8];  // "CNNINFR1"
    int32_t batch, classes;
    uint64_t seed;
};

inline bool write_output(const char* path, const FileHeader& h, const float* logits, const int32_t* classes) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    size_t nl = (size_t)h.batch * h.classes, nc = (size_t)h.batch;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(logits, sizeof(float), nl, f) == nl &&
              std::fwrite(classes, sizeof(int32_t), nc, f) == nc;
    return std::fclose(f) == 0 && ok;
}

inline bool read_output(const char* path, FileHeader& h, std::vector<float>& logits, std::vector<int32_t>& classes) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "CNNINFR1", 8) == 0 && h.batch > 0 &&
              h.classes == kNumClasses;
    if (ok) {
        logits.resize((size_t)h.batch * h.classes);
        classes.resize((size_t)h.batch);
        ok = std::fread(logits.data(), sizeof(float), logits.size(), f) == logits.size() &&
             std::fread(classes.data(), sizeof(int32_t), classes.size(), f) == classes.size();
    }
    std::fclose(f);
    return ok;
}

}  // namespace harness
