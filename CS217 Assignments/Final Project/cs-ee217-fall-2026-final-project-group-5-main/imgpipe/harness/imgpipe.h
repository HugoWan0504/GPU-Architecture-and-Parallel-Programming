// Image pipeline interface. Owned by the course staff; do not modify.
// The nightly build replaces this directory with the official copy.
#pragma once
#include <cstdint>

// Pipeline parameters.
struct PipeParams {
    int frames;  // number of frames
    int width;   // pixels per row
    int height;  // rows per frame
};

// Per-frame summary written by process().
struct FrameSummary {
    uint32_t grad_hist[256];  // histogram of the gradient magnitude M (stage 3)
    uint64_t eq_sum;          // sum of all equalized pixels E (stage 4)
};

// Implemented in src/. All arrays live in host memory.
//   rgb:     frames * height * width * 3 bytes; frame f, row y, column x, channel c
//            (0 = R, 1 = G, 2 = B) is rgb[((f * height + y) * width + x) * 3 + c].
//   out:     frames * height * width bytes; the equalized image E of every frame,
//            in the same frame/row/column order.
//   summary: frames entries.
//
// Every frame goes through the stages below independently. All arithmetic is on
// integers, so any correct implementation produces exactly the same bytes.
// Coordinates outside the frame are clamped to the nearest edge pixel:
// I(x, y) means I(min(max(x, 0), width - 1), min(max(y, 0), height - 1)).
//
// 1. Grayscale:  G = (77 * R + 150 * G + 29 * B + 128) >> 8
// 2. Blur, 13 x 13 binomial (Gaussian-like), with c[k] = binomial(12, k), k = 0..12:
//      B(x, y) = (sum_{i=0..12} sum_{j=0..12} c[i] * c[j] * G(x + j - 6, y + i - 6)
//                 + 2^23) >> 24
//    (the weights sum to 2^24; every partial sum fits in 32 unsigned bits)
// 3. Gradient magnitude (Sobel):
//      gx = B(x+1,y-1) + 2 B(x+1,y) + B(x+1,y+1) - B(x-1,y-1) - 2 B(x-1,y) - B(x-1,y+1)
//      gy = B(x-1,y+1) + 2 B(x,y+1) + B(x+1,y+1) - B(x-1,y-1) - 2 B(x,y-1) - B(x+1,y-1)
//      M(x, y) = min(255, (|gx| + |gy|) >> 2)
// 4. Histogram equalization of M, with N = width * height:
//      hist[v] = number of pixels with M == v            (v = 0..255)
//      cdf[v]  = hist[0] + ... + hist[v]
//      cmin    = cdf[v] for the smallest v with hist[v] > 0
//      E(x, y) = 0                                              if N == cmin
//              = floor((cdf[M(x, y)] - cmin) * 255 / (N - cmin)) otherwise
//    (compute the product in 64 bits)
// 5. Summary: grad_hist = hist; eq_sum = sum of E over the frame.
void process(const PipeParams& p, const uint8_t* rgb, uint8_t* out, FrameSummary* summary);
