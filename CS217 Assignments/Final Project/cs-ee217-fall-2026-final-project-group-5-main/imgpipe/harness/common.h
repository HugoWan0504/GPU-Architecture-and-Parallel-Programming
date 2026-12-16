// Input generation, hashing and file I/O shared by bench and verify. Course staff owned.
#pragma once
#include "imgpipe.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace harness {

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Rng {  // splitmix64
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9E3779B97F4A7C15ull); }
    int range(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }  // [lo, hi]
};

inline uint8_t clamp255(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

// One frame: a colour gradient, overlapping rectangles and ellipses (some striped),
// plus per-pixel noise. Depends only on (seed, frame index, size).
inline void generate_frame(uint64_t seed, int f, int w, int h, uint8_t* rgb) {
    Rng rng(mix64(seed * 0x2545F4914F6CDD1Dull + (uint64_t)f * 0x9E3779B97F4A7C15ull + 1));
    int base[3], ax[3], ay[3];
    for (int c = 0; c < 3; c++) {
        base[c] = rng.range(40, 215);
        ax[c] = rng.range(-90, 90);
        ay[c] = rng.range(-90, 90);
    }
    std::vector<int> colx((size_t)w * 3);
    for (int x = 0; x < w; x++)
        for (int c = 0; c < 3; c++) colx[(size_t)x * 3 + c] = (int)((int64_t)ax[c] * x / w);
    for (int y = 0; y < h; y++) {
        uint8_t* row = rgb + (size_t)y * w * 3;
        for (int c = 0; c < 3; c++) {
            int rowv = base[c] + (int)((int64_t)ay[c] * y / h);
            for (int x = 0; x < w; x++) row[(size_t)x * 3 + c] = clamp255(rowv + colx[(size_t)x * 3 + c]);
        }
    }
    const int shapes = 10;
    for (int s = 0; s < shapes; s++) {
        int type = rng.range(0, 1);
        int cx = rng.range(0, w - 1), cy = rng.range(0, h - 1);
        int rx = std::max(1, rng.range(w / 30, w / 5)), ry = std::max(1, rng.range(h / 30, h / 5));
        int col[3] = {rng.range(0, 255), rng.range(0, 255), rng.range(0, 255)};
        int stripe = rng.range(0, 2) == 0 ? rng.range(3, 12) : 0;
        int x0 = std::max(0, cx - rx), x1 = std::min(w - 1, cx + rx);
        int y0 = std::max(0, cy - ry), y1 = std::min(h - 1, cy + ry);
        int64_t rx2 = (int64_t)rx * rx, ry2 = (int64_t)ry * ry;
        for (int y = y0; y <= y1; y++) {
            int64_t dy = y - cy;
            for (int x = x0; x <= x1; x++) {
                int64_t dx = x - cx;
                if (type == 1 && dx * dx * ry2 + dy * dy * rx2 > rx2 * ry2) continue;
                bool dark = stripe && ((x + y) / stripe) % 2;
                uint8_t* p = rgb + ((size_t)y * w + x) * 3;
                for (int c = 0; c < 3; c++) p[c] = (uint8_t)(dark ? col[c] / 2 : col[c]);
            }
        }
    }
    const uint64_t key = mix64(seed ^ ((uint64_t)f << 32) ^ 0xA5A5A5A5ull);
    for (size_t i = 0, n = (size_t)w * h; i < n; i++) {
        uint64_t r = mix64(key + i);
        uint8_t* p = rgb + i * 3;
        for (int c = 0; c < 3; c++) p[c] = clamp255(p[c] + (int)((r >> (16 * c)) % 25) - 12);
    }
}

// All frames, generated in parallel (the result does not depend on the thread count).
inline void generate_input(const PipeParams& p, uint64_t seed, uint8_t* rgb) {
    const size_t fsize = (size_t)p.width * p.height * 3;
    unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    nt = std::min<unsigned>(nt, (unsigned)p.frames);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; t++)
        pool.emplace_back([&, t] {
            for (int f = (int)t; f < p.frames; f += (int)nt)
                generate_frame(seed, f, p.width, p.height, rgb + fsize * f);
        });
    for (auto& th : pool) th.join();
}

// 64-bit hash of one output frame.
inline uint64_t hash_frame(const uint8_t* data, size_t n) {
    uint64_t h = 0x84222325CBF29CE4ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, data + i, 8);
        h = (h ^ mix64(w + i)) * 0x100000001B3ull;
    }
    for (; i < n; i++) h = (h ^ data[i]) * 0x100000001B3ull;
    return mix64(h);
}

// Result file: header, then per frame a FrameRecord.
struct FileHeader {
    char magic[8];  // "IMGPIPE1" (result) or "IMGDUMP1" (raw frames, see --dump)
    int32_t frames, width, height;
    int32_t pad;
    uint64_t seed;
};

struct FrameRecord {
    uint64_t hash;  // hash_frame of E
    FrameSummary summary;
};

inline FileHeader make_header(const char* magic, const PipeParams& p, uint64_t seed) {
    FileHeader h;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, magic, 8);
    h.frames = p.frames;
    h.width = p.width;
    h.height = p.height;
    h.seed = seed;
    return h;
}

inline bool write_file(const char* path, const FileHeader& h, const void* body, size_t bytes) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(body, 1, bytes, f) == bytes;
    return std::fclose(f) == 0 && ok;
}

inline bool read_file(const char* path, const char* magic, FileHeader& h, std::vector<uint8_t>& body,
                      size_t record_bytes_per_frame) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, magic, 8) == 0 &&
              h.frames > 0 && h.width > 0 && h.height > 0;
    if (ok) {
        // 0 means one byte per pixel (raw frame dumps).
        size_t per = record_bytes_per_frame ? record_bytes_per_frame : (size_t)h.width * h.height;
        body.resize(per * h.frames);
        ok = std::fread(body.data(), 1, body.size(), f) == body.size();
    }
    std::fclose(f);
    return ok;
}

}  // namespace harness
