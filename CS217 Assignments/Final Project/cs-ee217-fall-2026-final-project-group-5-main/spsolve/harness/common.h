// Problem generation and file I/O shared by bench and verify. Course staff owned.
#pragma once
#include "spsolve.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace harness {

// Diagonal dominance: diag = (1 + kDominance) * sum_j |a_ij| + kShift.
constexpr double kDominance = 0.01;
constexpr double kShift = 0.01;

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Rng {  // splitmix64
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9E3779B97F4A7C15ull); }
    uint64_t below(uint64_t m) { return next() % m; }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// Matrix kinds: 0 = standard, 1 = diagonal only (random diagonal in [0.5, 1.5)),
// 2 = standard plus one row coupled to every other row.
//
// Standard: every row couples to 2-6 rows nearby (within n/200) and, with probability
// 1/4, to one random row; about n/16384 "hub" rows couple to 2000 random rows; one
// row couples to n/20 random rows. Off-diagonal values are -(0.1 .. 1.0) divided by
// the larger degree of the two rows; the diagonal makes every row strictly diagonally
// dominant, so A is symmetric positive definite. Entries are returned in a random order.
inline void generate_matrix(int n, int kind, uint64_t seed, std::vector<Entry>& A) {
    Rng rng(mix64(seed * 0x2545F4914F6CDD1Dull + 7));
    std::vector<uint64_t> pairs;
    auto add = [&](int64_t i, int64_t j) {
        if (i == j || i < 0 || j < 0 || i >= n || j >= n) return;
        uint64_t a = (uint64_t)std::min(i, j), b = (uint64_t)std::max(i, j);
        pairs.push_back(a << 32 | b);
    };
    if (kind != 1) {
        const int64_t w = std::max<int64_t>(1, n / 200);
        for (int64_t i = 0; i < n; i++) {
            int k = 2 + (int)rng.below(5);
            for (int t = 0; t < k; t++) {
                int64_t off = 1 + (int64_t)rng.below((uint64_t)w);
                add(i, (rng.next() & 1) ? i + off : i - off);
            }
            if (rng.below(4) == 0) add(i, (int64_t)rng.below((uint64_t)n));
        }
        const int64_t hubs = std::max<int64_t>(1, n / 16384);
        for (int64_t h = 0; h < hubs; h++) {
            int64_t i = (int64_t)rng.below((uint64_t)n);
            for (int t = 0; t < 2000 && t < n - 1; t++) add(i, (int64_t)rng.below((uint64_t)n));
        }
        int64_t g = (int64_t)rng.below((uint64_t)n);
        int64_t glen = std::max<int64_t>(1, n / 20);
        for (int64_t t = 0; t < glen; t++) add(g, (int64_t)rng.below((uint64_t)n));
        if (kind == 2)
            for (int64_t j = 0; j < n; j++) add(g, j);
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

    // Off-diagonal values are scaled by the larger of the two row degrees, so that long
    // and short rows have similar sums and the spectrum stays narrow.
    std::vector<int> deg(n, 0);
    for (uint64_t key : pairs) {
        deg[key >> 32]++;
        deg[key & 0xFFFFFFFFu]++;
    }
    std::vector<double> rowsum(n, 0.0);
    A.clear();
    A.reserve(2 * pairs.size() + n);
    for (uint64_t key : pairs) {
        int i = (int)(key >> 32), j = (int)(key & 0xFFFFFFFFu);
        double u = (mix64(key ^ mix64(seed + 0x51ED)) >> 11) * (1.0 / 9007199254740992.0);
        double v = -(0.1 + 0.9 * u) / std::max(deg[i], deg[j]);
        A.push_back({i, j, v});
        A.push_back({j, i, v});
        rowsum[i] += -v;
        rowsum[j] += -v;
    }
    for (int i = 0; i < n; i++) {
        double d = (1.0 + kDominance) * rowsum[i] + kShift;
        if (kind == 1) d = 0.5 + (mix64(seed * 31 + (uint64_t)i) >> 11) * (1.0 / 9007199254740992.0);
        A.push_back({i, i, d});
    }
    for (size_t k = A.size(); k > 1; k--) std::swap(A[k - 1], A[rng.below(k)]);
}

// Right-hand sides: uniform in [-1, 1).
inline void generate_rhs(int n, int nrhs, uint64_t seed, std::vector<double>& B) {
    B.resize((size_t)n * nrhs);
    const uint64_t key = mix64(seed ^ 0xB0B0B0B0ull);
    for (size_t i = 0; i < B.size(); i++)
        B[i] = 2.0 * ((mix64(key + i) >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

// Result file: header, X (nrhs * n doubles), resid (nrhs * iters doubles).
struct FileHeader {
    char magic[8];  // "SPSOLVE1"
    int32_t n, nrhs, iters, kind;
    uint64_t seed;
    int64_t nnz;
};

inline bool write_output(const char* path, const FileHeader& h, const double* X, const double* resid) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    size_t nx = (size_t)h.n * h.nrhs, nr = (size_t)h.iters * h.nrhs;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(X, sizeof(double), nx, f) == nx &&
              std::fwrite(resid, sizeof(double), nr, f) == nr;
    return std::fclose(f) == 0 && ok;
}

inline bool read_output(const char* path, FileHeader& h, std::vector<double>& X,
                        std::vector<double>& resid) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "SPSOLVE1", 8) == 0 &&
              h.n > 0 && h.nrhs > 0 && h.iters > 0;
    if (ok) {
        X.resize((size_t)h.n * h.nrhs);
        resid.resize((size_t)h.iters * h.nrhs);
        ok = std::fread(X.data(), sizeof(double), X.size(), f) == X.size() &&
             std::fread(resid.data(), sizeof(double), resid.size(), f) == resid.size();
    }
    std::fclose(f);
    return ok;
}

}  // namespace harness
