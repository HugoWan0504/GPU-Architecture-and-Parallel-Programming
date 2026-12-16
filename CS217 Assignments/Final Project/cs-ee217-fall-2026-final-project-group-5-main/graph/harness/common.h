// Graph generation and file I/O shared by bench and verify. Course staff owned.
#pragma once
#include "graph.h"
#include <algorithm>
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

struct Rng {  // splitmix64
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9E3779B97F4A7C15ull); }
    uint64_t below(uint64_t m) { return next() % m; }
};

// Sorts keys of at most `bits` bits (least-significant-digit radix sort).
inline void radix_sort(std::vector<uint64_t>& a, int bits) {
    constexpr int D = 11, R = 1 << D;
    std::vector<uint64_t> tmp(a.size());
    std::vector<size_t> cnt(R + 1);
    for (int sh = 0; sh < bits; sh += D) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (uint64_t x : a) cnt[((x >> sh) & (R - 1)) + 1]++;
        for (int i = 0; i < R; i++) cnt[i + 1] += cnt[i];
        for (uint64_t x : a) tmp[cnt[(x >> sh) & (R - 1)]++] = x;
        a.swap(tmp);
    }
}

// R-MAT quadrant probabilities, in 1/256: a = 146, b = c = 49, d = 12
// (0.570, 0.191, 0.191, 0.047). Each level of the recursion uses 8 random bits and picks
// one bit of the source and one bit of the destination.
inline int rmat_quadrant(uint32_t x) { return x < 146 ? 0 : x < 195 ? 1 : x < 244 ? 2 : 3; }

// For 16 random bits, two levels at once: (source bits << 2) | destination bits.
struct RmatTable {
    uint8_t two[65536];
    RmatTable() {
        for (uint32_t x = 0; x < 65536; x++) {
            int q1 = rmat_quadrant(x >> 8), q0 = rmat_quadrant(x & 255);
            two[x] = (uint8_t)(((q1 >> 1) << 3) | ((q0 >> 1) << 2) | ((q1 & 1) << 1) | (q0 & 1));
        }
    }
};

// Directed graph with n vertices:
//
// - The first n - chain vertices form an R-MAT graph (a = 0.57, b = c = 0.19, d = 0.05)
//   with (n - chain) * degree edges drawn, so a few vertices have very many edges and
//   many have none. When n - chain is not a power of two, edges with an endpoint
//   outside the range are drawn again.
// - The other `chain` vertices form a path, with edges in both directions between
//   consecutive vertices. The first vertex of the path is linked in both directions to
//   R-MAT vertex 0 (the vertex with the most edges).
// - Self-loops and duplicate edges are removed. The vertices are then numbered in a
//   random order, and the edges are returned in a random order.
inline void generate_graph(int n, int degree, int chain, uint64_t seed, std::vector<Edge>& E) {
    Rng rng(mix64(seed * 0x2545F4914F6CDD1Dull + 11));
    const int64_t nm = (int64_t)n - chain;
    int bits = 0;
    while (((int64_t)1 << bits) < n) bits++;
    std::vector<uint32_t> perm(n);
    for (int i = 0; i < n; i++) perm[i] = (uint32_t)i;
    for (int i = n - 1; i > 0; i--) std::swap(perm[i], perm[rng.below((uint64_t)i + 1)]);

    std::vector<uint64_t> keys;
    auto add = [&](int64_t u, int64_t v) {
        if (u != v) keys.push_back((uint64_t)perm[u] << bits | perm[v]);
    };
    if (nm > 0) {
        int scale = 0;
        while (((int64_t)1 << scale) < nm) scale++;
        const int64_t draws = nm * degree;
        static const RmatTable table;
        keys.reserve((size_t)draws + 2 * (size_t)chain + 2);
        for (int64_t t = 0; t < draws; t++) {
            int64_t u, v;
            do {
                u = v = 0;
                int l = 0;
                while (l + 2 <= scale) {
                    uint64_t r = rng.next();
                    for (int t = 0; t < 4 && l + 2 <= scale; t++, l += 2) {
                        uint32_t b = table.two[r & 0xFFFF];
                        r >>= 16;
                        u = u << 2 | (b >> 2);
                        v = v << 2 | (b & 3);
                    }
                }
                if (l < scale) {
                    int q = rmat_quadrant((uint32_t)(rng.next() & 255));
                    u = u << 1 | (q >> 1);
                    v = v << 1 | (q & 1);
                }
            } while (u >= nm || v >= nm);
            add(u, v);
        }
        if (chain > 0) {
            add(0, nm);
            add(nm, 0);
        }
    }
    for (int64_t j = nm; j + 1 < n; j++) {
        add(j, j + 1);
        add(j + 1, j);
    }
    radix_sort(keys, 2 * bits);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    const uint64_t mask = ((uint64_t)1 << bits) - 1;
    E.resize(keys.size());
    for (size_t k = 0; k < keys.size(); k++) E[k] = {(int32_t)(keys[k] >> bits), (int32_t)(keys[k] & mask)};
    std::vector<uint64_t>().swap(keys);
    for (size_t k = E.size(); k > 1; k--) std::swap(E[k - 1], E[rng.below(k)]);
}

// Source vertices.
//   kind 0: distinct vertices that have at least one outgoing edge, chosen at random
//           (repeated only if there are fewer such vertices than sources).
//   kind 1: random vertices; the first is a vertex with no outgoing edge (if there is
//           one), and the last repeats an earlier source.
inline void generate_sources(int n, int nsrc, int kind, uint64_t seed, const std::vector<Edge>& E,
                             std::vector<int32_t>& S) {
    Rng rng(mix64(seed ^ 0x50C0DE5ull));
    std::vector<char> has_out(n, 0);
    for (const Edge& e : E) has_out[e.src] = 1;
    S.assign(nsrc, 0);
    if (kind == 0) {
        std::vector<int32_t> cand;
        for (int v = 0; v < n; v++)
            if (has_out[v]) cand.push_back(v);
        if (cand.empty())
            for (int v = 0; v < n; v++) cand.push_back(v);
        const size_t c = cand.size();
        for (size_t k = 0; k < (size_t)nsrc; k++) {
            if (k < c) {
                std::swap(cand[k], cand[k + rng.below(c - k)]);
                S[k] = cand[k];
            } else {
                S[k] = cand[rng.below(c)];
            }
        }
    } else {
        for (int k = 0; k < nsrc; k++) S[k] = (int32_t)rng.below((uint64_t)n);
        std::vector<int32_t> none;
        for (int v = 0; v < n; v++)
            if (!has_out[v]) none.push_back(v);
        if (!none.empty()) S[0] = none[rng.below(none.size())];
        if (nsrc >= 2) S[nsrc - 1] = S[nsrc >= 3 ? 1 : 0];
    }
}

// Result file: header, summary (nsrc entries), level (nsrc * n int32).
struct FileHeader {
    char magic[8];  // "GRAPHBF1"
    int32_t n, degree, chain, nsrc, kind, reserved;
    uint64_t seed;
    int64_t m;
};

inline bool write_output(const char* path, const FileHeader& h, const Summary* summary, const int32_t* level) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    size_t ns = (size_t)h.nsrc, nl = (size_t)h.n * h.nsrc;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(summary, sizeof(Summary), ns, f) == ns &&
              std::fwrite(level, sizeof(int32_t), nl, f) == nl;
    return std::fclose(f) == 0 && ok;
}

inline bool read_output(const char* path, FileHeader& h, std::vector<Summary>& summary,
                        std::vector<int32_t>& level) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "GRAPHBF1", 8) == 0 && h.n > 0 &&
              h.nsrc > 0;
    if (ok) {
        summary.resize((size_t)h.nsrc);
        level.resize((size_t)h.n * h.nsrc);
        ok = std::fread(summary.data(), sizeof(Summary), summary.size(), f) == summary.size() &&
             std::fread(level.data(), sizeof(int32_t), level.size(), f) == level.size();
    }
    std::fclose(f);
    return ok;
}

}  // namespace harness
