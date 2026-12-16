// Input generation and file I/O shared by bench and verify. Course staff owned.
#pragma once
#include "nbody.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace harness {

constexpr float kDt = 0.01f;
constexpr float kSoftening = 0.01f;
constexpr float kG = 1.0f;

inline SimParams make_params(int n, int steps) {
    SimParams p;
    p.n = n;
    p.steps = steps;
    p.dt = kDt;
    p.softening = kSoftening;
    p.G = kG;
    return p;
}

// splitmix64: small, fast, and identical on every platform.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
};

inline void random_direction(Rng& rng, double r, double* v) {
    double z = 2.0 * rng.uniform() - 1.0;
    double phi = 2.0 * M_PI * rng.uniform();
    double s = std::sqrt(1.0 - z * z);
    v[0] = r * s * std::cos(phi);
    v[1] = r * s * std::sin(phi);
    v[2] = r * z;
}

// Plummer sphere (G = 1, total mass 1, scale radius 1), unequal masses,
// shifted to the centre-of-mass frame.
inline void generate_input(int n, uint64_t seed, Body* out) {
    Rng rng(seed * 0x2545F4914F6CDD1Dull + 12345);
    std::vector<double> m(n), x(3 * (size_t)n), v(3 * (size_t)n);
    double mtot = 0;
    for (int i = 0; i < n; i++) {
        m[i] = 0.5 + rng.uniform();
        mtot += m[i];
    }
    for (int i = 0; i < n; i++) {
        m[i] /= mtot;
        double r;
        do {
            double u = rng.uniform();
            r = 1.0 / std::sqrt(std::pow(u, -2.0 / 3.0) - 1.0);
        } while (!(r < 10.0));
        random_direction(rng, r, &x[3 * (size_t)i]);
        double q, g;
        do {
            q = rng.uniform();
            g = 0.1 * rng.uniform();
        } while (g > q * q * std::pow(1.0 - q * q, 3.5));
        double ve = std::sqrt(2.0) * std::pow(1.0 + r * r, -0.25);
        random_direction(rng, q * ve, &v[3 * (size_t)i]);
    }
    double cx[3] = {0, 0, 0}, cv[3] = {0, 0, 0};
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++) {
            cx[k] += m[i] * x[3 * (size_t)i + k];
            cv[k] += m[i] * v[3 * (size_t)i + k];
        }
    for (int i = 0; i < n; i++) {
        const double* xi = &x[3 * (size_t)i];
        const double* vi = &v[3 * (size_t)i];
        out[i].x = (float)(xi[0] - cx[0]);
        out[i].y = (float)(xi[1] - cx[1]);
        out[i].z = (float)(xi[2] - cx[2]);
        out[i].vx = (float)(vi[0] - cv[0]);
        out[i].vy = (float)(vi[1] - cv[1]);
        out[i].vz = (float)(vi[2] - cv[2]);
        out[i].mass = (float)m[i];
    }
}

// Output file: header, then n Body records.
struct FileHeader {
    char magic[8];  // "NBODY01\0"
    int32_t n;
    int32_t steps;
    uint64_t seed;
    double kinetic;
    double potential;
};

inline bool write_output(const char* path, int n, int steps, uint64_t seed, const Energy& e,
                         const Body* bodies) {
    FileHeader h;
    std::memset(&h, 0, sizeof h);
    std::memcpy(h.magic, "NBODY01", 8);
    h.n = n;
    h.steps = steps;
    h.seed = seed;
    h.kinetic = e.kinetic;
    h.potential = e.potential;
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 &&
              std::fwrite(bodies, sizeof(Body), (size_t)n, f) == (size_t)n;
    return std::fclose(f) == 0 && ok;
}

inline bool read_output(const char* path, FileHeader& h, std::vector<Body>& bodies) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, "NBODY01", 8) == 0 &&
              h.n > 0;
    if (ok) {
        bodies.resize(h.n);
        ok = std::fread(bodies.data(), sizeof(Body), (size_t)h.n, f) == (size_t)h.n;
    }
    std::fclose(f);
    return ok;
}

}  // namespace harness
