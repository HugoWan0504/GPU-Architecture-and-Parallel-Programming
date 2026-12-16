// Output checker. Course staff owned.
// Usage: ./verify out.bin golden.bin
// Exits 0 if out.bin matches golden.bin within tolerance, 1 otherwise.
//
// For every right-hand side k (b = B_k):
//   solution error  = ||x - x_golden|| / ||x_golden||                    (2-norms)
//   residual error  = max_t |res_t - g_t| / (kResidRel * g_t + kResidAbs * ||b||) * kResidRel
// The solution must agree to kTolX. Each recorded residual norm must agree to a
// relative kResidRel, or to kResidAbs * ||b|| once the residual is that small.
#include "common.h"
#include <string>

static const double kTolX = 1e-9;
static const double kResidRel = 1e-6;
static const double kResidAbs = 1e-10;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: verify out.bin golden.bin\n");
        return 2;
    }
    harness::FileHeader ho, hg;
    std::vector<double> xo, ro, xg, rg;
    if (!harness::read_output(argv[1], ho, xo, ro)) {
        std::printf("FAIL: cannot read %s\n", argv[1]);
        return 1;
    }
    if (!harness::read_output(argv[2], hg, xg, rg)) {
        std::printf("FAIL: cannot read %s\n", argv[2]);
        return 1;
    }
    if (ho.n != hg.n || ho.nrhs != hg.nrhs || ho.iters != hg.iters || ho.kind != hg.kind ||
        ho.seed != hg.seed) {
        std::printf("FAIL: run parameters differ\n");
        return 1;
    }
    const int n = hg.n, m = hg.nrhs, K = hg.iters;
    std::vector<double> B;
    harness::generate_rhs(n, m, hg.seed, B);

    double worst_x = 0, worst_r = 0;
    int worst_xk = 0, worst_rk = 0, worst_rt = 0;
    bool finite = true;
    for (int k = 0; k < m; k++) {
        double d2 = 0, g2 = 0, b2 = 0;
        for (int i = 0; i < n; i++) {
            double a = xo[(size_t)k * n + i], g = xg[(size_t)k * n + i], b = B[(size_t)k * n + i];
            if (!std::isfinite(a)) finite = false;
            d2 += (a - g) * (a - g);
            g2 += g * g;
            b2 += b * b;
        }
        double ex = g2 > 0 ? std::sqrt(d2 / g2) : std::sqrt(d2);
        if (!(ex <= worst_x)) { worst_x = ex; worst_xk = k; }
        const double bn = std::sqrt(b2);
        for (int t = 0; t < K; t++) {
            double a = ro[(size_t)k * K + t], g = rg[(size_t)k * K + t];
            if (!std::isfinite(a)) finite = false;
            // Normalized so that 1.0 is exactly at the tolerance.
            double er = std::fabs(a - g) / (kResidRel * g + kResidAbs * bn) * kResidRel;
            if (!(er <= worst_r)) { worst_r = er; worst_rk = k; worst_rt = t + 1; }
        }
    }
    if (!finite) worst_x = worst_r = INFINITY;
    std::printf("solution error %.3e (right-hand side %d), tolerance %.0e\n", worst_x, worst_xk, kTolX);
    std::printf("residual-history error %.3e (right-hand side %d, iteration %d), tolerance %.0e\n",
                worst_r, worst_rk, worst_rt, kResidRel);
    bool pass = worst_x <= kTolX && worst_r <= kResidRel;
    std::printf("MAX_REL_ERR: x %.3e, residuals %.3e\n%s\n", worst_x, worst_r, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
