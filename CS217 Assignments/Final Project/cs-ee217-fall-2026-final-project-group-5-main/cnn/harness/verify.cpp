// Output checker. Course staff owned.
// Usage: ./verify out.bin golden.bin
// Exits 0 if out.bin matches golden.bin within tolerance, 1 otherwise.
//
// Logits: with rms = the root mean square of all golden logits,
//   logit error = max over images i and classes k of |l_ik - g_ik| / rms
// must be at most kTol.
// Classes: classes[i] must be the golden class of image i. Where the golden logits of
// two classes are within 2 * kTol * rms of each other, rounding can change which one is
// largest, so classes[i] = k is also accepted if g_ik >= max_j g_ij - 2 * kTol * rms.
#include "common.h"
#include <string>

static const double kTol = 3e-4;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: verify out.bin golden.bin\n");
        return 2;
    }
    harness::FileHeader ho, hg;
    std::vector<float> lo, lg;
    std::vector<int32_t> co, cg;
    if (!harness::read_output(argv[1], ho, lo, co)) {
        std::printf("FAIL: cannot read %s\n", argv[1]);
        return 1;
    }
    if (!harness::read_output(argv[2], hg, lg, cg)) {
        std::printf("FAIL: cannot read %s\n", argv[2]);
        return 1;
    }
    if (ho.batch != hg.batch || ho.classes != hg.classes || ho.seed != hg.seed) {
        std::printf("FAIL: run parameters differ\n");
        return 1;
    }
    const int n = hg.batch, K = hg.classes;
    double s2 = 0;
    for (float g : lg) s2 += (double)g * g;
    const double rms = std::sqrt(s2 / lg.size());
    const double scale = rms > 0 ? rms : 1.0;

    double worst = 0;
    int worst_i = 0, worst_k = 0, mismatches = 0, first_bad = -1;
    bool finite = true;
    for (int i = 0; i < n; i++) {
        const float* a = &lo[(size_t)i * K];
        const float* g = &lg[(size_t)i * K];
        double gmax = g[0];
        for (int k = 0; k < K; k++) {
            if (!std::isfinite(a[k])) finite = false;
            double e = std::fabs((double)a[k] - (double)g[k]) / scale;
            if (!(e <= worst)) { worst = e; worst_i = i; worst_k = k; }
            gmax = std::max(gmax, (double)g[k]);
        }
        const int c = co[i];
        bool ok = c == cg[i] || (c >= 0 && c < K && (double)g[c] >= gmax - 2 * kTol * scale);
        if (!ok) {
            mismatches++;
            if (first_bad < 0) first_bad = i;
        }
    }
    if (!finite) worst = INFINITY;
    std::printf("logit error %.3e (image %d, logit %d), tolerance %.0e (relative to the rms logit %.4e)\n", worst,
                worst_i, worst_k, kTol, rms);
    if (mismatches)
        std::printf("class mismatches: %d of %d images (first: image %d, class %d, expected %d)\n", mismatches, n,
                    first_bad, co[first_bad], cg[first_bad]);
    else
        std::printf("class mismatches: 0 of %d images\n", n);
    bool pass = worst <= kTol && mismatches == 0;
    std::printf("MAX_REL_ERR: logits %.3e, CLASS_MISMATCHES: %d\n%s\n", worst, mismatches, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
