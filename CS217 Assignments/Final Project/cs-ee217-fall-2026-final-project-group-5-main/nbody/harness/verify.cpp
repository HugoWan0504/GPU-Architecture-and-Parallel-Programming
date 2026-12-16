// Output checker. Course staff owned.
// Usage: ./verify out.bin golden.bin
// Exits 0 if out.bin matches golden.bin within tolerance, 1 otherwise.
//
// Errors are measured against how far the bodies moved, so that small errors in
// the forces are not hidden by the (unchanged) initial state:
//   position error = max_i |r_i - g_i| / rms_i |g_i - r0_i|
//   velocity error = max_i |v_i - w_i| / rms_i |w_i - v0_i|
//   energy errors  = |E - E_golden| / (|K_golden| + |U_golden|)   (E = kinetic K, potential U)
// where g, w are the golden positions and velocities and r0, v0 the initial ones.
#include "common.h"
#include <algorithm>

static const double kTolerance = 1e-3;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: verify out.bin golden.bin\n");
        return 2;
    }
    harness::FileHeader ho, hg;
    std::vector<Body> o, g;
    if (!harness::read_output(argv[1], ho, o)) {
        std::printf("FAIL: cannot read %s\n", argv[1]);
        return 1;
    }
    if (!harness::read_output(argv[2], hg, g)) {
        std::printf("FAIL: cannot read %s\n", argv[2]);
        return 1;
    }
    if (ho.n != hg.n || ho.steps != hg.steps || ho.seed != hg.seed) {
        std::printf("FAIL: run parameters differ (n=%d/%d steps=%d/%d seed=%llu/%llu)\n", ho.n,
                    hg.n, ho.steps, hg.steps, (unsigned long long)ho.seed,
                    (unsigned long long)hg.seed);
        return 1;
    }
    const int n = hg.n;
    std::vector<Body> in(n);
    harness::generate_input(n, hg.seed, in.data());

    double dr2 = 0, dv2 = 0;
    for (int i = 0; i < n; i++) {
        double a = g[i].x - in[i].x, b = g[i].y - in[i].y, c = g[i].z - in[i].z;
        dr2 += a * a + b * b + c * c;
        a = g[i].vx - in[i].vx; b = g[i].vy - in[i].vy; c = g[i].vz - in[i].vz;
        dv2 += a * a + b * b + c * c;
    }
    // Guard against zero scales (e.g. a single body feels no force).
    const double rscale = std::max(std::sqrt(dr2 / n), 1e-30);
    const double vscale = std::max(std::sqrt(dv2 / n), 1e-30);

    double perr = 0, verr = 0;
    int pworst = 0, vworst = 0;
    bool finite = true, mass_ok = true;
    for (int i = 0; i < n; i++) {
        const Body& a = o[i];
        const Body& b = g[i];
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
            !std::isfinite(a.vx) || !std::isfinite(a.vy) || !std::isfinite(a.vz))
            finite = false;
        if (a.mass != in[i].mass) mass_ok = false;
        double ex = (double)a.x - b.x, ey = (double)a.y - b.y, ez = (double)a.z - b.z;
        double pe = std::sqrt(ex * ex + ey * ey + ez * ez) / rscale;
        ex = (double)a.vx - b.vx; ey = (double)a.vy - b.vy; ez = (double)a.vz - b.vz;
        double ve = std::sqrt(ex * ex + ey * ey + ez * ez) / vscale;
        if (!(pe <= perr)) { perr = pe; pworst = i; }
        if (!(ve <= verr)) { verr = ve; vworst = i; }
    }
    // Energy errors are relative to the energy scale |K| + |U| of the golden state, so a
    // term that is (nearly) zero, such as the potential of a single body, is still checked.
    const double escale = std::max(std::fabs(hg.kinetic) + std::fabs(hg.potential), 1e-30);
    double kerr = std::fabs(ho.kinetic - hg.kinetic) / escale;
    double uerr = std::fabs(ho.potential - hg.potential) / escale;
    if (!std::isfinite(kerr)) kerr = INFINITY;
    if (!std::isfinite(uerr)) uerr = INFINITY;
    if (!finite) perr = verr = INFINITY;
    double maxerr = std::max(std::max(perr, verr), std::max(kerr, uerr));

    std::printf("position error %.3e (body %d)\n", perr, pworst);
    std::printf("velocity error %.3e (body %d)\n", verr, vworst);
    std::printf("kinetic energy error %.3e\n", kerr);
    std::printf("potential energy error %.3e\n", uerr);
    std::printf("MAX_REL_ERR: %.3e (tolerance %.1e)\n", maxerr, kTolerance);
    if (!mass_ok) {
        std::printf("FAIL: masses changed\n");
        return 1;
    }
    if (!(maxerr <= kTolerance)) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
