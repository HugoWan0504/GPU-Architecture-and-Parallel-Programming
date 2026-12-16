// Output checker. Course staff owned.
// Usage: ./verify out.bin golden.bin
// Exits 0 if out.bin matches golden.bin exactly, 1 otherwise.
//
// Levels and summaries are unique (see graph.h), so every level of every source and
// every summary must be equal to the golden output.
#include "common.h"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: verify out.bin golden.bin\n");
        return 2;
    }
    harness::FileHeader ho, hg;
    std::vector<Summary> so, sg;
    std::vector<int32_t> lo, lg;
    if (!harness::read_output(argv[1], ho, so, lo)) {
        std::printf("FAIL: cannot read %s\n", argv[1]);
        return 1;
    }
    if (!harness::read_output(argv[2], hg, sg, lg)) {
        std::printf("FAIL: cannot read %s\n", argv[2]);
        return 1;
    }
    if (ho.n != hg.n || ho.degree != hg.degree || ho.chain != hg.chain || ho.nsrc != hg.nsrc ||
        ho.kind != hg.kind || ho.seed != hg.seed || ho.m != hg.m) {
        std::printf("FAIL: run parameters differ\n");
        return 1;
    }
    const int64_t n = hg.n;
    const int K = hg.nsrc;
    int64_t bad = 0, first_k = -1, first_v = -1;
    int bad_src = 0, bad_sum = 0;
    for (int k = 0; k < K; k++) {
        int64_t bk = 0;
        for (int64_t v = 0; v < n; v++) {
            if (lo[(size_t)k * n + v] != lg[(size_t)k * n + v]) {
                if (first_k < 0) {
                    first_k = k;
                    first_v = v;
                }
                bk++;
            }
        }
        bad += bk;
        bad_src += bk > 0;
        bad_sum += so[k].reached != sg[k].reached || so[k].max_level != sg[k].max_level;
    }
    std::printf("sources: %d, vertices: %lld\n", K, (long long)n);
    std::printf("sources with mismatched levels: %d of %d\n", bad_src, K);
    std::printf("mismatched summaries: %d of %d\n", bad_sum, K);
    if (bad) {
        std::printf("  first mismatch: source %lld, vertex %lld: level %d, expected %d\n", (long long)first_k,
                    (long long)first_v, lo[(size_t)first_k * n + first_v], lg[(size_t)first_k * n + first_v]);
        std::printf("MISMATCHED_LEVELS: %lld of %lld (first: source %lld, vertex %lld); summaries %d of %d\nFAIL\n",
                    (long long)bad, (long long)(n * K), (long long)first_k, (long long)first_v, bad_sum, K);
        return 1;
    }
    if (bad_sum) {
        int k = 0;
        while (so[k].reached == sg[k].reached && so[k].max_level == sg[k].max_level) k++;
        std::printf("  first mismatched summary: source %d: reached %d, max level %d; expected %d, %d\n", k,
                    so[k].reached, so[k].max_level, sg[k].reached, sg[k].max_level);
        std::printf("MISMATCHED_LEVELS: 0 of %lld; summaries %d of %d (first: source %d)\nFAIL\n",
                    (long long)(n * K), bad_sum, K, k);
        return 1;
    }
    std::printf("MISMATCHED_LEVELS: 0 of %lld; summaries 0 of %d\nPASS\n", (long long)(n * K), K);
    return 0;
}
