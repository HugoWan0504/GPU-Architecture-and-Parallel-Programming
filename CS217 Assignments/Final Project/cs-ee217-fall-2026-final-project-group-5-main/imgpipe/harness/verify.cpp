// Output checker. Course staff owned.
//
//   ./verify out.bin golden.bin
//       Exit 0 if every frame matches exactly (equalized image, gradient histogram and
//       eq_sum), 1 otherwise. The pipeline is defined in integer arithmetic (see
//       imgpipe.h), so a correct implementation matches bit for bit.
//
//   ./verify --raw a.raw b.raw
//       Compares two frame dumps written by "bench --dump" pixel by pixel (for
//       debugging): per frame, the number of differing pixels and the largest
//       difference.
#include "common.h"
#include <string>

static int compare_raw(const char* a, const char* b) {
    harness::FileHeader ha, hb;
    std::vector<uint8_t> da, db;
    if (!harness::read_file(a, "IMGDUMP1", ha, da, 0) || !harness::read_file(b, "IMGDUMP1", hb, db, 0)) {
        std::printf("FAIL: cannot read the dump files\n");
        return 1;
    }
    if (ha.frames != hb.frames || ha.width != hb.width || ha.height != hb.height) {
        std::printf("FAIL: dumps have different sizes\n");
        return 1;
    }
    const size_t n = (size_t)ha.width * ha.height;
    size_t total = 0;
    for (int f = 0; f < ha.frames; f++) {
        size_t diff = 0;
        int maxd = 0, fx = -1, fy = -1;
        for (size_t i = 0; i < n; i++) {
            int d = std::abs((int)da[f * n + i] - (int)db[f * n + i]);
            if (d) {
                if (!diff) { fx = (int)(i % ha.width); fy = (int)(i / ha.width); }
                diff++;
                maxd = std::max(maxd, d);
            }
        }
        if (diff)
            std::printf("frame %d: %zu pixels differ (max difference %d, first at x=%d y=%d)\n", f,
                        diff, maxd, fx, fy);
        total += diff;
    }
    std::printf("%zu differing pixels in total\n", total);
    return total ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--raw") return compare_raw(argv[2], argv[3]);
    if (argc != 3) {
        std::fprintf(stderr, "usage: verify out.bin golden.bin\n       verify --raw a.raw b.raw\n");
        return 2;
    }
    harness::FileHeader ho, hg;
    std::vector<uint8_t> o, g;
    const size_t rec = sizeof(harness::FrameRecord);
    if (!harness::read_file(argv[1], "IMGPIPE1", ho, o, rec)) {
        std::printf("FAIL: cannot read %s\n", argv[1]);
        return 1;
    }
    if (!harness::read_file(argv[2], "IMGPIPE1", hg, g, rec)) {
        std::printf("FAIL: cannot read %s\n", argv[2]);
        return 1;
    }
    if (ho.frames != hg.frames || ho.width != hg.width || ho.height != hg.height ||
        ho.seed != hg.seed) {
        std::printf("FAIL: run parameters differ (frames %d/%d, size %dx%d/%dx%d, seed %llu/%llu)\n",
                    ho.frames, hg.frames, ho.width, ho.height, hg.width, hg.height,
                    (unsigned long long)ho.seed, (unsigned long long)hg.seed);
        return 1;
    }
    int bad = 0, bad_hist = 0, bad_img = 0, bad_sum = 0, first = -1;
    for (int f = 0; f < hg.frames; f++) {
        harness::FrameRecord a, b;
        std::memcpy(&a, o.data() + rec * f, rec);
        std::memcpy(&b, g.data() + rec * f, rec);
        bool h = std::memcmp(a.summary.grad_hist, b.summary.grad_hist, sizeof a.summary.grad_hist) != 0;
        bool i = a.hash != b.hash;
        bool s = a.summary.eq_sum != b.summary.eq_sum;
        bad_hist += h;
        bad_img += i;
        bad_sum += s;
        if (h || i || s) {
            if (first < 0) first = f;
            bad++;
        }
    }
    std::printf("frames: %d, mismatched: %d\n", hg.frames, bad);
    if (bad) {
        std::printf("  gradient histogram differs in %d frames (stages 1-3)\n", bad_hist);
        std::printf("  equalized image differs in %d frames\n", bad_img);
        std::printf("  eq_sum differs in %d frames\n", bad_sum);
        std::printf("  first mismatched frame: %d\n", first);
        std::printf("MISMATCHED_FRAMES: %d of %d\nFAIL\n", bad, hg.frames);
        return 1;
    }
    std::printf("MISMATCHED_FRAMES: 0 of %d\nPASS\n", hg.frames);
    return 0;
}
