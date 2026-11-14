/* test_vedic.c — correctness suite: every backend, density, length, rank/select, check */
#include "vedic_bits.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double pr(void) { return (xr() >> 11) * (1.0 / 9007199254740992.0); }

static int fails = 0, cases = 0;
#define EXPECT(cond, ...) do { cases++; if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void fill(uint64_t *w, size_t nw, int mode, double d) {
    for (size_t i = 0; i < nw; i++) {
        uint64_t x = 0;
        if (mode == 0) { for (int b = 0; b < 64; b++) if (pr() < d) x |= 1ULL << b; }
        else if (mode == 1) x = (pr() < 0.05) ? xr() : 0;                  /* clustered */
        else if (mode == 2) x = (i % 3 == 0) ? ~0ULL : 0;                  /* full words */
        else { double dd = 0.001 + pr() * 0.95; for (int b = 0; b < 64; b++) if (pr() < dd) x |= 1ULL << b; } /* mixed */
        w[i] = x;
    }
}

static void run_suite(const char *label) {
    printf("== backend: %s (%s)\n", vedic_backend(), label);
    size_t lens[] = {0, 1, 7, 63, 64, 65, 127, 128, 129, 500, 1000, 4096, 4097, 20000};
    double dens[] = {0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0};
    for (size_t li = 0; li < sizeof lens / sizeof *lens; li++)
    for (int mode = 0; mode < 4; mode++)
    for (size_t di = 0; di < (mode == 0 ? sizeof dens / sizeof *dens : 1); di++) {
        size_t nw = lens[li];
        uint64_t *w = malloc((nw + 1) * 8);
        fill(w, nw, mode, dens[di]);
        uint32_t start = (uint32_t)(xr() % 3);           /* 0, 1 or 2 */
        size_t cap = vedic_capacity(w, nw);
        uint32_t *out = malloc(cap * 4), *ref = malloc(cap * 4);
        size_t m = 0;                                     /* naive reference */
        for (size_t k = 0; k < nw; k++) for (int b = 0; b < 64; b++) if (w[k] >> b & 1) ref[m++] = start + 64 * (uint32_t)k + b;
        size_t n = vedic_decode(w, nw, start, out);
        EXPECT(n == m && memcmp(out, ref, m * 4) == 0, "decode len=%zu mode=%d d=%.3f", nw, mode, dens[di]);
        EXPECT(vedic_check(w, nw, start, out, n) == 1, "check len=%zu", nw);
        if (n > 0) { out[n / 2] ^= 4; EXPECT(vedic_check(w, nw, start, out, n) == 0, "check-detect len=%zu", nw); }
        EXPECT(vedic_count(w, nw) == m, "count");

        vedic_index idx; vedic_index_build(&idx, w, nw);
        for (int t = 0; t < 50 && m > 0; t++) {
            uint64_t j = xr() % m;
            EXPECT(vedic_select(&idx, j) == (int64_t)(ref[j] - start), "select j=%llu", (unsigned long long)j);
            uint64_t i = xr() % (64 * nw + 1), r = 0;
            for (size_t q = 0; q < m; q++) if (ref[q] - start < i) r++;
            EXPECT(vedic_rank(&idx, i) == r, "rank i=%llu", (unsigned long long)i);
        }
        EXPECT(vedic_select(&idx, m) == -1, "select out of range");
        vedic_index_free(&idx);
        free(w); free(out); free(ref);
    }
    uint64_t one = 1;
    EXPECT(vedic_decode(&one, VEDIC_MAX_WORDS + 1, 0, NULL) == (size_t)-1, "too many words rejected");
    EXPECT(vedic_decode(&one, 1, 0xFFFFFFF0u, NULL) == (size_t)-1, "uint32 overflow rejected");
}

int main(void) {
    run_suite("auto");
    vedic_force_scalar(1);
    run_suite("forced scalar");
    printf("\n%d / %d checks passed %s\n", cases - fails, cases, fails ? "-- FAILURES!" : "-- all correct");
    return fails != 0;
}
