/* vedic_bits.c — Vedic Samuccaya v13 bitset decoding library
 * Build: gcc -O3 -march=x86-64-v2 -fPIC -c vedic_bits.c
 * The AVX-512 kernel is selected at runtime (target attributes), so the library
 * also runs on older CPUs.
 */
#include "vedic_bits.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Backend selection                                                    */
/* ------------------------------------------------------------------ */
static int g_inited = 0, g_fast = 0, g_bmi2 = 0, g_force_scalar = 0;
static uint64_t LUT[256];          /* byte -> its positions (8 bytes packed) */
static const uint8_t IOTA8[64] = {
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63};

static void vedic_init(void) {
    if (g_inited) return;
    for (int b = 0; b < 256; b++) {
        uint64_t v = 0; int j = 0;
        for (int i = 0; i < 8; i++) if (b >> i & 1) v |= (uint64_t)i << (8 * j++);
        LUT[b] = v;
    }
    __builtin_cpu_init();
    g_bmi2 = __builtin_cpu_supports("bmi2");
    g_fast = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
             __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi2") &&
             __builtin_cpu_supports("avx512vpopcntdq") && g_bmi2 &&
             __builtin_cpu_supports("bmi") && __builtin_cpu_supports("lzcnt");
    g_inited = 1;
}

void vedic_force_scalar(int on) { vedic_init(); g_force_scalar = on; }

const char *vedic_backend(void) {
    vedic_init();
    return (g_fast && !g_force_scalar) ? "avx512-vbmi2 (vedic v13)" : "scalar";
}

/* ------------------------------------------------------------------ */
/* Scalar path (every x86-64)                                           */
/* ------------------------------------------------------------------ */
static size_t decode_scalar(const uint64_t *w, size_t nw, uint32_t base, uint32_t *out) {
    size_t n = 0;
    for (size_t k = 0; k < nw; k++) {
        uint64_t W = w[k];
        uint32_t b = base + 64u * (uint32_t)k;
        while (W) { out[n++] = b + (uint32_t)__builtin_ctzll(W); W &= W - 1; }
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Vedic v13 kernel (AVX-512 VBMI2)                                     */
/* ------------------------------------------------------------------ */
#define VT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi2,avx512vpopcntdq,bmi,bmi2,lzcnt,popcnt")))

/* Urdhva-LUT: byte counts -> offsets via Urdhva multiply -> positions from table (masked store) */
VT static inline size_t urdhva_word(uint64_t W, uint32_t base, uint32_t *out) {
    uint64_t x = W - ((W >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    uint64_t pref = x * 0x0101010101010101ULL, ex = pref << 8;
    for (int i = 0; i < 8; i++) {
        uint32_t b = (W >> (8 * i)) & 255, off = (ex >> (8 * i)) & 255, c = (x >> (8 * i)) & 255;
        __m256i v = _mm256_add_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)LUT[b])),
                                     _mm256_set1_epi32((int)(base + 8 * i)));
        _mm256_mask_storeu_epi32(out + off, (__mmask8)((1u << c) - 1), v);
    }
    return pref >> 56;
}

VT static inline void vb_store(uint32_t *o, __m512i ix, __m512i st, int nst) {
    _mm512_storeu_si512(o, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(ix)), st));
    if (nst > 1) _mm512_storeu_si512(o + 16, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix, 1)), st));
    if (nst > 2) _mm512_storeu_si512(o + 32, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix, 2)), st));
    if (nst > 3) _mm512_storeu_si512(o + 48, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix, 3)), st));
}

VT static size_t decode_v13(const uint64_t *w, size_t nw, uint32_t base, uint32_t *out) {
    size_t n = 0, G;
    const __m512i iota = _mm512_loadu_si512(IOTA8);
    const __m512i s64 = _mm512_set1_epi32(64);
    for (G = 0; G + 64 <= nw; G += 64) {
        /* Prastara summary Z + Samuccaya total T + min/max (for Sthira-Chala) */
        uint64_t Z = 0;
        __m512i acc = _mm512_setzero_si512(), mx = _mm512_setzero_si512(), mn = _mm512_set1_epi64(64);
        for (int i = 0; i < 8; i++) {
            __m512i v = _mm512_loadu_si512(w + G + 8 * i);
            Z |= (uint64_t)_mm512_test_epi64_mask(v, v) << (8 * i);
            __m512i p = _mm512_popcnt_epi64(v);
            acc = _mm512_add_epi64(acc, p); mx = _mm512_max_epu64(mx, p); mn = _mm512_min_epu64(mn, p);
        }
        uint64_t T = _mm512_reduce_add_epi64(acc);

        if (T < 64) {                              /* 4A: Prastara-Ekanyunena */
            while (Z) {
                size_t k = G + _tzcnt_u64(Z); Z &= Z - 1;
                uint64_t W = w[k]; int c = (int)_mm_popcnt_u64(W);
                uint32_t b = base + 64u * (uint32_t)k;
                out[n]     = b + (uint32_t)_tzcnt_u64(W); W &= W - 1;
                out[n + 1] = b + (uint32_t)_tzcnt_u64(W); W &= W - 1;
                out[n + 2] = b + (uint32_t)_tzcnt_u64(W); W &= W - 1;
                out[n + 3] = b + (uint32_t)_tzcnt_u64(W); W &= W - 1;
                if (__builtin_expect(c > 4, 0)) { size_t i = n + 4; while (W) { out[i++] = b + (uint32_t)_tzcnt_u64(W); W &= W - 1; } }
                n += c;
            }
        } else if (T <= 40 * 64) {                 /* 4B: VPCOMPRESSB + Sthira-Chala */
            uint64_t M = _mm512_reduce_max_epu64(mx), m0 = _mm512_reduce_min_epu64(mn);
            int lo = (int)((m0 + 15) >> 4), hi = (int)((M + 15) >> 4);
            int chala = (hi >= 3 && hi - lo <= 1);
            __m512i st = _mm512_set1_epi32((int)(base + 64u * (uint32_t)G));
            for (int j = 0; j < 64; j++) {
                uint64_t W = w[G + j]; int c = (int)_mm_popcnt_u64(W);
                __m512i ix = _mm512_maskz_compress_epi8(W, iota);
                if (!chala) vb_store(out + n, ix, st, hi);
                else {
                    vb_store(out + n, ix, st, lo);
                    int need = (c + 15) >> 4;
#define CH(q) if (q >= lo && q < need) _mm512_storeu_si512(out + n + 16 * q, \
        _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix, q)), st));
                    CH(0) CH(1) CH(2) CH(3)
#undef CH
                }
                n += c; st = _mm512_add_epi32(st, s64);
            }
        } else {                                   /* 4C: Urdhva-LUT */
            for (int j = 0; j < 64; j++) {
                size_t k = G + j;
                n += urdhva_word(w[k], base + 64u * (uint32_t)k, out + n);
            }
        }
    }
    /* fewer than 64 words left over: scalar */
    n += decode_scalar(w + G, nw - G, base + 64u * (uint32_t)G, out + n);
    return n;
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */
uint64_t vedic_count(const uint64_t *w, size_t nw) {
    uint64_t c = 0;
    for (size_t i = 0; i < nw; i++) c += (uint64_t)__builtin_popcountll(w[i]);
    return c;
}

size_t vedic_capacity(const uint64_t *w, size_t nw) {
    return (size_t)vedic_count(w, nw) + VEDIC_SLACK;
}

size_t vedic_decode(const uint64_t *w, size_t nw, uint32_t start, uint32_t *out) {
    vedic_init();
    if (nw > VEDIC_MAX_WORDS) return (size_t)-1;
    if ((uint64_t)start + 64ULL * nw > 0xFFFFFFFFULL + 1ULL) return (size_t)-1;
    if (nw == 0) return 0;
    if (g_fast && !g_force_scalar) return decode_v13(w, nw, start, out);
    return decode_scalar(w, nw, start, out);
}

/* Bijanka: S(W) = sum_j 2^j * POPCNT(W & M_j) = sum of all positions in a word */
static const uint64_t BM[6] = {0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
                               0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL};
int vedic_check(const uint64_t *w, size_t nw, uint32_t start, const uint32_t *out, size_t n) {
    uint64_t E = 0, C = 0, A = 0;
    for (size_t k = 0; k < nw; k++) {
        uint64_t W = w[k]; if (!W) continue;
        uint64_t c = (uint64_t)__builtin_popcountll(W), s = 0;
        for (int j = 0; j < 6; j++) s += (uint64_t)__builtin_popcountll(W & BM[j]) << j;
        E += s + c * ((uint64_t)start + 64ULL * k); C += c;
    }
    for (size_t i = 0; i < n; i++) A += out[i];
    return (C == n && E == A) ? 1 : 0;
}

/* ---- Rank / Select ---- */
int vedic_index_build(vedic_index *idx, const uint64_t *w, size_t nw) {
    vedic_init();
    idx->words = w; idx->nwords = nw;
    idx->nsuper = (nw + 7) / 8 + 1;
    idx->super = (uint64_t *)malloc(idx->nsuper * sizeof(uint64_t));
    if (!idx->super) return -1;
    uint64_t run = 0;
    for (size_t s = 0; s + 1 < idx->nsuper; s++) {
        idx->super[s] = run;
        size_t e = (s + 1) * 8 < nw ? (s + 1) * 8 : nw;
        for (size_t k = s * 8; k < e; k++) run += (uint64_t)__builtin_popcountll(w[k]);
    }
    idx->super[idx->nsuper - 1] = run;
    idx->total = run;
    return 0;
}

void vedic_index_free(vedic_index *idx) { free(idx->super); idx->super = NULL; }

uint64_t vedic_rank(const vedic_index *idx, uint64_t i) {
    if (i >= 64ULL * idx->nwords) return idx->total;
    size_t k = (size_t)(i >> 6), s = k >> 3;
    uint64_t r = idx->super[s];
    for (size_t m = s * 8; m < k; m++) r += (uint64_t)__builtin_popcountll(idx->words[m]);
    uint64_t W = idx->words[k], bit = i & 63;
    if (bit) r += (uint64_t)__builtin_popcountll(W & ((1ULL << bit) - 1));
    return r;
}

__attribute__((target("bmi,bmi2"))) static int select_in_word_bmi2(uint64_t W, uint64_t j) {
    return (int)_tzcnt_u64(_pdep_u64(1ULL << j, W));      /* Nasta-Jump */
}
static int select_in_word_scalar(uint64_t W, uint64_t j) {
    while (j--) W &= W - 1;
    return __builtin_ctzll(W);
}

int64_t vedic_select(const vedic_index *idx, uint64_t j) {
    if (j >= idx->total) return -1;
    /* binary search: last superblock whose prefix <= j */
    size_t lo = 0, hi = idx->nsuper - 1;
    while (hi - lo > 1) { size_t mid = (lo + hi) / 2; if (idx->super[mid] <= j) lo = mid; else hi = mid; }
    uint64_t r = j - idx->super[lo];
    size_t k = lo * 8;
    for (;;) {
        uint64_t c = (uint64_t)__builtin_popcountll(idx->words[k]);
        if (r < c) break;
        r -= c; k++;
    }
    int p = g_bmi2 ? select_in_word_bmi2(idx->words[k], r) : select_in_word_scalar(idx->words[k], r);
    return (int64_t)(64ULL * k + (uint64_t)p);
}
