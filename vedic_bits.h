/*
 * vedic_bits — fast bitset decoding library (Vedic Samuccaya v13)
 *
 * A bitset is an array of uint64_t words. Bit i lives in word[i/64], bit (i%64).
 * The library picks the fastest path for the CPU at runtime:
 *   AVX-512 VBMI2 present -> Vedic v13 kernel (Prastara + Sthira-Chala + Urdhva-LUT)
 *   otherwise             -> scalar TZCNT/BLSR loop (runs on any x86-64)
 *
 * SECURITY NOTE: decode time depends on the data. Do NOT use this library on
 * secret data (e.g. crypto keys) — it is vulnerable to timing attacks.
 */
#ifndef VEDIC_BITS_H
#define VEDIC_BITS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The decode output buffer must hold at least:
   (total 1s) + VEDIC_SLACK  uint32 values. The fast kernel may write a little
   past the end for speed. */
#define VEDIC_SLACK 64

/* Maximum words per decode (so every position fits in a uint32). */
#define VEDIC_MAX_WORDS ((size_t)1 << 26)

/* Which backend is active: "avx512-vbmi2 (vedic v13)" or "scalar". */
const char *vedic_backend(void);

/* Total number of set bits. */
uint64_t vedic_count(const uint64_t *words, size_t nwords);

/* Required output buffer size (in uint32 elements) = count + VEDIC_SLACK. */
size_t vedic_capacity(const uint64_t *words, size_t nwords);

/* Writes the position of every 1 bit: out[i] = start + bit_index (ascending).
   start = 0 -> 0-indexed, start = 1 -> 1-indexed.
   Returns how many positions were written. On error returns (size_t)-1
   (nwords > VEDIC_MAX_WORDS, or start + 64*nwords exceeds uint32 range). */
size_t vedic_decode(const uint64_t *words, size_t nwords, uint32_t start, uint32_t *out);

/* Bijanka check: recomputes the expected checksum WITHOUT decoding again and
   matches it against the output. 1 = ok, 0 = mismatch found.
   (If two errors cancel each other out it cannot catch them.) */
int vedic_check(const uint64_t *words, size_t nwords, uint32_t start,
                const uint32_t *out, size_t n);

/* ---- Rank / Select index: jump straight to any position without a full decode ---- */
typedef struct {
    const uint64_t *words;   /* your data (not copied; keep it valid while the index lives) */
    size_t nwords;
    uint64_t *super;         /* running count of 1s before every 8 words (512 bits) */
    size_t nsuper;
    uint64_t total;
} vedic_index;

/* Builds the index (memory ~ 1/8 of the data). Returns 0 = ok, -1 = out of memory. */
int vedic_index_build(vedic_index *idx, const uint64_t *words, size_t nwords);
void vedic_index_free(vedic_index *idx);

/* How many 1s lie before bit position i (0..i-1). If i > 64*nwords, returns total. */
uint64_t vedic_rank(const vedic_index *idx, uint64_t i);

/* Bit position of the j-th 1 (counted from 0). Returns -1 if j >= total. */
int64_t vedic_select(const vedic_index *idx, uint64_t j);

/* For testing: 1 = always use the scalar backend. */
void vedic_force_scalar(int on);

#ifdef __cplusplus
}
#endif
#endif
