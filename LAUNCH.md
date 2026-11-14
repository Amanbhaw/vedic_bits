# Launch posts (Hacker News + Reddit)

All numbers below are real and already filled in from measured runs. The repo link
is set (https://github.com/Amanbhaw/vedic_bits). AVX-512 fast-path figures are left
as an honest invite, not invented — add them if you run it on an Ice Lake+/Zen 4+ CPU.

---

## Hacker News — "Show HN"

**Title:**
Show HN: vedic_bits – a self-verifying, density-adaptive bit decoder (CPU + GPU)

**Text:**
I built a small library that lists the position of every 1 bit in a bitset — the
operation under bitmap indexes, search engines, JSON parsers and prime sieves.

The building blocks (TZCNT, VPCOMPRESSB, SWAR popcount, prefix-sum compaction) are
well known — Lemire/simdjson made the AVX-512 version famous. What I hadn't seen
packaged together is: (1) a decoder that adapts to data density in a single pass,
and (2) a decode that can verify its own output in O(1) per word without decoding
again (a checksum identity on the set-bit positions). It runs on CPU (AVX-512
VBMI2, with a scalar fallback) and GPU (CUDA, no thrust/CUB dependency).

I framed each step through Vedic maths / Pingala's binary patterns — honestly as a
mapping, not magic. The benchmark is included and cross-checks that every method
produces byte-identical output, so you can reproduce the numbers (or correct me).

On my dev box (no AVX-512, scalar path) it edges the scalar-CTZ / byte-LUT
references, and the Python decode runs 13.7x faster than numpy's
unpackbits+flatnonzero; 32,366 correctness checks pass and the CUDA version is
verified correct on every density. The AVX-512 fast path (VPCOMPRESSB + the
density dispatch) is where the real gap should open — I don't have that chip, so
I'm inviting those numbers rather than inventing them. I'd especially value AMD
Zen 4 results and a comparison against CUB DeviceSelect on a bigger GPU.

Repo: https://github.com/Amanbhaw/vedic_bits

---

## Reddit (r/programming, r/cpp, r/CUDA)

**Title:**
vedic_bits: a self-verifying, density-adaptive bit decoder for CPU (AVX-512) and GPU (CUDA)

**Body:**
Listing the position of every set bit in a bitset is everywhere — bitmap indexes,
search, JSON parsing, prime sieves. The fast techniques (VPCOMPRESSB, SWAR
popcount, prefix-sum compaction) are known. This library's own part is the
combination: single-pass density adaptivity + an O(1)-per-word self-check that
verifies the output without re-decoding, on both CPU and GPU.

Everything is reproducible: `make compare` benchmarks it against faithful
reference implementations of the standard decoders and checks all outputs are
byte-identical first. 32,366 correctness checks pass; the CUDA version self-checks
on every density. The steps are framed through Pingala's binary mathematics
(honestly, as a mapping).

Honest limits in the README (AVX-512 needs Ice Lake+/Zen 4+, x86-64 + CUDA only,
not for secret data). If you know a faster way, show me in the comments — I'll add
good benchmark results (with credit) to the repo. Feedback from SIMD/DB/CUDA folks
very welcome.

Repo: https://github.com/Amanbhaw/vedic_bits
