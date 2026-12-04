# vedic_bits

A fast library for finding the position of every `1` bit in a bitset (an array of
`uint64` words), on **both CPU and GPU**, with a Python wrapper. The decoding
steps are shaped by ideas from Vedic mathematics and Acharya Pingala, who
described binary patterns in his *Chandaḥśāstra* over 2,000 years ago.

This task — "given a long string of bits, list where all the 1s are" — runs inside
bitmap database indexes, search engines, JSON/CSV structural parsers and prime
sieves, billions of times a day.

## What's new here (stated precisely)

The building blocks — `TZCNT`, `VPCOMPRESSB`, SWAR popcount, prefix-sum
compaction — are well known; Daniel Lemire and simdjson made the AVX-512 version
famous. What I could not find packaged anywhere else is this **combination**:

1. **Density-adaptive, in a single pass** — each 64-word block picks a sparse /
   medium / dense kernel on the fly (Prastāra-skip / `VPCOMPRESSB` + Sthira-Chala /
   Ūrdhva-LUT).
2. **Self-verifying decode (Bījāṅka)** — it can confirm its own output is correct
   in **O(1) per word, without decoding again**. Most SIMD decoders ship no such
   cheap self-check.

In short: **a self-verifying, density-adaptive bit decoder** — on CPU (AVX-512) and
GPU (CUDA), framed through Pingala's binary mathematics. The Vedic names are an
honest mapping of real techniques, not magic.

| Vedic idea | What it maps to |
|---|---|
| **Ekanyūnena** ("one less") | `x & (x-1)` clears the lowest 1-bit in one step |
| **Ūrdhva-Tiryagbhyām** ("vertically & crosswise") | one multiply (CPU) / prefix-sum (GPU) gives running offsets for all lanes at once |
| **Nikhilam** ("all from 9, last from 10") | a cheap "mostly-empty vs mostly-full?" test picks the path per block |
| **Pingala's Prastāra** | a small summary skips whole empty regions |
| **Bījāṅka** (digit-sum check) | verifies the output without decoding it again |
| **Sthira-Chala** ("fixed vs flexible") *(new)* | picks a fixed or minimal store width per block to cut memory traffic |

## What you get

| Function | Purpose |
|---|---|
| `vedic_decode` | Position of every `1`, ascending |
| `vedic_count` | Total number of `1`s |
| `vedic_check` | Bījāṅka: verify output without decoding again |
| `vedic_rank` | How many `1`s before position i |
| `vedic_select` | Where the j-th `1` is (no full decode) |
| `vedic_backend` | Which path is running |

The library detects the CPU itself. On an AVX-512 VBMI2 CPU (Intel Ice Lake or
newer, AMD Zen 4 or newer) the v13 kernel runs; on every other x86-64 CPU a scalar
path runs, so the library never crashes.

## Build and test (CPU)

```
make          # libvedicbits.so, libvedicbits.a, test_vedic
make test     # 32,366 checks: both backends, every density and length
make compare  # bench_compare: vedic_bits vs scalar-CTZ, byte-LUT, AVX-512 VPCOMPRESSB
```

`make test` prints `32366 / 32366 checks passed -- all correct` (verified).

## GPU (CUDA)

`vedic_bits.cu` is a self-contained CUDA implementation of the same decode —
no thrust/CUB dependency. Pipeline: per-word popcount → **Ūrdhva exclusive
prefix-sum** (own block scan) → **Ekanyūnena** decode, with the same **Bījāṅka**
self-check on the host.

```
nvcc -O3 -arch=sm_75 vedic_bits.cu -o vedic_gpu   # set -arch for your GPU
./vedic_gpu                                        # self-checks correctness, then times it
```

It verifies its output against a CPU reference at every density before printing any
timing. Verified correct on an NVIDIA GTX 1650 Ti (sm_75).

## Use in C

```c
#include "vedic_bits.h"

size_t cap = vedic_capacity(words, nwords);          /* count + 64 slack */
uint32_t *out = malloc(cap * sizeof(uint32_t));
size_t n = vedic_decode(words, nwords, 0, out);      /* 0 = 0-indexed, 1 = 1-indexed */
```

Compile: `gcc -O3 app.c libvedicbits.a -o app`

**Important:** always size the output buffer with `vedic_capacity()`. The fast
kernel writes a little extra (up to 64 values) for speed.

## Use in Python

```python
import numpy as np, vedic_bits as vb
pos = vb.decode(words)            # numpy uint32 array
idx = vb.Index(words)
idx.select(1_000_000); idx.rank(12_500_000)
```

Full example: `python3 example_primes.py` (sieve of primes up to 50M).

## Benchmarks — reproducible, run them yourself

Speed depends heavily on the CPU/GPU, so **run the included benchmarks on your own
machine** rather than trusting a single number:

- **CPU:** `make compare` times vedic_bits against faithful reference
  implementations of the standard techniques these libraries are built on — the
  scalar CTZ/BLSR loop, the 256-entry byte-LUT, and the AVX-512 `VPCOMPRESSB`
  method Lemire popularised. All methods are checked to produce **byte-identical
  output** (a fast wrong answer is still wrong). It prints how many cases
  vedic_bits wins, ties, or loses.
- **Python:** `example_primes.py` compares `vedic_bits.decode` against numpy's
  usual `unpackbits + flatnonzero`.
- **GPU:** `./vedic_gpu` prints end-to-end throughput; compare it against
  `thrust::copy_if` / CUB `DeviceSelect` on your GPU before claiming a speedup.

The headline AVX-512 numbers come from an Ice Lake+/Zen 4+ CPU; on an older CPU the
scalar fallback runs and the gap is smaller. A hand-written kernel does not
automatically beat CUB — measure, then claim.

## Limits (honest)

- **x86-64 CPU + CUDA GPU** for now. No ARM/Apple-silicon port yet.
- Max 2^26 words (512 MB bitset) per decode, because positions are `uint32`.
- **Do not use on secret data.** Timing depends on the data, so crypto keys and
  similar secrets are exposed to timing attacks.
- Vedic maths is not magic. But "work near the base, compute columns in parallel,
  check cheaply" maps surprisingly well onto how modern CPUs and GPUs actually work.

## Where it's useful

Bitmap database indexes, search engines, prime sieves, graph algorithms
(neighbour lists), JSON/CSV structural indexes — anywhere you need the list of
"which bits are set" from a bitset.

## License — dual (free for open source, paid for proprietary)

Dual-licensed: **AGPL-3.0** (free; keep your work open source, including over a network) OR a **commercial license** for closed-source/proprietary/SaaS use. Commercial license: https://github.com/Amanbhaw · https://fiverr.com/amanbhawsar198 — see `LICENSE`.
