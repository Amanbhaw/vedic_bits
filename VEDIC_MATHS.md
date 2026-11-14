# The Vedic ideas behind vedic_bits — in plain words, with examples

The problem: given a bitset (bits packed into 64-bit words), write the **position
of every 1**, in order. Example — in `0 1 1 0 1`, the 1s are at positions 2, 3, 5.

Each step below is a real, standard computer-operation. The Vedic sutra is an
**honest mapping** — a way to *think* about it — not a claim of magic. Where each
one lives in the code is noted.

---

### 1. Ekanyūnena — "one less than the one before"

**Idea:** remove the lowest `1` in a single step.
**Formula:** `x AND (x − 1)`.
**Example:** `0110100` → `0110000` — the lowest 1 is gone.
So the decoder jumps straight from one 1 to the next instead of testing every bit.
**In code:** the scalar loop `while (W) { out = ctz(W); W &= W - 1; }`
(`vedic_bits.c`), and the GPU `decode_kernel` (`vedic_bits.cu`).

### 2. Nikhilam — "all from 9, and the last from 10"

**Idea:** work relative to a base.
**Example (decimal):** `1000 − 237 = 763` by taking each digit from 9 (and the last
from 10). In binary this is just a flip: `1111 − 1010 = 0101`.
Here it becomes the question *"is this block mostly empty or mostly full?"*, and the
block takes the path that suits it.
**In code:** the `T < 64` / `T <= 40*64` / else branches in `decode_v13`.

### 3. Ūrdhva-Tiryagbhyām — "vertically and crosswise"

**Idea:** compute running totals for many lanes at once.
**Example:** counts `[2, 3, 1, 4]`, running totals → `2, 5, 6, 10`. One operation
tells every group where to start writing, so all groups work in parallel.
**In code:** on CPU, the multiply `x * 0x0101010101010101` turns 8 byte-counts into
8 running offsets (`urdhva_word`). On GPU, the exclusive **prefix-sum** of per-word
counts gives each word its exact output offset (`dev_exclusive_scan`). This running-
sum step is the heart of every GPU stream-compaction.

### 4. Pingala's Prastāra — patterns built from smaller patterns

**Idea:** first ask which big regions have any 1 at all, skip the empty ones, then
look inside only the useful ones.
**Analogy:** check which floors of a building have a light on before checking rooms.
**In code:** the `Z` summary mask in `decode_v13` (a bit per word that says
"non-empty"), and `if (!W) continue;` in the GPU kernel.

### 5. Bījāṅka — the digit-sum check

**Idea:** check a result cheaply without redoing the whole work.
**Example (school):** verify `23 × 12 = 276` with digit sums instead of multiplying
again.
**Here:** there's a formula that gives the **sum of all set-bit positions** directly
from the words — `S(W) = Σ_j 2^j · popcount(W & M_j)`. Add the count, compare with
the sum of the produced output. If they disagree, the output is wrong — caught in
O(1) per word, **without decoding again**. Most SIMD decoders ship no such check.
**In code:** `vedic_check` (`vedic_bits.c`) and `bijanka_ok` (`vedic_bits.cu`).

### 6. Sthira-Chala — "fixed vs flexible" (the one new rule)

**Idea:** for each block, decide whether to write a **fixed** amount (no per-block
decision cost) or only **what's needed** (less memory traffic). A small choice that
removed the last weak spot in testing.
**In code:** the `chala` branch inside the `VPCOMPRESSB` path of `decode_v13`.

---

## So how good is it, honestly?

- The individual tricks (TZCNT, VPCOMPRESSB, SWAR popcount, prefix-sum compaction)
  are **well known** — Lemire and simdjson made the AVX-512 ones famous.
- What's **this library's own**: putting them behind a **single-pass
  density-adaptive** dispatch, adding a **cheap self-verification** (Bījāṅka), and
  shipping the same design on **CPU and GPU**.
- It is **not** a magic formula that beats every algorithm, and it does **not** make
  "infinitely fast" claims. It's one well-scoped problem, done carefully, with
  reproducible benchmarks you can run yourself (`make compare`, `./vedic_gpu`).

That honesty is the point: the value is a real, verifiable tool plus a genuinely
nice mapping from Pingala's 2,000-year-old binary mathematics onto how modern
hardware actually works.
