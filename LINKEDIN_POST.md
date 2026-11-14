# LinkedIn post (copy-paste ready)

> Fill the [bracketed] numbers from your own runs:
>   - `make compare` on an AVX-512 CPU  -> the "faster in X of Y" line + sparse/clustered multipliers
>   - `python3 example_primes.py`       -> the numpy multiplier
> Keep ONE test number (32,366). Make exactly one repo PUBLIC for the link.

---

**Can a 2,000-year-old Indian idea make a modern CPU (and GPU) faster? I built it, benchmarked it, and I'm being precise about the result.**

Over 2,000 years ago Acharya Pingala described binary patterns in his *Chandaḥśāstra* — short/long syllables, with methods to turn a number into its pattern and back. I wanted to test that thinking on a hot modern problem: **given a long string of bits, list the position of every 1.** Databases, search engines, JSON parsers and prime sieves do this billions of times a day.

So I built a small C library (Python wrapper + CUDA version included), each step shaped by a Vedic idea:

🔹 **Ekanyūnena** → `x & (x−1)` clears the lowest 1-bit in one step
🔹 **Ūrdhva-Tiryagbhyām** → one multiply (CPU) / a prefix-sum (GPU) gives running offsets for all lanes at once
🔹 **Nikhilam** → a cheap "mostly-empty vs mostly-full?" test picks the path per block
🔹 **Pingala's Prastāra** → a small summary skips whole empty regions
🔹 **Bījāṅka** (digit-sum check) → verifies the output *without decoding it again*

**What's actually new (precisely):** the building blocks — TZCNT, VPCOMPRESSB, SWAR popcount, prefix-sum compaction — are well known; Lemire and simdjson made the AVX-512 version famous. What I couldn't find packaged anywhere else is this *combination*: a decoder that **adapts to data density in a single pass** and can **verify its own output in O(1) per word, without re-decoding**. A self-verifying, density-adaptive decoder — on CPU and GPU. I also added one rule, **Sthira-Chala** ("fixed vs flexible"), that picks a fixed or minimal store width per block to cut memory traffic.

**Results — reproducible, the benchmark is in the repo (`make compare`):**
I compare against faithful reference implementations of the standard techniques these libraries use: the scalar CTZ/BLSR loop, the 256-entry byte-LUT, and the AVX-512 VPCOMPRESSB method Lemire popularised. Every method is checked to produce **byte-identical output** — a fast wrong answer is still wrong.

On an Intel Xeon w/ AVX-512, median of 31 runs:
✅ Faster in **[X] of [Y]** cases, equal in the rest
✅ **[X.X]×** faster on sparse, **[X.X]×** on clustered data
✅ Primes up to 50M: about **[XX]×** faster than numpy's usual `unpackbits + flatnonzero`
✅ **32,366** correctness checks pass (both backends, every density & length)
✅ CUDA version self-checks correct on every density; benchmark it against CUB on your GPU

Run `make compare` on your own machine — I'd love AMD Zen 4 and newer Intel numbers.

**Honest limits:** AVX-512 fast path needs Ice Lake+/Zen 4+ (else a scalar fallback runs); x86-64 + CUDA only for now (no ARM/Apple port yet); not for secret data (timing depends on the data). Vedic maths isn't magic — but "work near the base, compute columns in parallel, check cheaply" maps surprisingly well onto how CPUs and GPUs actually work.

👉 If you have a faster approach, I genuinely want to see it — drop it in the comments. And if you run it on a bigger GPU or an AMD Zen 4 chip, please share your numbers; I'll add good results (with credit) to the repo.

🔗 Code + benchmark: [GitHub link]
Feedback from SIMD / database / compiler / CUDA folks very welcome 🙏

#VedicMaths #IndianKnowledgeSystems #Pingala #SIMD #AVX512 #CUDA #GPU #HPC #Intel #AMD #Nvidia #Performance #OpenSource #CPlusPlus #Python

---
Tagging notes (honest):
- Hashtags like #Intel #AMD #Nvidia are fine — they're topic tags.
- Do NOT @-mention those companies to imply they endorse this. That reads as spam and SIMD folks mock it.
- DO credit Daniel Lemire (you build on his VPCOMPRESSB technique) — honest credit earns respect, e.g. "builds on @Daniel Lemire's AVX-512 decoding work."
- Post in the morning (US/EU hours) on a weekday for reach; reply to every technical comment.
