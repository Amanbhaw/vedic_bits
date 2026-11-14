"""Example: list every prime up to 50M with an Eratosthenes sieve, and compare
speed against the usual numpy way.
Run:  python3 example_primes.py
"""
import time

import numpy as np

import vedic_bits as vb


def sieve_bits(limit):
    """Bitset of odd numbers up to limit: bit i set means (2*i+1) is prime."""
    n = limit // 2 + 1
    is_p = np.ones(n, dtype=bool)
    is_p[0] = False                                  # 1 is not prime
    for i in range(1, int(limit ** 0.5) // 2 + 1):
        if is_p[i]:
            p = 2 * i + 1
            is_p[p * p // 2::p] = False
    pad = (-n) % 64
    bits = np.packbits(np.concatenate([is_p, np.zeros(pad, bool)]), bitorder="little")
    return bits.view(np.uint64)


def best(f, reps=7):
    t = min((lambda: (lambda s: (f(), time.perf_counter() - s))(time.perf_counter()))()[1] for _ in range(reps))
    return t


print("backend:", vb.backend())
words = sieve_bits(50_000_000)
print(f"bitset: {words.size:,} words, primes (odd): {vb.count(words):,}")

pos = vb.decode(words)
primes = 2 * pos.astype(np.uint64) + 1
print("first 10 primes (after 2):", primes[:10].tolist(), "| last:", int(primes[-1]))
print("Bijanka check:", vb.check(words, pos))

as_bytes = words.view(np.uint8)
ref = np.flatnonzero(np.unpackbits(as_bytes, bitorder="little")).astype(np.uint32)
assert np.array_equal(ref, pos), "mismatch!"

t_np = best(lambda: np.flatnonzero(np.unpackbits(as_bytes, bitorder="little")))
t_vb = best(lambda: vb.decode(words))
print(f"\nnumpy unpackbits+flatnonzero : {t_np*1e3:8.2f} ms")
print(f"vedic_bits.decode            : {t_vb*1e3:8.2f} ms   -> {t_np/t_vb:.1f}x faster")

idx = vb.Index(words)
j = 1_000_000
print(f"\n{j:,}-th odd prime (select, no full decode): {2*idx.select(j)+1:,}")
r = idx.rank(12_500_000)                              # bits < 12.5M  =  odd numbers < 25M
print(f"primes below 25M (rank + 1, since 2 is also prime): {r + 1:,}")
assert r == int(np.count_nonzero(pos < 12_500_000))
