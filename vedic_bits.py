"""vedic_bits — Python wrapper (ctypes + numpy)

Usage:
    import numpy as np, vedic_bits as vb
    words = np.array([...], dtype=np.uint64)      # bitset
    pos = vb.decode(words)                        # position of every 1 bit (numpy uint32)
    vb.count(words); vb.backend()
    idx = vb.Index(words); idx.select(j); idx.rank(i)

Build the shared library first:  make   (or)  gcc -O3 -march=x86-64-v2 -fPIC -shared vedic_bits.c -o libvedicbits.so
"""
import ctypes
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_here, "libvedicbits.so"))

_u64p = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
_u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")

_lib.vedic_backend.restype = ctypes.c_char_p
_lib.vedic_count.argtypes = [_u64p, ctypes.c_size_t]
_lib.vedic_count.restype = ctypes.c_uint64
_lib.vedic_decode.argtypes = [_u64p, ctypes.c_size_t, ctypes.c_uint32, _u32p]
_lib.vedic_decode.restype = ctypes.c_size_t
_lib.vedic_check.argtypes = [_u64p, ctypes.c_size_t, ctypes.c_uint32, _u32p, ctypes.c_size_t]
_lib.vedic_check.restype = ctypes.c_int

SLACK = 64


class _Index(ctypes.Structure):
    _fields_ = [("words", ctypes.c_void_p), ("nwords", ctypes.c_size_t),
                ("super", ctypes.c_void_p), ("nsuper", ctypes.c_size_t), ("total", ctypes.c_uint64)]


_lib.vedic_index_build.argtypes = [ctypes.POINTER(_Index), _u64p, ctypes.c_size_t]
_lib.vedic_index_build.restype = ctypes.c_int
_lib.vedic_index_free.argtypes = [ctypes.POINTER(_Index)]
_lib.vedic_rank.argtypes = [ctypes.POINTER(_Index), ctypes.c_uint64]
_lib.vedic_rank.restype = ctypes.c_uint64
_lib.vedic_select.argtypes = [ctypes.POINTER(_Index), ctypes.c_uint64]
_lib.vedic_select.restype = ctypes.c_int64


def _as_words(words):
    w = np.ascontiguousarray(words, dtype=np.uint64)
    if w.ndim != 1:
        raise ValueError("words must be a 1-D uint64 array")
    return w


def backend():
    return _lib.vedic_backend().decode()


def count(words):
    w = _as_words(words)
    return int(_lib.vedic_count(w, w.size))


def decode(words, start=0):
    """Position of every 1 bit (ascending) as a numpy uint32 array."""
    w = _as_words(words)
    out = np.empty(count(w) + SLACK, dtype=np.uint32)
    n = _lib.vedic_decode(w, w.size, start, out)
    if n == ctypes.c_size_t(-1).value:
        raise ValueError("input too large: positions would not fit in uint32")
    return out[:n]


def check(words, positions, start=0):
    w = _as_words(words)
    p = np.ascontiguousarray(positions, dtype=np.uint32)
    return bool(_lib.vedic_check(w, w.size, start, p, p.size))


class Index:
    """Rank/Select: jump straight to any 1 bit without a full decode."""

    def __init__(self, words):
        self._w = _as_words(words)          # must keep a reference alive
        self._idx = _Index()
        if _lib.vedic_index_build(ctypes.byref(self._idx), self._w, self._w.size) != 0:
            raise MemoryError
        self.total = int(self._idx.total)

    def rank(self, i):
        """How many 1s lie before bit i."""
        return int(_lib.vedic_rank(ctypes.byref(self._idx), i))

    def select(self, j):
        """Bit position of the j-th 1 (counted from 0), or -1."""
        return int(_lib.vedic_select(ctypes.byref(self._idx), j))

    def __del__(self):
        try:
            _lib.vedic_index_free(ctypes.byref(self._idx))
        except Exception:
            pass
