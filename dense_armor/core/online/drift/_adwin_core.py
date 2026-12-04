"""ADWIN on flat arrays, in the pure-Python mode of Cython.

The file is plain Python and runs as it is. Compiled (``cythonize``), the
window is a set of C arrays and ``update`` does not touch a Python object. The
operations and their order are those of ``adwin.py``, so the flags, the sums and
the variance are the same bit for bit.

Level ``i`` holds the buckets that pack ``2**i`` samples, the oldest first, in
row ``i`` of the arrays; a row has room for ``max_buckets + 2`` buckets.
"""

import math

import cython
import numpy as np

if cython.compiled:
    from cython.cimports.libc.math import fabs, isfinite, log, sqrt
else:
    from math import fabs, isfinite, log, sqrt

COMPILED = cython.compiled
_LEVELS = 64


@cython.cclass
class FlatADWIN:
    delta: cython.double
    max_window: cython.longlong
    min_sub: cython.longlong
    max_buckets: cython.longlong
    clock: cython.longlong
    reset_on_drift: cython.bint
    _tot: cython.double[:, ::1]
    _m2: cython.double[:, ::1]
    _lo: cython.double[:, ::1]
    _hi: cython.double[:, ::1]
    _cnt_n: cython.longlong[:, ::1]
    _cnt: cython.longlong[::1]
    _nlev: cython.longlong
    _total: cython.double
    _n: cython.longlong
    _min: cython.double
    _max: cython.double
    _ticks: cython.longlong
    _flag: cython.bint
    _missing: cython.longlong

    def __init__(
        self,
        delta: cython.double = 0.002,
        max_window: object = None,
        min_sub: cython.longlong = 2,
        max_buckets: cython.longlong = 5,
        clock: cython.longlong = 1,
        reset_on_drift: cython.bint = True,
    ):
        cap = max_buckets + 2
        self.delta = delta
        self.max_window = -1 if max_window is None else max_window
        self.min_sub = min_sub
        self.max_buckets = max_buckets
        self.clock = clock
        self.reset_on_drift = reset_on_drift
        self._tot = np.zeros((_LEVELS, cap))
        self._m2 = np.zeros((_LEVELS, cap))
        self._lo = np.zeros((_LEVELS, cap))
        self._hi = np.zeros((_LEVELS, cap))
        self._cnt_n = np.zeros((_LEVELS, cap), dtype=np.int64)
        self._cnt = np.zeros(_LEVELS, dtype=np.int64)
        self._missing = 0
        self._clear()

    @cython.cfunc
    def _clear(self):
        self._cnt[:] = 0
        self._nlev = 1
        self._total = 0.0
        self._n = 0
        self._min = math.inf
        self._max = -math.inf
        self._ticks = 0
        self._flag = False

    def reset(self):
        self._clear()
        self._missing = 0

    def __reduce__(self):
        args = (
            self.delta,
            None if self.max_window < 0 else self.max_window,
            self.min_sub,
            self.max_buckets,
            self.clock,
            bool(self.reset_on_drift),
        )
        arrays = (
            np.array(self._tot),
            np.array(self._m2),
            np.array(self._lo),
            np.array(self._hi),
            np.array(self._cnt_n),
            np.array(self._cnt),
        )
        scalars = (
            self._nlev,
            self._total,
            self._n,
            self._min,
            self._max,
            self._ticks,
            bool(self._flag),
            self._missing,
        )
        return (FlatADWIN, args, (arrays, scalars))

    def __eq__(self, other):
        if not isinstance(other, FlatADWIN):
            return NotImplemented
        a = self.__reduce__()
        b = other.__reduce__()
        return (
            a[1] == b[1]
            and a[2][1] == b[2][1]
            and all(np.array_equal(u, v) for u, v in zip(a[2][0], b[2][0]))
        )

    __hash__ = None

    def __setstate__(self, state):
        arrays, scalars = state
        for view, saved in zip(
            (self._tot, self._m2, self._lo, self._hi, self._cnt_n, self._cnt), arrays
        ):
            np.asarray(view)[...] = saved
        (
            self._nlev,
            self._total,
            self._n,
            self._min,
            self._max,
            self._ticks,
            self._flag,
            self._missing,
        ) = scalars

    @property
    def drift_detected(self):
        return bool(self._flag)

    @property
    def n_missing(self):
        return self._missing

    def state(self):
        return (self._n, self._total, self._variance(), self._min, self._max)

    @cython.cfunc
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.cdivision(True)
    def _add(self, x: cython.double):
        i: cython.longlong
        j: cython.longlong
        c: cython.longlong
        n1: cython.longlong
        n2: cython.longlong
        gap: cython.double
        c = self._cnt[0]
        self._tot[0, c] = x
        self._m2[0, c] = 0.0
        self._cnt_n[0, c] = 1
        self._lo[0, c] = x
        self._hi[0, c] = x
        self._cnt[0] = c + 1
        self._total += x
        self._n += 1
        if x < self._min:
            self._min = x
        if x > self._max:
            self._max = x
        i = 0
        while i < self._nlev and self._cnt[i] > self.max_buckets:
            n1 = self._cnt_n[i, 0]
            n2 = self._cnt_n[i, 1]
            gap = self._tot[i, 1] / n2 - self._tot[i, 0] / n1
            if i + 1 >= self._nlev:
                self._nlev += 1
            c = self._cnt[i + 1]
            self._tot[i + 1, c] = self._tot[i, 0] + self._tot[i, 1]
            self._m2[i + 1, c] = (
                self._m2[i, 0] + self._m2[i, 1] + gap * gap * n1 * n2 / (n1 + n2)
            )
            self._cnt_n[i + 1, c] = n1 + n2
            self._lo[i + 1, c] = (
                self._lo[i, 0] if self._lo[i, 0] < self._lo[i, 1] else self._lo[i, 1]
            )
            self._hi[i + 1, c] = (
                self._hi[i, 0] if self._hi[i, 0] > self._hi[i, 1] else self._hi[i, 1]
            )
            self._cnt[i + 1] = c + 1
            c = self._cnt[i] - 2
            for j in range(c):
                self._tot[i, j] = self._tot[i, j + 2]
                self._m2[i, j] = self._m2[i, j + 2]
                self._cnt_n[i, j] = self._cnt_n[i, j + 2]
                self._lo[i, j] = self._lo[i, j + 2]
                self._hi[i, j] = self._hi[i, j + 2]
            self._cnt[i] = c
            i += 1

    @cython.cfunc
    @cython.boundscheck(False)
    @cython.wraparound(False)
    def _remove_oldest(self):
        level: cython.longlong
        j: cython.longlong
        c: cython.longlong
        lo: cython.double
        hi: cython.double
        level = self._nlev - 1
        while level >= 0:
            c = self._cnt[level]
            if c > 0:
                self._total -= self._tot[level, 0]
                self._n -= self._cnt_n[level, 0]
                for j in range(c - 1):
                    self._tot[level, j] = self._tot[level, j + 1]
                    self._m2[level, j] = self._m2[level, j + 1]
                    self._cnt_n[level, j] = self._cnt_n[level, j + 1]
                    self._lo[level, j] = self._lo[level, j + 1]
                    self._hi[level, j] = self._hi[level, j + 1]
                self._cnt[level] = c - 1
                lo = math.inf
                hi = -math.inf
                for level in range(self._nlev):
                    for j in range(self._cnt[level]):
                        if self._lo[level, j] < lo:
                            lo = self._lo[level, j]
                        if self._hi[level, j] > hi:
                            hi = self._hi[level, j]
                self._min = lo
                self._max = hi
                return
            level -= 1

    @cython.cfunc
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.cdivision(True)
    def _variance(self) -> cython.double:
        level: cython.longlong
        j: cython.longlong
        n: cython.longlong
        bn: cython.longlong
        n_new: cython.longlong
        mean: cython.double
        m2: cython.double
        gap: cython.double
        n = 0
        mean = 0.0
        m2 = 0.0
        for level in range(self._nlev):
            for j in range(self._cnt[level]):
                bn = self._cnt_n[level, j]
                gap = self._tot[level, j] / bn - mean
                n_new = n + bn
                m2 += self._m2[level, j] + gap * gap * n * bn / n_new
                mean += gap * bn / n_new
                n = n_new
        if n:
            return m2 / n
        return 0.0

    @cython.cfunc
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.cdivision(True)
    def _drift(self) -> cython.bint:
        n: cython.longlong
        level: cython.longlong
        j: cython.longlong
        left_n: cython.longlong
        n1: cython.longlong
        prev_n: cython.longlong
        first: cython.bint
        r: cython.double
        ln_n: cython.double
        delta_prime: cython.double
        lg: cython.double
        var: cython.double
        total: cython.double
        left_sum: cython.double
        prev_total: cython.double
        m: cython.double
        eps: cython.double
        n = self._n
        if n < 2 * self.min_sub:
            return False
        r = self._max - self._min
        if r <= 1e-12:
            r = 1.0
        if n > 1:
            ln_n = log(n)
        else:
            ln_n = 1.0
        if ln_n > 0.0:
            delta_prime = self.delta / ln_n
        else:
            delta_prime = self.delta
        lg = log(2.0 / delta_prime)
        var = self._variance()
        total = self._total
        left_sum = 0.0
        left_n = 0
        prev_total = 0.0
        prev_n = 0
        first = True
        level = self._nlev - 1
        while level >= 0:
            for j in range(self._cnt[level]):
                if not first:
                    left_sum += prev_total
                    left_n += prev_n
                    n1 = n - left_n
                    if left_n >= self.min_sub and n1 >= self.min_sub:
                        m = cython.cast(cython.double, left_n * n1) / cython.cast(
                            cython.double, left_n + n1
                        )
                        eps = sqrt(2.0 / m * var * lg) + 2.0 * r / (3.0 * m) * lg
                        if fabs(left_sum / left_n - (total - left_sum) / n1) > eps:
                            return True
                first = False
                prev_total = self._tot[level, j]
                prev_n = self._cnt_n[level, j]
            level -= 1
        return False

    def update(self, x: cython.double):
        self._flag = False
        if not isfinite(x):
            self._missing += 1
            return self
        self._add(x)
        if self.max_window >= 0 and self._n > self.max_window:
            self._remove_oldest()
        self._ticks += 1
        if self._ticks % self.clock == 0:
            if self.reset_on_drift:
                if self._drift():
                    self._clear()
                    self._flag = True
            else:
                while self._drift():
                    self._flag = True
                    self._remove_oldest()
        return self
