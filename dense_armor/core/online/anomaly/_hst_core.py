"""The descent of the Half-Space Trees, in the pure-Python mode of Cython.

The file is plain Python and runs as it is. When it is compiled (``cythonize``,
see ``setup.py``), ``COMPILED`` is ``True``, the two functions are C loops over
the arrays of the trees, and ``HalfSpaceTrees`` uses them. The arithmetic is the
one of ``hst.py``: the same comparisons, in the same order, on the same dtype,
so the scores are the same bit for bit.
"""

import cython

COMPILED = cython.compiled


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def terminal_sum(
    r: cython.int[:, ::1],
    feature: cython.Py_ssize_t[:, ::1],
    midpoints: cython.floating[:, ::1],
    x_norm: cython.floating[::1],
    depth: cython.long,
    size_limit: cython.double,
) -> cython.double:
    """Sum over the trees of ``r * 2**k`` of the terminal node of ``x_norm``."""
    tr: cython.Py_ssize_t
    node: cython.Py_ssize_t
    k: cython.long
    rv: cython.int
    total: cython.double = 0.0
    for tr in range(r.shape[0]):
        node = 0
        k = 0
        while True:
            rv = r[tr, node]
            if k == depth or rv <= size_limit:
                total += rv * cython.cast(cython.double, 1 << k)
                break
            if x_norm[feature[tr, node]] <= midpoints[tr, node]:
                node = 2 * node + 1
            else:
                node = 2 * node + 2
            k += 1
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def add_paths(
    mass: cython.int[:, ::1],
    feature: cython.Py_ssize_t[:, ::1],
    midpoints: cython.floating[:, ::1],
    x_norm: cython.floating[::1],
    depth: cython.long,
) -> cython.int:
    """Add 1 to the mass of every node on the path of ``x_norm``, in every tree."""
    tr: cython.Py_ssize_t
    node: cython.Py_ssize_t
    lv: cython.long
    for tr in range(mass.shape[0]):
        node = 0
        mass[tr, 0] += 1
        for lv in range(depth):
            if x_norm[feature[tr, node]] <= midpoints[tr, node]:
                node = 2 * node + 1
            else:
                node = 2 * node + 2
            mass[tr, node] += 1
    return 0
