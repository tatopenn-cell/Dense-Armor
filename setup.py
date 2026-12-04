"""Optional compiled core (Cython), off by default.

``pip install .`` builds the pure-Python package, as always. With the variable
``DENSE_ARMOR_CYTHON=1`` (and Cython and a C compiler installed) two small
modules are compiled: the window of ``ADWIN`` and the descent of
``HalfSpaceTrees``. The compiled code gives the same results bit for bit;
without it the classes use their Python code.

    pip install cython
    DENSE_ARMOR_CYTHON=1 pip install --no-build-isolation .
"""

import os

from setuptools import setup

ext_modules = []
if os.environ.get("DENSE_ARMOR_CYTHON") == "1":
    from Cython.Build import cythonize
    from setuptools import Extension

    flags = ["-ffp-contract=off"] if os.name != "nt" else ["/fp:precise"]
    ext_modules = cythonize(
        [
            Extension(
                "dense_armor.core.online.drift._adwin_core",
                ["dense_armor/core/online/drift/_adwin_core.py"],
                extra_compile_args=flags,
                optional=True,
            ),
            Extension(
                "dense_armor.core.online.anomaly._hst_core",
                ["dense_armor/core/online/anomaly/_hst_core.py"],
                extra_compile_args=flags,
                optional=True,
            ),
        ],
        language_level=3,
    )

setup(ext_modules=ext_modules)
