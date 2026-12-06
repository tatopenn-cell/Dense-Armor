"""Compiled core (Cython), on by default, with a fallback to pure Python.

``pip install .`` compiles two small modules when Cython is available: the window of
``ADWIN`` and the descent of ``HalfSpaceTrees``. The compiled code gives the same results
bit for bit. If Cython is missing, or no C compiler is found, the build goes on without
them and the classes use their Python code, with no error.

    DENSE_ARMOR_CYTHON=0 pip install .    never compile
    DENSE_ARMOR_CYTHON=1 pip install .    compile, and fail if Cython is missing
"""

import os

from setuptools import setup
from setuptools.command.build_ext import build_ext


def _wants_cython() -> bool:
    flag = os.environ.get("DENSE_ARMOR_CYTHON")
    if flag == "0":
        return False
    if flag == "1":
        return True
    try:
        import Cython  # noqa: F401
    except ImportError:
        return False
    return True


class OptionalBuildExt(build_ext):
    """Build the extensions, and go on without them if the build fails.

    With ``DENSE_ARMOR_CYTHON=1`` a failure is an error, so a published wheel is never
    silently built without them.
    """

    def _strict(self) -> bool:
        return os.environ.get("DENSE_ARMOR_CYTHON") == "1"

    def run(self):
        try:
            super().run()
        except Exception as error:
            if self._strict():
                raise
            self.warn(
                f"the compiled core was not built, the pure Python code is used: {error}"
            )

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as error:
            if self._strict():
                raise
            self.warn(
                f"{ext.name} was not built, the pure Python code is used: {error}"
            )


ext_modules = []
if _wants_cython():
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

setup(ext_modules=ext_modules, cmdclass={"build_ext": OptionalBuildExt})
