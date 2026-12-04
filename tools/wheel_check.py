"""Check a built wheel: the compiled cores are in use and give the results of the Python code.

    python tools/wheel_check.py <repository root>

The two identity test files are copied to an empty folder and run against the
installed package, so the sources of the repository are not imported.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = (
    "test/core/online/drift/test_adwin_core.py",
    "test/core/online/anomaly/test_hst_core.py",
)
PROBE = (
    "from dense_armor.core.online.drift import adwin; "
    "from dense_armor.core.online.anomaly import hst; "
    "print(adwin.__file__); "
    "assert adwin._FAST and hst._FAST, 'the compiled core is not in use'"
)


def main(root: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        for name in TESTS:
            shutil.copy(root / name, tmp)
        subprocess.run([sys.executable, "-c", PROBE], cwd=tmp, check=True)
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp, "."],
            cwd=tmp,
        ).returncode


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
