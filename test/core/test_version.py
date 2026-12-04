import re
from pathlib import Path

import dense_armor


def test_the_version_of_the_package_is_the_one_of_pyproject():
    text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version = "(.*)"', text, re.M).group(1)
    assert dense_armor.__version__ == declared
