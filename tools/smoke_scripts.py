"""Check that the scripts of ``benchmarks/`` still run.

Two checks, from the repository root:

1. every script is parsed, and every name it imports from ``dense_armor`` exists;
2. every script with a ``--smoke`` option is run with it, in a temporary copy of the
   repository so that no committed result is overwritten. It must exit with 0 and the
   JSON files it writes must hold no NaN.

A script with ``--smoke`` is run unless it is in ``NOT_RUN`` with its reason, so a new one
is covered without doing anything. The others are only checked for their imports, and are
counted in the output.

    python tools/smoke_scripts.py
"""

from __future__ import annotations

import ast
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = 300
NOT_RUN = {
    "benchmarks/casper_hours.py": "needs the CASPER recording",
    "benchmarks/casper_hours_episodes.py": "needs the CASPER recording",
    "benchmarks/ctr_delayed_feedback.py": "needs the Criteo file (non commercial)",
    "benchmarks/drones/alfa_actuator.py": "needs the ALFA recordings",
    "benchmarks/lidar_intel.py": "needs the Intel Research Lab log",
    "benchmarks/neural/public_benchmark.py": "downloads public data",
    "benchmarks/video_quality.py": "downloads videos",
}
NEEDS_FORK = {"benchmarks/data_shared_memory.py"}


def scripts() -> list[str]:
    return sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "benchmarks").rglob("*.py")
    )


def missing_imports(path: str) -> list[str]:
    """The names that ``path`` imports from the library and that do not exist."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            wanted = [(node.module or "", a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            wanted = [(a.name, None) for a in node.names]
        else:
            continue
        for module, name in wanted:
            if module.split(".")[0] != "dense_armor":
                continue
            try:
                loaded = importlib.import_module(module)
                if name and name != "*" and not hasattr(loaded, name):
                    importlib.import_module(f"{module}.{name}")
            except Exception as error:
                bad.append(
                    f"{path}:{node.lineno} {module} {name or ''}: {type(error).__name__}: {error}"
                )
    return bad


def has_smoke(path: str) -> bool:
    return any(
        isinstance(node, ast.Constant) and node.value == "--smoke"
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8")))
    )


def nan_files(copy: Path, since: float) -> list[str]:
    found = []
    for file in copy.rglob("*.json"):
        if file.stat().st_mtime >= since and "NaN" in file.read_text(
            encoding="utf-8", errors="replace"
        ):
            found.append(file.relative_to(copy).as_posix())
    return found


def run(path: str, copy: Path) -> str | None:
    """Run one script with ``--smoke``; the reason of a failure, or None."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(copy), str(copy / "tools")]))
    since = time.time()
    try:
        done = subprocess.run(
            [sys.executable, "-m", path[:-3].replace("/", "."), "--smoke"],
            cwd=copy,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return f"still running after {TIMEOUT_S} s"
    if done.returncode:
        return (done.stderr or done.stdout).strip()[-600:] or f"exit {done.returncode}"
    wrong = nan_files(copy, since)
    return f"NaN in {wrong}" if wrong else None


def main() -> int:
    sys.path.insert(0, str(ROOT))
    all_scripts = scripts()
    failures = [m for path in all_scripts for m in missing_imports(path)]
    print(
        f"imports of {len(all_scripts)} scripts checked, {len(failures)} missing",
        flush=True,
    )
    unknown = sorted(
        p for p in NOT_RUN if p.startswith("benchmarks/") and not (ROOT / p).exists()
    )
    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / "repo"
        files = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.split("\n")
        for name in filter(None, files):
            if (ROOT / name).is_file():
                (copy / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, copy / name)
        ran = 0
        for path in all_scripts:
            if not has_smoke(path):
                continue
            if path in NOT_RUN:
                print(f"NOT RUN {path}: {NOT_RUN[path]}", flush=True)
                continue
            if path in NEEDS_FORK and sys.platform == "win32":
                print(f"NOT RUN {path}: needs fork, not on Windows", flush=True)
                continue
            start = time.time()
            reason = run(path, copy)
            ran += 1
            print(
                f"{'FAIL' if reason else 'ok  '} {path} ({time.time() - start:.0f} s)",
                flush=True,
            )
            if reason:
                failures.append(f"{path}: {reason}")
    without = sum(not has_smoke(p) for p in all_scripts)
    print(f"{ran} run, {without} without --smoke (imports only)")
    for line in failures:
        print("FAILED", line)
    if unknown:
        print("note: in NOT_RUN but not in this tree:", ", ".join(unknown))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
