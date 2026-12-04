"""Tests for the catalog (item D)."""
import ast
import builtins
import os
import subprocess
import time
from pathlib import Path

from dense_armor.usable import catalog as ct

REPO = ct.REPO


# --------------------------------------------------------------
# Independent count: an ast script that applies the same rules
# --------------------------------------------------------------
def _independent_count(repo: Path) -> int:
    """Count the public classes with the rules of build_catalog, without
    importing the catalog: its own ast reading, its own copy of the rules.
    """
    ABSTRACT = {
        "Estimator", "Classifier", "Regressor", "Transformer",
        "AnomalyDetector", "DriftDetector", "Root", "Signal",
    }
    ROLES = ABSTRACT - {"Estimator", "Root", "Signal"}
    SKIP_SUFFIX = ("Config",)
    classes = []
    idx: dict[str, ast.ClassDef] = {}
    for p in sorted((repo / "dense_armor").rglob("*.py")):
        rel = p.relative_to(repo).parts
        if "__pycache__" in p.parts:
            continue
        if len(rel) >= 2 and rel[0] == "dense_armor" and rel[1] == "usable":
            continue
        if p.name.startswith("_") and p.name != "__init__.py":
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes.append((p, node))
                idx.setdefault(node.name, node)

    def role_of(node: ast.ClassDef, seen: tuple = ()) -> str | None:
        for b in node.bases:
            name = b.id if isinstance(b, ast.Name) else getattr(b, "attr", None)
            if name in ROLES:
                return name
            if name in idx and name not in seen:
                found = role_of(idx[name], seen + (name,))
                if found:
                    return found
        return None

    def is_exc(node: ast.ClassDef, seen: tuple = ()) -> bool:
        for b in node.bases:
            name = b.id if isinstance(b, ast.Name) else getattr(b, "attr", None)
            builtin = getattr(builtins, name, None) if name else None
            if isinstance(builtin, type) and issubclass(builtin, BaseException):
                return True
            if name in idx and name not in seen and is_exc(idx[name], seen + (name,)):
                return True
        return False

    n = 0
    for p, node in classes:
        name = node.name
        if (
            name.startswith("_")
            or name in ABSTRACT
            or name.endswith(SKIP_SUFFIX)
            or is_exc(node)
        ):
            continue
        rel = p.relative_to(repo).parts
        sub = rel[rel.index("core") + 1 : -1] if "core" in rel else rel[1:-1]
        domain = sub[-1] if sub else "core"
        # the folders of the contracts, the checks and the servers hold classes
        # that are not primitives, unless they carry a role; the bridges are
        # listed, so that a job can reach them
        if domain in ("roles", "checks", "mcp_server") and not role_of(node):
            continue
        n += 1
    # the public functions of the audio modules are listed too
    for p in sorted((repo / "dense_armor" / "core" / "audio").glob("*.py")):
        if p.name.startswith("_"):
            continue
        n += sum(
            isinstance(x, ast.FunctionDef) and not x.name.startswith("_")
            for x in ast.parse(p.read_text(encoding="utf-8")).body
        )
    return n


# --------------------------------------------------------------
# The number matches that of the independent script
# --------------------------------------------------------------
def test_catalog_count_matches_independent():
    cat = ct.get_catalog(REPO, refresh=True)
    assert len(cat) == _independent_count(REPO), (
        f"catalog: {len(cat)} rows; the independent count says "
        f"{_independent_count(REPO)}."
    )


def test_catalog_no_usable_classes():
    """The CLI does not count itself in the catalog."""
    cat = ct.get_catalog(REPO)
    usa = [r for r in cat if r["module"].startswith("dense_armor.usable")]
    assert usa == [], f"trovate nel catalogo: {[r['name'] for r in usa]}"


def test_catalog_no_mentions_field():
    """The citation count has been removed."""
    cat = ct.get_catalog(REPO)
    assert cat, "catalogo vuoto"
    for r in cat:
        assert "mentions" not in r, f"mentions presente in {r['name']}"


def test_catalog_no_load_priors():
    """load_priors is dead code."""
    assert not hasattr(ct, "load_priors"), "load_priors deve essere stata rimossa"


# --------------------------------------------------------------
# Homonyms: classes with the same name in different folders
# --------------------------------------------------------------
def test_homonyms_have_dir_suffix():
    """KNNClassifier exists in core and in ml; at least one of the two rows
    has the suffix [dir]."""
    cat = ct.get_catalog(REPO)
    knn = [r for r in cat if r["class"] == "KNNClassifier"]
    assert len(knn) >= 2, f"KNNClassifier: {len(knn)} righe (atteso >= 2)"
    con_suffisso = [r for r in knn if "[" in r["name"]]
    assert con_suffisso, "nessuna riga KNNClassifier ha [dir]"


def test_every_name_is_unique():
    """After the renaming, no name repeats."""
    cat = ct.get_catalog(REPO)
    nomi = [r["name"] for r in cat]
    dup = {n for n in nomi if nomi.count(n) > 1}
    assert not dup, f"nomi duplicati: {sorted(dup)[:5]}"


# --------------------------------------------------------------
# Tempi (criterio item D)
# --------------------------------------------------------------
def test_cache_cold_under_3s():
    """Build without cache: median of 3 runs, limit 3 s, 8 s on CI.

    A single run is noisy on machines with few cores (Colab: 2).
    The median measures the typical value, not the outlier. On the shared
    CI runners the median itself reached 4.7 s with nothing changed in the
    catalog, so the limit there only catches a large slowdown.
    """
    limite = 8.0 if os.environ.get("CI") else 3.0
    tempi = []
    for _ in range(3):
        t0 = time.perf_counter()
        ct.build_catalog(REPO)
        tempi.append(time.perf_counter() - t0)
    mediana = sorted(tempi)[1]
    assert mediana < limite, (
        f"build fredda mediana: {mediana * 1e3:.0f} ms (limite {limite * 1e3:.0f}); "
        f"run: {[round(t * 1e3) for t in tempi]}"
    )


def test_cache_warm_under_500ms(monkeypatch):
    """Read from the cache: median of 3 reads, limit 500 ms.

    A rebuild fails the test at once, so the time is that of a real read of
    the cache. The message also gives the time of ``git rev-parse``, which
    ``get_catalog`` runs on every read.
    """
    ct.get_catalog(REPO, refresh=True)  # writes the cache

    def rebuilt(repo):
        raise AssertionError("the cache was not used: build_catalog was called")

    monkeypatch.setattr(ct, "build_catalog", rebuilt)
    tempi = []
    for _ in range(3):
        t0 = time.perf_counter()
        ct.get_catalog(REPO, refresh=False)
        tempi.append(time.perf_counter() - t0)
    mediana = sorted(tempi)[1]
    t0 = time.perf_counter()
    subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True)
    git = time.perf_counter() - t0
    assert mediana < 0.5, (
        f"warm cache median: {mediana * 1e3:.0f} ms (limit 500); "
        f"reads: {[round(t * 1e3) for t in tempi]}; git rev-parse: {git * 1e3:.0f} ms"
    )


# --------------------------------------------------------------
# Cache invalidated when the SHA changes
# --------------------------------------------------------------
def test_cache_version_is_v9():
    """The cache version is 9 after the exceptions are told by their bases, not by their names."""
    cache = ct.HERE / "catalog.json"
    if cache.exists():
        import json
        d = json.loads(cache.read_text(encoding="utf-8"))
        assert d.get("v") == 9, f"v: {d.get('v')} (atteso 9)"


def test_cache_invalidated_on_refresh():
    """refresh=True recomputes even if the cache is fresh."""
    ct.get_catalog(REPO, refresh=True)
    t0 = time.perf_counter()
    ct.get_catalog(REPO, refresh=True)
    t = time.perf_counter() - t0
    # must not use the cache (must recompute)
    assert t >= 0.05, f"refresh troppo veloce: {t * 1e3:.0f} ms (non ha ricalcolato?)"


def test_audio_functions_are_listed_with_their_kind():
    cat = ct.get_catalog(REPO, refresh=True)
    funcs = [r for r in cat if r.get("kind") == "function"]
    assert len(funcs) >= 60 and {r["domain"] for r in funcs} == {"audio"}
    assert {"stft", "lowpass", "get_window"} <= {r["class"] for r in funcs}
    assert all(r.get("kind") == "class" for r in cat if r not in funcs)


# --------------------------------------------------------------
# An exception is told by its bases, not by the name of the class
# --------------------------------------------------------------
def test_catalog_lists_the_error_metrics_and_no_exceptions():
    """MeanAbsoluteError, MeanSquaredError and RootMeanSquaredError are metrics; ActionRejected, ConstraintViolation and NeedsLabels are exceptions."""
    names = {r["class"] for r in ct.get_catalog(REPO, refresh=True)}
    for metric in ("MeanAbsoluteError", "MeanSquaredError", "RootMeanSquaredError"):
        assert metric in names, f"{metric} manca dal catalogo"
    for exc in ("ActionRejected", "ConstraintViolation", "NeedsLabels", "MemoryPressureError"):
        assert exc not in names, f"{exc} e' un'eccezione e non deve essere nel catalogo"
