"""Dataflow: describe where each signal comes from, then build the DAG.

References:
    Kahn (1962), "Topological sorting of large networks", CACM
    (bibliographic only).
"""

from __future__ import annotations

from typing import Any

from dense_armor.core.graph.dag import ExecutionDAG
from dense_armor.core.graph.provenance import Provenance


class Dataflow:
    """A description of estimators and of the flow of signals between them.

    A source takes a signal given to ``ExecutionDAG.run``; every other
    node takes the output of the node it comes ``after``. ``build()``
    gives the :class:`ExecutionDAG` that runs it, and ``lineage(name)``
    says through which nodes a signal reached ``name``.

    Raises:
        ValueError: on a name used twice, or on a node that comes after
            a name that was not declared before it, or on a join whose
            estimator does not have ``fan_in = True``.

    Examples:
        >>> class E:
        ...     pass
        >>> d = Dataflow().source("raw", E()).then("clean", E(), after="raw")
        >>> d.lineage("clean")
        ['raw', 'clean']
    """

    def __init__(self) -> None:
        self._nodes: dict[str, Any] = {}
        self._after: dict[str, list[str]] = {}

    def source(self, name: str, estimator: Any) -> Dataflow:
        """Declare a node that receives a signal from outside."""
        self._declare(name, estimator, [])
        return self

    def then(self, name: str, estimator: Any, after: str) -> Dataflow:
        """Declare a node that receives the output of ``after``."""
        if after not in self._nodes:
            raise ValueError(f"unknown node {after!r}: declare it before {name!r}")
        self._declare(name, estimator, [after])
        return self

    def join(self, name: str, estimator: Any, after: list[str]) -> Dataflow:
        """Declare a join: a node that receives the outputs of several nodes.

        The estimator must have ``fan_in = True`` and is called with a
        dict ``{name: Signal | None}`` in the order of ``after``.
        """
        if not getattr(estimator, "fan_in", False):
            raise ValueError(f"node {name!r} needs fan_in = True to join nodes")
        if not after or len(set(after)) != len(after):
            raise ValueError(f"join {name!r} needs distinct nodes in after")
        for a in after:
            if a not in self._nodes:
                raise ValueError(f"unknown node {a!r}: declare it before {name!r}")
        self._declare(name, estimator, list(after))
        return self

    def _declare(self, name: str, estimator: Any, after: list[str]) -> None:
        if name in self._nodes:
            raise ValueError(f"node {name!r} already declared")
        self._nodes[name] = estimator
        self._after[name] = after

    def lineage(self, name: str) -> list[str]:
        """The nodes from the source down to ``name``, in order."""
        if name not in self._nodes:
            raise ValueError(f"unknown node {name!r}")
        seen = {name}
        stack = [name]
        while stack:
            for a in self._after[stack.pop()]:
                if a not in seen:
                    seen.add(a)
                    stack.append(a)
        return [n for n in self._nodes if n in seen]

    def edges(self) -> list[tuple[str, str]]:
        """The flows as ``(from, to)``, in the order they were declared."""
        return [(a, n) for n, after in self._after.items() for a in after]

    def build(self, provenance: Provenance | None = None) -> ExecutionDAG:
        """The :class:`ExecutionDAG` of this flow."""
        return ExecutionDAG(self._nodes, self.edges(), provenance=provenance)
