"""Tests for the joins (fan-in) of ExecutionDAG and Dataflow."""

import pytest

from dense_armor.core.graph import ExecutionDAG
from dense_armor.core.graph.dataflow import Dataflow
from dense_armor.core.graph.provenance import Provenance
from dense_armor.roles import Signal


def _sig(v):
    return Signal([float(v)], names=["v"], units=[""])


class _Blocker:
    def __call__(self, x):
        return None

    blocked = 0


class _Join:
    fan_in = True

    def __init__(self):
        self.seen = []

    def __call__(self, inputs):
        self.seen.append(inputs)
        return _sig(sum(float(s["v"]) for s in inputs.values() if s is not None))


class _Same:
    def transform_one(self, x):
        return {"v": float(x["v"])}


def _graph(join, edges):
    nodes = {"raw": _Same(), "a": _Same(), "b": _Same(), "j": join}
    return ExecutionDAG(nodes, edges)


def test_join_gets_a_dict_in_the_order_of_the_edges():
    j = _Join()
    dag = _graph(j, [("raw", "a"), ("raw", "b"), ("b", "j"), ("a", "j")])
    out = dag.run({"raw": _sig(2.0)})
    assert list(j.seen[0]) == ["b", "a"]
    assert float(out["j"]["v"]) == 4.0


def test_a_node_that_is_not_a_join_still_refuses_two_predecessors():
    class _Plain(_Same):
        pass

    dag = _graph(_Plain(), [("raw", "a"), ("raw", "b"), ("a", "j"), ("b", "j")])
    with pytest.raises(ValueError, match="predecessors"):
        dag.run({"raw": _sig(1.0)})


def test_a_none_predecessor_reaches_the_join_as_none():
    j = _Join()
    nodes = {"raw": _Same(), "a": _Same(), "g": _Blocker(), "j": j}
    dag = ExecutionDAG(nodes, [("raw", "a"), ("raw", "g"), ("a", "j"), ("g", "j")])
    out = dag.run({"raw": _sig(3.0)})
    assert j.seen[0]["g"] is None
    assert float(out["j"]["v"]) == 3.0


def test_the_join_is_skipped_only_when_all_predecessors_are_none():
    j = _Join()
    nodes = {"raw": _Same(), "g1": _Blocker(), "g2": _Blocker(), "j": j}
    dag = ExecutionDAG(nodes, [("raw", "g1"), ("raw", "g2"), ("g1", "j"), ("g2", "j")])
    out = dag.run({"raw": _sig(1.0)})
    assert out["j"] is None and j.seen == []


def test_the_provenance_records_every_predecessor_of_a_join():
    prov = Provenance()
    dag = ExecutionDAG(
        {"raw": _Same(), "a": _Same(), "b": _Same(), "j": _Join()},
        [("raw", "a"), ("raw", "b"), ("a", "j"), ("b", "j")], provenance=prov)
    out = dag.run({"raw": _sig(1.0)})
    rec = [r for r in prov.records() if r["node"] == "j"][0]
    assert rec["parent_nodes"] == ["a", "b"]
    assert prov.verify()
    nodes = [r["node"] for r in prov.chain(rec["output_hash"], node="j")]
    assert nodes == ["raw", "a", "b", "j"]
    assert out["j"] is not None


def test_the_input_hash_of_a_join_depends_on_every_input():
    def run(va, vb):
        prov = Provenance()
        dag = ExecutionDAG(
            {"a": _Same(), "b": _Same(), "j": _Join()},
            [("a", "j"), ("b", "j")], provenance=prov)
        dag.run({"a": _sig(va), "b": _sig(vb)})
        return [r for r in prov.records() if r["node"] == "j"][0]["input_hash"]

    assert run(1, 2) == run(1, 2)
    assert run(1, 2) != run(1, 3)
    assert run(1, 2) != run(2, 1)


def test_dataflow_join_builds_the_dag_and_gives_the_lineage():
    d = (Dataflow().source("raw", _Same())
         .then("a", _Same(), after="raw").then("b", _Same(), after="raw")
         .join("j", _Join(), after=["a", "b"]))
    assert d.edges() == [("raw", "a"), ("raw", "b"), ("a", "j"), ("b", "j")]
    assert d.lineage("j") == ["raw", "a", "b", "j"]
    assert d.lineage("a") == ["raw", "a"]
    out = d.build().run({"raw": _sig(5.0)})
    assert float(out["j"]["v"]) == 10.0


def test_dataflow_join_refuses_what_is_not_a_join():
    d = Dataflow().source("raw", _Same()).then("a", _Same(), after="raw")
    with pytest.raises(ValueError, match="fan_in"):
        d.join("j", _Same(), after=["raw", "a"])
    with pytest.raises(ValueError, match="unknown node"):
        d.join("j", _Join(), after=["raw", "zz"])
    with pytest.raises(ValueError, match="distinct"):
        d.join("j", _Join(), after=["a", "a"])
