"""#562: the last classes either use every value of an array or refuse it."""

import numpy as np
import pytest

from dense_armor.core.online.learn.online_dynamics import (
    DriftAwareResidualDynamicsLearner,
    ResidualDynamicsLearner,
    write_minimal_urdf,
)
from dense_armor.core.online.linear.payload import PayloadEstimator
from dense_armor.core.online.multioutput import RegressorChain
from dense_armor.dynamics.urdf_dynamics import RigidBodyModel


@pytest.fixture(scope="module")
def model():
    return RigidBodyModel(write_minimal_urdf())


@pytest.mark.parametrize(
    "cls", [ResidualDynamicsLearner, DriftAwareResidualDynamicsLearner]
)
@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("length", [1, 3])
def test_learner_refuses_wrong_joint_count(model, cls, position, length):
    args = [np.zeros(2) for _ in range(4)]
    args[position] = np.zeros(length)
    with pytest.raises(ValueError, match="must have shape"):
        cls(model).learn_one(*args)
    if position < 3:
        with pytest.raises(ValueError, match="must have shape"):
            cls(model).predict_torque(*args[:3])


def test_payload_refuses_a_bare_array(model):
    est = PayloadEstimator(model, link="link2")
    with pytest.raises(ValueError, match="PayloadEstimator reads the keys"):
        est.learn_one(np.zeros(6))
    est.learn_one({"q_0": 0.0})
    assert est.n_missing == 1


def test_chain_counts_a_shorter_array():
    chain = RegressorChain(**next(RegressorChain._unit_test_params()))
    chain.learn_one(np.array([1.0, 2.0]), {"a": 1.0})
    chain.learn_one(np.array([1.0]), {"a": 1.0})
    assert chain.n_missing == 1
    assert chain.predict_one(np.array([1.0])) == {}
