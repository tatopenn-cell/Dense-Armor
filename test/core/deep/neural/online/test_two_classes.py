"""#572: two classes with a softmax loss."""

import jax
import pytest

from dense_armor.core.deep.neural.layers import Dense
from dense_armor.core.deep.neural.losses import BCEWithLogits, SoftmaxCrossEntropy
from dense_armor.core.deep.neural.online import OnlineNetClassifier
from dense_armor.core.online.optim import SGD


def _classifier(outputs, loss):
    model = Dense(2, outputs, jax.random.PRNGKey(0))
    return OnlineNetClassifier(model, loss, SGD(0.5), classes=["no", "yes"])


def test_two_classes_with_softmax_learn():
    clf = _classifier(2, SoftmaxCrossEntropy())
    for _ in range(40):
        clf.learn_one({"a": 1.0, "b": 0.0}, "yes")
        clf.learn_one({"a": 0.0, "b": 1.0}, "no")
    assert clf.predict_one({"a": 1.0, "b": 0.0}) == "yes"
    assert clf.predict_one({"a": 0.0, "b": 1.0}) == "no"
    proba = clf.predict_proba_one({"a": 1.0, "b": 0.0})
    assert sum(proba.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "outputs, loss", [(1, SoftmaxCrossEntropy()), (2, BCEWithLogits())]
)
def test_wrong_number_of_outputs_says_what_is_needed(outputs, loss):
    clf = _classifier(outputs, loss)
    with pytest.raises(ValueError, match="needs"):
        clf.learn_one({"a": 1.0, "b": 0.0}, "yes")
    assert clf.n_seen_ == 0
