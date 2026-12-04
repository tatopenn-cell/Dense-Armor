"""A NaN or infinite label never becomes a class."""

import numpy as np
import pytest

from dense_armor.roles import Classifier


class _Counting(Classifier):
    def __init__(self):
        self.seen_ = []

    def learn_one(self, x, y, t=None):
        self.seen_.append(y)
        return self


@pytest.mark.parametrize("y", [float("nan"), float("inf"), np.float32("nan")])
def test_a_label_that_is_not_finite_is_skipped(y):
    m = _Counting()
    m.learn_one({"a": 1.0}, y)
    m.learn_one({"a": 1.0}, y=y)
    assert m.seen_ == [] and m.n_missing == 2


@pytest.mark.parametrize("y", [0, 1, True, "nan", "red", 2.5, np.int64(3)])
def test_every_other_label_passes(y):
    m = _Counting()
    m.learn_one({"a": 1.0}, y)
    assert m.seen_ == [y]


def test_the_classifiers_of_the_issue_keep_two_classes():
    from dense_armor.core.online.bayes.multinomial import MultinomialNB
    from dense_armor.core.online.tree.hoeffding import HoeffdingTreeClassifier
    from dense_armor.core.online.tree.mondrian import MondrianForestClassifier

    for m in (MultinomialNB(), HoeffdingTreeClassifier(), MondrianForestClassifier()):
        for i in range(10):
            m.learn_one({"a": float(i % 3)}, i % 2)
        m.learn_one({"a": 1.0}, float("nan"))
        assert set(m.predict_proba_one({"a": 1.0})) == {0, 1}
