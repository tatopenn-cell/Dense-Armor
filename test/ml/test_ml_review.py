"""Checks added with the review of ``dense_armor.ml``: parameter validation, non-finite values, and four real defects."""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("float64_default")

X2 = [[0.0], [0.2], [1.0], [1.2]]
Y2 = [0, 0, 1, 1]


def _models():
    from dense_armor.ml.bayes import (
        BernoulliNB,
        CategoricalNB,
        ComplementNB,
        MultinomialNB,
    )
    from dense_armor.ml.ensemble import (
        BaggingClassifier,
        BoostingClassifier,
        ExponentiallyWeightedAverage,
        StackingClassifier,
        VotingClassifier,
    )
    from dense_armor.ml.forest import ExtraTreesRegressor, RandomForestClassifier
    from dense_armor.ml.linear import (
        BayesianLinearRegression,
        LinearRegression,
        LogisticRegression,
    )
    from dense_armor.ml.neighbors import KNNClassifier, KNNRegressor
    from dense_armor.ml.tree import (
        BatchDecisionTreeClassifier,
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        MondrianForestClassifier,
        MondrianForestRegressor,
    )

    tree = DecisionTreeClassifier()
    return [
        BaggingClassifier(tree),
        BoostingClassifier(tree),
        ExponentiallyWeightedAverage(),
        VotingClassifier([tree]),
        StackingClassifier([tree], tree, cv=2),
        RandomForestClassifier(),
        ExtraTreesRegressor(),
        LinearRegression(),
        LogisticRegression(),
        BayesianLinearRegression(),
        KNNClassifier(),
        KNNRegressor(),
        BatchDecisionTreeClassifier(),
        DecisionTreeClassifier(),
        DecisionTreeRegressor(),
        MondrianForestClassifier(),
        MondrianForestRegressor(),
        MultinomialNB(),
        BernoulliNB(),
        CategoricalNB(),
        ComplementNB(),
    ]


@pytest.mark.parametrize("model", _models(), ids=lambda m: type(m).__name__)
def test_fit_without_y_says_so(model):
    with pytest.raises(ValueError, match="requires y"):
        model.fit(X2)


def test_voting_weights_are_checked():
    from dense_armor.ml.ensemble import VotingClassifier
    from dense_armor.ml.neighbors import KNNClassifier
    from dense_armor.ml.tree import DecisionTreeClassifier

    two = [DecisionTreeClassifier(), KNNClassifier(n_neighbors=1)]
    for bad in ([1.0], [1.0, 2.0, 3.0], [1.0, -1.0], [0.0, 0.0], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            VotingClassifier(two, mode="soft", weights=bad).fit(X2, Y2)
    with pytest.raises(ValueError):
        VotingClassifier([])
    ok = VotingClassifier(two, mode="soft", weights=[1.0, 3.0]).fit(X2, Y2)
    assert ok.w_.tolist() == [1.0, 3.0]
    assert np.isfinite(ok.predict_proba(X2)).all()


def test_stacking_cv_is_checked():
    from dense_armor.ml.ensemble import StackingClassifier
    from dense_armor.ml.neighbors import KNNClassifier
    from dense_armor.ml.tree import DecisionTreeClassifier

    with pytest.raises(ValueError):
        StackingClassifier([KNNClassifier()], DecisionTreeClassifier(), cv=1)
    with pytest.raises(ValueError):
        StackingClassifier([KNNClassifier()], DecisionTreeClassifier(), cv=9).fit(
            X2, Y2
        )
    with pytest.raises(ValueError):
        StackingClassifier([], DecisionTreeClassifier())


def test_ensemble_sizes_must_be_positive():
    from dense_armor.ml.ensemble import BaggingClassifier, BoostingClassifier
    from dense_armor.ml.tree import DecisionTreeClassifier

    for cls in (BaggingClassifier, BoostingClassifier):
        with pytest.raises(ValueError):
            cls(DecisionTreeClassifier(), n_models=0)


def test_ewa_leaves_out_non_finite_rows_and_checks_eta():
    from dense_armor.ml.ensemble import ExponentiallyWeightedAverage

    clean = ExponentiallyWeightedAverage(eta=1.0).fit(
        [[1.0, 5.0], [3.0, 5.0]], [1.0, 3.0]
    )
    dirty = ExponentiallyWeightedAverage(eta=1.0).fit(
        [[1.0, 5.0], [2.0, np.nan], [3.0, 5.0]], [1.0, 2.0, 3.0]
    )
    assert dirty.n_missing_ == 1
    assert dirty.weights_.tolist() == clean.weights_.tolist()
    with pytest.raises(ValueError):
        ExponentiallyWeightedAverage(eta=-1.0)
    with pytest.raises(ValueError):
        ExponentiallyWeightedAverage().fit([[np.nan, np.nan]], [1.0])
    assert ExponentiallyWeightedAverage(eta=0.0).fit(
        [[1.0, 5.0], [3.0, 5.0]], [1.0, 3.0]
    ).weights_.tolist() == [0.5, 0.5]


@pytest.mark.parametrize("seed", range(40))
def test_output_code_columns_always_have_both_signs(seed):
    from dense_armor.ml.linear import LogisticRegression
    from dense_armor.ml.multiclass import OutputCodeClassifier

    X = [[0.0, 0.0], [0.0, 1.0], [5.0, 0.0], [5.0, 1.0]]
    m = OutputCodeClassifier(
        lambda: LogisticRegression(l2=0.1), code_size=10, seed=seed
    ).fit(X, [0, 0, 1, 1])
    assert all(len(set(m.codes_[:, b])) == 2 for b in range(10))


def test_output_code_needs_two_classes_and_one_bit():
    from dense_armor.ml.linear import LogisticRegression
    from dense_armor.ml.multiclass import OutputCodeClassifier

    with pytest.raises(ValueError):
        OutputCodeClassifier(lambda: LogisticRegression(), code_size=0)
    with pytest.raises(ValueError):
        OutputCodeClassifier(lambda: LogisticRegression()).fit([[0.0], [1.0]], [1, 1])


def test_chain_order_must_be_a_permutation():
    from dense_armor.ml.linear import LogisticRegression
    from dense_armor.ml.multioutput import ClassifierChain, PerOutputClassifier

    Y = [[0, 1], [0, 1], [1, 0], [1, 0]]
    for bad in ([0], [0, 0], [0, 2]):
        with pytest.raises(ValueError):
            ClassifierChain(lambda: LogisticRegression(l2=0.1), order=bad).fit(X2, Y)
    with pytest.raises(ValueError):
        PerOutputClassifier(lambda: LogisticRegression(l2=0.1)).fit(X2, [0, 0, 1, 1])


def test_joint_mode_refuses_too_many_targets():
    from dense_armor.ml.linear import LogisticRegression
    from dense_armor.ml.multioutput import ProbabilisticClassifierChain

    m = ProbabilisticClassifierChain(
        lambda: LogisticRegression(l2=0.1), order=list(range(17))
    )
    m.order_ = list(range(17))
    with pytest.raises(ValueError):
        m.joint_proba(X2)


def test_linear_parameters_are_checked_in_fit():
    from dense_armor.ml.linear import (
        BayesianLinearRegression,
        LinearRegression,
        LogisticRegression,
    )

    LinearRegression(l2=-1.0)
    with pytest.raises(ValueError):
        LinearRegression(l2=-1.0).fit(X2, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        LogisticRegression(max_iter=0).fit(X2, Y2)
    with pytest.raises(ValueError):
        BayesianLinearRegression(alpha=0.0).fit(X2, [1.0, 2.0, 3.0, 4.0])


def test_naive_bayes_smoothing_and_counts_are_checked():
    from dense_armor.ml.bayes import (
        BernoulliNB,
        CategoricalNB,
        ComplementNB,
        MultinomialNB,
    )

    for cls in (MultinomialNB, BernoulliNB, ComplementNB):
        with pytest.raises(ValueError):
            cls(alpha=0.0)
    CategoricalNB(alpha=0.0)
    for cls in (MultinomialNB, ComplementNB):
        with pytest.raises(ValueError):
            cls().fit([[1, -1], [2, 0]], [0, 1])


def test_beta_density_at_the_borders():
    from dense_armor.ml.proba import Beta

    b = Beta()
    b.a_, b.b_ = 1.0, 2.0
    assert b.pdf(0.0) == pytest.approx(2.0)
    assert b.pdf(1.0) == 0.0
    b.a_, b.b_ = 0.5, 3.0
    assert b.pdf(0.0) == float("inf")
    b.a_, b.b_ = 2.0, 2.0
    assert b.pdf(0.0) == 0.0 and b.pdf(1.0) == 0.0
    assert b.pdf(0.5) == pytest.approx(1.5)
    assert b.pdf(1.5) == 0.0


def test_multinomial_refuses_categories_outside_the_range():
    from dense_armor.ml.proba import Multinomial

    with pytest.raises(ValueError):
        Multinomial(alpha=1.0, n_categories=3).fit([0, 5])
    with pytest.raises(ValueError):
        Multinomial(alpha=1.0, n_categories=3).fit([0, -1])
    assert Multinomial(alpha=1.0, n_categories=3).fit([0, 2]).counts_.tolist() == [
        2.0,
        1.0,
        2.0,
    ]


def test_beta_and_gaussian_count_non_finite_values():
    from dense_armor.ml.proba import Beta, Gaussian

    assert Beta().fit([1, 0, float("nan")]).n_missing_ == 1
    g = Gaussian().fit([1.0, 2.0, 3.0, float("inf"), float("nan")])
    assert g.n_missing_ == 2 and g.mean_ == pytest.approx(2.0)


def _weighted_gini_split(x, y, w):
    best_g, best_thr = float("inf"), None
    u = np.unique(x)
    for k in range(len(u) - 1):
        left = x <= u[k]
        g = 0.0
        for part in (left, ~left):
            tot = w[part].sum()
            if tot == 0:
                g = float("inf")
                break
            g += tot * (
                1.0 - sum((w[part & (y == c)].sum() / tot) ** 2 for c in np.unique(y))
            )
        if g < best_g - 1e-12:
            best_g, best_thr = g, float((u[k] + u[k + 1]) / 2.0)
    return best_thr


@pytest.mark.parametrize("seed", range(40))
def test_weighted_tree_splits_on_the_weighted_gini(seed):
    from dense_armor.ml.tree import DecisionTreeClassifier

    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=14).astype(float)
    y = rng.integers(0, 2, size=14)
    if len(np.unique(x)) < 3 or len(np.unique(y)) < 2:
        pytest.skip("degenerate draw")
    w = rng.exponential(size=14)
    tree = DecisionTreeClassifier(max_depth=1).fit(
        x[:, None], y, sample_weight=w / w.sum()
    )
    ref = _weighted_gini_split(x, y, w / w.sum())
    got = tree.tree_.get("threshold")
    if ref is None:
        assert got is None
    else:
        assert got == pytest.approx(ref)


def test_equal_weights_do_not_change_the_tree():
    from dense_armor.ml.tree import DecisionTreeClassifier

    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=40) > 0).astype(int)
    a = DecisionTreeClassifier().fit(X, y)
    b = DecisionTreeClassifier().fit(X, y, sample_weight=np.full(40, 0.025))
    assert a.predict(X).tolist() == b.predict(X).tolist()
    assert a.depth_ == b.depth_


def test_tree_parameters_and_weights_are_checked():
    from dense_armor.ml.tree import (
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        MondrianForestClassifier,
    )

    for kw in (
        {"splitter": "Random"},
        {"max_features": 0},
        {"min_samples_leaf": 0},
        {"max_depth": -1},
    ):
        with pytest.raises(ValueError):
            DecisionTreeClassifier(**kw).fit(X2, Y2)
        with pytest.raises(ValueError):
            DecisionTreeRegressor(**kw).fit(X2, [1.0, 2.0, 3.0, 4.0])
    for w in ([1.0, 1.0], [0.0] * 4, [1.0, -1.0, 1.0, 1.0], [1.0, np.nan, 1.0, 1.0]):
        with pytest.raises(ValueError):
            DecisionTreeClassifier().fit(X2, Y2, sample_weight=w)
    with pytest.raises(ValueError):
        MondrianForestClassifier(n_trees=0).fit(X2, Y2)


def test_neighbours_forest_and_drift_parameters_are_checked():
    from dense_armor.ml.drift import CUSUMDriftDetector
    from dense_armor.ml.forest import ExtraTreesRegressor, RandomForestClassifier
    from dense_armor.ml.neighbors import KNNClassifier

    with pytest.raises(ValueError):
        KNNClassifier(n_neighbors=0).fit(X2, Y2)
    with pytest.raises(ValueError):
        KNNClassifier(p=0.0).fit(X2, Y2)
    with pytest.raises(ValueError):
        RandomForestClassifier(n_trees=0).fit(X2, Y2)
    with pytest.raises(ValueError):
        ExtraTreesRegressor(max_features=0).fit(X2, [1.0, 2.0, 3.0, 4.0])
    for kw in ({"radius": 0}, {"ref_mult": 0}, {"k": -1.0}, {"h": 0.0}):
        with pytest.raises(ValueError):
            CUSUMDriftDetector(**kw).fit(np.zeros(50))


def test_windowed_scorers_skip_non_finite_values():
    from dense_armor.ml.anomaly import (
        ChauvenetScorer,
        HampelFilter,
        SigmaClipScorer,
        TukeyScorer,
    )

    x = [1.0, 1.0, np.nan, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0]
    for m in (HampelFilter(radius=3), TukeyScorer(radius=3), SigmaClipScorer(radius=3)):
        m.fit(x)
        assert m.n_missing_ == 1
        assert 5 in m.anomalies_ and 2 not in m.anomalies_
        assert np.isnan(m.cleaned_[2])
    c = ChauvenetScorer(radius=4).fit([0.0, 0.0, np.nan, 0.0, 8.0])
    assert c.n_missing_ == 1 and c.anomalies_ == [4]
    for cls in (HampelFilter, TukeyScorer, ChauvenetScorer, SigmaClipScorer):
        with pytest.raises(ValueError):
            cls(radius=0).fit(x)


def test_lof_needs_a_neighbour():
    from dense_armor.ml.anomaly import LocalOutlierFactor

    with pytest.raises(ValueError):
        LocalOutlierFactor(n_neighbors=0).fit([[0.0], [1.0], [2.0]])


def test_stats_parameters_are_checked():
    from dense_armor.ml.stats import (
        Autocorrelation,
        EWStats,
        RollingCovariance,
        RollingMedian,
        ShrinkageCovariance,
    )

    with pytest.raises(ValueError):
        RollingCovariance(window=1).fit([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        Autocorrelation(lag=0).fit([1.0, 2.0, 3.0])
    for a in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            EWStats(alpha=a).fit([1.0, 2.0])
    with pytest.raises(ValueError):
        RollingMedian(window=0).fit([1.0, 2.0])
    with pytest.raises(ValueError):
        ShrinkageCovariance(3).fit(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        ShrinkageCovariance(1).fit(np.zeros((5, 1)))
    assert Autocorrelation(lag=5).fit([1.0, 2.0, 3.0]).n_pairs_ == 0


def test_preprocessing_parameters_are_checked():
    from dense_armor.ml.preprocessing import (
        TFIDF,
        JointDerivatives,
        RobustScaler,
        TextVectorizer,
    )

    with pytest.raises(ValueError):
        RobustScaler(window=0).fit([[1.0], [2.0]])
    for order in (0, 4):
        with pytest.raises(ValueError):
            JointDerivatives(order=order).fit(
                [[0.0], [1.0], [2.0], [3.0], [4.0]], [0.0, 1.0, 2.0, 3.0, 4.0]
            )
    with pytest.raises(ValueError):
        TFIDF(norm="l1").fit([["a"]])
    with pytest.raises(ValueError):
        TextVectorizer(norm="l1").fit(["a b"])


def test_text_vectorizer_counts_documents_that_are_not_strings():
    from dense_armor.ml.preprocessing import TextVectorizer

    v = TextVectorizer(ngram_range=(1, 1)).fit(["a b", None, "a c", 3])
    assert v.n_missing_ == 2
    assert v.n_docs_ == 2
    assert v.vocabulary_ == ["a", "b", "c"]
