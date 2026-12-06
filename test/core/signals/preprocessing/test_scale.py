import numpy as np
import pytest

from dense_armor.checks import check_estimator
from dense_armor.core.signals.preprocessing.scale import (
    EWScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (lambda: EWScaler(alpha=0.0), "alpha", 0.0),
        (lambda: EWScaler(alpha=1.5), "alpha", 1.5),
        (lambda: EWScaler(alpha=-0.2), "alpha", -0.2),
        (lambda: RobustScaler(window=0), "window", 0),
        (lambda: RobustScaler(window=-5), "window", -5),
        (lambda: StandardScaler(eps=0.0), "eps", 0.0),
        (lambda: EWScaler(eps=-1.0), "eps", -1.0),
        (lambda: RobustScaler(eps=0.0), "eps", 0.0),
        (lambda: MinMaxScaler(eps=-1.0), "eps", -1.0),
    ],
)
def test_scalers_keep_the_parameters_and_never_raise_on_invalid_ones(
    make, attr, value
):
    s = make()
    assert getattr(s, attr) == value
    s.learn_one({"x": 3.0})
    s.learn_one({"x": 3.0})
    assert np.isfinite(s.transform_one({"x": 3.0})["x"])


@pytest.mark.parametrize("scaler", [StandardScaler, EWScaler, RobustScaler, MinMaxScaler])
def test_scalers_learn_features_and_joints_as_they_appear(scaler):
    s = scaler()
    for q in ([1.0, 2.0], [2.0, 3.0], [3.0, 5.0]):
        s.learn_one({"q": q})
    s.learn_one({"q": [9.0]})
    s.learn_one({"q": [4.0, 6.0, 7.0]})
    s.learn_one({"nuova": 2.0, "q": [5.0, 7.0, 8.0]})
    s.learn_one({"nuova": 4.0})
    short = s.transform_one({"q": [3.0]})["q"]
    long = s.transform_one({"q": [3.0, 4.0, 5.0, 99.0]})["q"]
    assert len(short) == 1
    assert len(long) == 4
    assert long[3] == 99.0
    assert s.transform_one({"mai_vista": 1.0})["mai_vista"] == 1.0


@pytest.mark.usefixtures("float64_default")
def test_standard_matches_batch():
    rng = np.random.default_rng(0)
    data = rng.normal(size=200)
    sc = StandardScaler()
    for v in data[:-1]:
        sc.learn_one({"x": float(v)})
    got = sc.transform_one({"x": float(data[-1])})["x"]
    mu = data[:-1].mean()
    sd = data[:-1].std(ddof=1)
    want = (data[-1] - mu) / sd
    assert got == pytest.approx(want, rel=1e-9, abs=1e-9)


@pytest.mark.usefixtures("float64_default")
def test_standard_per_joint_vector_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(100, 3))
    sc = StandardScaler()
    for row in data[:-1]:
        sc.learn_one({"q": row.tolist()})
    got = sc.transform_one({"q": data[-1].tolist()})["q"]
    mu = data[:-1].mean(axis=0)
    sd = data[:-1].std(axis=0, ddof=1)
    want = (data[-1] - mu) / sd
    assert got == pytest.approx(want.tolist(), rel=1e-9, abs=1e-9)


def test_standard_unseen_passes():
    sc = StandardScaler()
    assert sc.transform_one({"y": 3.0}) == {"y": 3.0}


@pytest.mark.usefixtures("float64_default")
def test_ew_scaler_hand_case():
    sc = EWScaler(alpha=0.5)
    for v in [1.0, 2.0, 3.0]:
        sc.learn_one({"x": v})
    got = sc.transform_one({"x": 3.0})["x"]
    var = 0.5 * (0.25 + 0.5 * 2.25)
    assert got == pytest.approx(0.75 / var ** 0.5, rel=1e-12)


@pytest.mark.usefixtures("float64_default")
def test_robust_scaler_matches_numpy():
    data = [0.1, 0.5, 0.3, 0.8, 0.2, 0.9, 0.4, 0.6]
    sc = RobustScaler(window=8)
    for v in data:
        sc.learn_one({"x": v})
    arr = np.asarray(data)
    med = float(np.median(arr))
    mad_raw = float(np.median(np.abs(arr - med)))
    mad = 1.4826 * mad_raw
    got = sc.transform_one({"x": 0.6})["x"]
    want = (0.6 - med) / mad
    assert got == pytest.approx(want, rel=1e-12)


def test_robust_scaler_flat_window_passes():
    sc = RobustScaler(window=5)
    for v in [1.0, 1.0, 1.0, 1.0, 1.0]:
        sc.learn_one({"x": v})
    assert sc.transform_one({"x": 1.0})["x"] == 1.0


def test_minmax_scaler_range():
    sc = MinMaxScaler()
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        sc.learn_one({"x": v})
    assert sc.transform_one({"x": 1.0})["x"] == 0.0
    assert sc.transform_one({"x": 5.0})["x"] == 1.0


def test_check_estimator_standard():
    check_estimator(StandardScaler())


def test_check_estimator_ew():
    check_estimator(EWScaler())


def test_check_estimator_minmax():
    check_estimator(MinMaxScaler())


def test_check_estimator_robust():
    check_estimator(RobustScaler())


def test_standard_scaler_constant_feature_is_zero_and_sgd_does_not_diverge():
    from dense_armor.core.online.linear.glm import LinearRegression
    from dense_armor.core.online.optim import SGD

    rng = np.random.default_rng(0)
    sc = StandardScaler()
    model = LinearRegression(optimizer=SGD(lr=0.01))
    for _ in range(300):
        x = {"p": 1017.0, "t": float(rng.normal(10.0, 3.0))}
        sc.learn_one(x)
        xs = sc.transform_one(x)
        assert xs["p"] == 0.0
        model.learn_one(xs, 2.0 * x["t"])
    pred = model.predict_one(sc.transform_one({"p": 1017.0, "t": 10.0}))
    assert np.isfinite(pred)
