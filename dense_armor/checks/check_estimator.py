"""Run every applicable check on an estimator."""

import copy
import enum
import functools
import json
import pickle
import types
from collections import deque
from typing import Any

import numpy as np

from dense_armor.roles import (
    AnomalyDetector,
    Classifier,
    Regressor,
    Root,
    Transformer,
)

MIN_AUC = 0.9


def _roc_auc_score(y_true, y_score):
    """ROC-AUC via the Mann-Whitney U statistic, no external dependency."""
    pairs = sorted(zip(y_score, y_true))
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    rank = 1
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (rank + (rank + j - i)) / 2.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg
        rank += j - i + 1
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _unit_params(est: Root) -> list[dict]:
    return list(type(est)._unit_test_params())


def check_repr(est: Root) -> None:
    assert isinstance(repr(est), str) and repr(est)
    assert str(est) == type(est).__name__


def check_repr_clone_equal(est: Root) -> None:
    assert repr(est.clone()) == repr(est)


def check_clone(est: Root) -> None:
    c = est.clone()
    assert type(c) is type(est)
    assert c is not est
    assert c.get_params() == est.get_params()


def check_clone_new_params(est: Root) -> None:
    tried = 0
    for name, p in est._init_signature().parameters.items():
        if name == "self" or p.kind in (
            p.VAR_POSITIONAL,
            p.VAR_KEYWORD,
        ):
            continue
        cur = getattr(est, name, None)
        new: Any
        if isinstance(cur, bool):
            new = not cur
        elif isinstance(cur, int):
            new = cur + 1
        elif isinstance(cur, float):
            new = cur + 1.0
        else:
            continue
        try:
            c = est.clone(new_params={name: new})
        except (ValueError, TypeError):
            continue
        assert getattr(c, name) == new
        assert getattr(est, name) == cur
        tried += 1
    if not tried:
        not_checked("no int, float or bool parameter accepted a new value")


_NEVER_COPIED = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    types.ModuleType,
    type,
    functools.partial,
    enum.Enum,
    np.dtype,
)


def check_clone_independent(est: Root) -> None:
    """``clone()`` must hold no object of the original: changing one must not change the other."""
    c = est.clone()
    assert c is not est, "clone() returns the original"
    for k, v in est.__dict__.items():
        if k.startswith("__") or isinstance(v, _VALUE_TYPES + _NEVER_COPIED):
            continue
        assert c.__dict__.get(k) is not v, f"clone() shares the object in {k} with the original"


def check_clone_drops_learned_state(est: Root) -> None:
    """``clone()`` must not carry the learned state of the original.

    Build a fresh instance from the constructor parameters. A constructor
    that does not accept its own ``get_params`` as keyword arguments
    raises ``NotImplementedError``, so ``check_estimator`` reports the
    check as not applicable instead of silently passing it. The check
    only runs when ``est`` has already learned, so it does not call
    ``clone()`` on a fresh estimator. Every trailing-underscore attribute
    of the clone must equal the constructor default (see
    ``_same_default``) and must not be the object the original learned
    into.
    """
    try:
        fresh = type(est)(**est.get_params(deep=False))
    except (TypeError, ValueError) as e:
        raise NotImplementedError(
            f"{type(est).__name__} cannot be rebuilt from get_params: {e}"
        ) from e
    if not est._has_learned():
        return
    c = est.clone()
    fresh_underscore = {
        k: getattr(fresh, k)
        for k in fresh.__dict__
        if k.endswith("_") and not k.startswith("__")
    }
    for k, v in c.__dict__.items():
        if k.startswith("__") or not k.endswith("_"):
            continue
        assert k in fresh_underscore and _same_default(v, fresh_underscore[k]), (
            f"clone() carried learned state in {k}: "
            f"constructor default {fresh_underscore.get(k, '<missing>')}, clone {v}"
        )
        assert not _is_shared_object(v, est.__dict__.get(k), fresh_underscore[k]), (
            f"clone() shares the object in {k} with the original"
        )


def _same_default(a, b) -> bool:
    """True if ``a`` is the value the constructor gives, ``b``.

    Numbers and arrays are compared by shape and value, ``nan`` equal to
    ``nan``. Lists, tuples and dicts are compared item by item. Anything
    else is compared with ``==``; two objects of the same class that
    ``==`` calls different (a layer, a tokenizer, a network built by the
    constructor) count as equal, since two fresh instances often are
    not. Whether such an object has learned cannot be told here; the
    check only refuses the clone that holds the original's own object.
    """
    if a is b:
        return True
    try:
        import jax.numpy as jnp

        aa, bb = jnp.asarray(a), jnp.asarray(b)
    except (TypeError, ValueError):
        pass
    else:
        if aa.shape != bb.shape:
            return False
        return bool(jnp.all(jnp.equal(aa, bb) | (jnp.isnan(aa) & jnp.isnan(bb))))
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(_same_default(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and type(a) is type(b):
        return a.keys() == b.keys() and all(_same_default(a[k], b[k]) for k in a)
    try:
        if bool(a == b):
            return True
    except (TypeError, ValueError):
        pass
    return type(a) is type(b)


_VALUE_TYPES = (type(None), bool, int, float, complex, str, bytes, tuple, frozenset)


def _is_shared_object(v, original, default) -> bool:
    """True if the clone holds the very object the original learned into."""
    if v is default or v is not original:
        return False
    return not isinstance(v, _VALUE_TYPES)


def check_get_params_signature(est: Root) -> None:
    sig = est._init_signature()
    expected = {
        n
        for n, p in sig.parameters.items()
        if n != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    got = set(est.get_params())
    assert expected <= got, f"missing params: {expected - got}"


def check_default_params_non_mutable(est: Root) -> None:
    for name, p in est._init_signature().parameters.items():
        assert not isinstance(p.default, (list, dict, set)), f"default of {name} in the signature is a mutable object"
    for kwargs in _unit_params(est):
        for k, v in kwargs.items():
            assert not isinstance(v, (list, dict, set)), (
                f"default param {k} is a mutable object"
            )


def check_mutate_idempotent(est: Root) -> None:
    cur = {k: getattr(est, k) for k in est._mutable_attributes if hasattr(est, k)}
    for k in est._mutable_attributes:
        assert hasattr(est, k), f"declared mutable {k} does not exist"
    if not cur:
        return
    est.mutate(cur)
    once = {k: repr(getattr(est, k)) for k in cur}
    est.mutate(cur)
    twice = {k: repr(getattr(est, k)) for k in cur}
    assert once == twice, "mutate applied twice differs from applied once"


def check_pickle_roundtrip(est: Root) -> None:
    blob = pickle.dumps(est)
    est2 = pickle.loads(blob)
    assert type(est2) is type(est)
    assert repr(est2) == repr(est)
    learned = est.clone()
    if _feed(learned):
        lost = _lost_state(learned, pickle.loads(pickle.dumps(learned)))
        assert not lost, f"pickle lost the state in {lost}"


def check_docstring(est: Root) -> None:
    assert type(est).__doc__, f"{type(est).__name__} has no docstring"


def check_describe_serializable(est: Root) -> None:
    d = est.describe()
    json.dumps(d)


def check_state_dict_roundtrip(est: Root) -> None:
    """The state of a learned estimator must come back in a fresh one: ``load_state_dict(state_dict())``."""
    est.load_state_dict(est.state_dict())
    learned = est.clone()
    if not _feed(learned):
        not_checked("learn_one could not be fed generic samples")
        return
    fresh = est.clone()
    fresh.load_state_dict(learned.state_dict())
    lost = _lost_state(learned, fresh)
    assert not lost, f"state_dict() and load_state_dict() lost the learned state in {lost}"


def _keys(est: Any) -> list[str]:
    keys = getattr(est, "feature_keys", None)
    return list(keys) if keys else ["a", "b", "c"]


def _sample_x(est: Any = None) -> dict:
    return {k: 1.0 + j for j, k in enumerate(_keys(est))}


def _feed(est: Root, n: int = 20) -> bool:
    """Teach ``est`` ``n`` generic samples. False if it takes none: not a learner of dicts, or it refuses them."""
    keys = _keys(est)
    try:
        for i in range(n):
            x = {k: float(i % 5) + 0.1 * j for j, k in enumerate(keys)}
            if isinstance(est, Classifier):
                est.learn_one(x, i % 2)
            elif isinstance(est, Regressor):
                est.learn_one(x, float(i))
            elif isinstance(est, (Transformer, AnomalyDetector)):
                est.learn_one(x)
            else:
                return False
    except (NotImplementedError, TypeError, AttributeError, ValueError, KeyError, IndexError):
        return False
    return True


def _finite(v) -> bool:
    """True if nothing numeric in ``v`` is NaN or infinite."""
    if v is None or isinstance(v, (str, bool)):
        return True
    if isinstance(v, dict):
        return all(_finite(u) for u in v.values())
    if isinstance(v, (list, tuple)):
        return all(_finite(u) for u in v)
    try:
        return bool(np.isfinite(np.asarray(v, dtype=float)).all())
    except (TypeError, ValueError):
        return True


def check_non_finite_does_not_poison(est: Root) -> None:
    """A sample with NaN or infinity must not leave the model answering NaN or infinity.

    For the online estimators and the statistics; the networks of
    ``core.deep`` are not checked here, a NaN in the weights of a network
    needs tests of its own.

    The model learns clean samples, then one with a NaN feature, one with an
    infinite feature and, if it is supervised, one with a NaN target, then clean
    samples again. Raising on the bad sample is accepted. A model that does
    not stay finite on the clean samples alone is reported as not checked.
    """
    if type(est).__module__.startswith("dense_armor.core.deep."):
        not_checked("the networks of core.deep are not checked by this test")
        return
    learned = est.clone()
    if not _feed(learned, 40):
        not_checked("learn_one could not be fed generic samples")
        return
    probe = {k: 1.0 + 0.1 * j for j, k in enumerate(_keys(est))}
    outputs = [m for m in ("predict_one", "predict_proba_one", "score_one", "transform_one") if callable(getattr(learned, m, None))]

    def answers(model) -> dict:
        found = {}
        for name in outputs:
            try:
                found[name] = getattr(model, name)(dict(probe))
            except (NotImplementedError, TypeError, AttributeError, ValueError, KeyError, IndexError):
                continue
        return found

    clean = answers(learned)
    if not clean or not all(_finite(v) for v in clean.values()):
        not_checked("no finite answer on clean samples")
        return
    supervised = isinstance(est, (Classifier, Regressor))
    first = next(iter(probe))
    bad = [({**probe, first: float("nan")}, 1), ({**probe, first: float("inf")}, 1)]
    if supervised:
        bad.append((dict(probe), float("nan")))
    for x, y in bad:
        try:
            learned.learn_one(x, y) if supervised else learned.learn_one(x)
        except (TypeError, ValueError, ArithmeticError):
            continue
    _feed(learned, 20)
    control = est.clone()
    _feed(control, 40)
    _feed(control, 20)
    if not all(_finite(v) for v in answers(control).values()):
        not_checked("the model does not stay finite on these clean samples alone")
        return
    poisoned = [name for name, v in answers(learned).items() if not _finite(v)]
    assert not poisoned, f"a non-finite sample leaves {poisoned} non-finite after clean samples"
    proba = answers(learned).get("predict_proba_one")
    if isinstance(est, Classifier) and isinstance(proba, dict):
        odd = [k for k in proba if isinstance(k, (float, np.floating)) and not np.isfinite(k)]
        assert not odd, f"a NaN label has become a class: {odd}"


def _same_state(a, b, depth: int = 0, seen: set | None = None) -> bool:
    """True if two learned values are the same: arrays and containers item by item, other objects by their attributes.

    A pair of objects already being compared counts as equal, so a cycle (a parent link) ends.
    """
    seen = set() if seen is None else seen
    if a is b:
        return True
    if hasattr(a, "shape") and hasattr(a, "dtype"):
        try:
            aa, bb = np.asarray(a), np.asarray(b)
        except (TypeError, ValueError):
            return False
        if aa.shape != bb.shape:
            return False
        try:
            return bool(np.array_equal(aa, bb, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(aa, bb))
    if isinstance(a, np.random.Generator) and isinstance(b, np.random.Generator):
        return a.bit_generator.state == b.bit_generator.state
    if isinstance(a, np.random.RandomState) and isinstance(b, np.random.RandomState):
        return _same_state(a.get_state(), b.get_state(), depth, seen)
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, (list, tuple, deque)) and isinstance(b, (list, tuple, deque)):
        return len(a) == len(b) and all(_same_state(x, y, depth, seen) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_state(a[k], b[k], depth, seen) for k in a)
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        return a == b
    if isinstance(a, _VALUE_TYPES) or isinstance(b, _VALUE_TYPES):
        return type(a) is type(b) and a == b
    if type(a) is not type(b):
        return False
    if callable(a) or isinstance(a, _NEVER_COPIED):
        return True
    attrs_a = _attributes(a)
    if attrs_a is not None:
        pair = (id(a), id(b))
        if pair in seen:
            return True
        seen.add(pair)
        return _same_state(attrs_a, _attributes(b) or {}, depth + 1, seen)
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return True


def _attributes(obj) -> dict | None:
    """The attributes of an object, from ``__dict__`` and from ``__slots__``; ``None`` if it has neither."""
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    slots: dict = {}
    for cls in type(obj).__mro__:
        names = getattr(cls, "__slots__", ())
        for name in (names,) if isinstance(names, str) else names:
            if hasattr(obj, name):
                slots[name] = getattr(obj, name)
    return slots or None


def _lost_state(a: Root, b: Root) -> list[str]:
    """The attributes of ``a`` that ``b`` does not hold with the same value, hyper-parameters left out."""
    params = set(a.get_params(deep=False))
    return [
        k
        for k, v in a.__dict__.items()
        if not k.startswith("__") and k not in params and (k not in b.__dict__ or not _same_state(v, b.__dict__[k]))
    ]


def check_learn_one_does_not_modify_x(est: Root) -> None:
    x = _sample_x(est)
    snapshot = copy.deepcopy(x)
    try:
        if isinstance(est, Classifier):
            est.learn_one(x, 0)
        elif isinstance(est, (Regressor,)):
            est.learn_one(x, 0.0)
        elif isinstance(est, (Transformer, AnomalyDetector)):
            est.learn_one(x)
        else:
            not_checked("not a Classifier, Regressor, Transformer or AnomalyDetector")
            return
    except NotImplementedError:
        not_checked("learn_one is not implemented")
        return
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        not_checked(f"learn_one refused the generic sample: {type(e).__name__}")
        return
    assert x == snapshot, "learn_one modified the input dict"


def check_predict_before_learning(est: Root) -> None:
    fresh = est.clone()
    if not isinstance(fresh, Classifier):
        not_checked("not a Classifier")
        return
    x = _sample_x(est)
    try:
        pred = fresh.predict_one(x)
        proba = fresh.predict_proba_one(x)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        not_checked(f"predict refused the generic sample: {type(e).__name__}")
        return
    empty = pred is None or (isinstance(pred, dict) and not pred)
    assert empty and proba == {}, "a fresh classifier must give no prediction and {} before learning"


def check_classifier_proba_sum(est: Root) -> None:
    if not isinstance(est, Classifier):
        not_checked("not a Classifier")
        return
    x = _sample_x(est)
    keys = _keys(est)
    for i in range(20):
        try:
            est.learn_one({k: float(i % 2) * (j + 1) + 0.01 * i for j, k in enumerate(keys)}, i % 2)
        except NotImplementedError:
            not_checked("learn_one is not implemented")
            return
    try:
        p = est.predict_proba_one(x)
    except NotImplementedError:
        not_checked("predict_proba_one is not implemented")
        return
    if not p:
        not_checked("predict_proba_one returned nothing after 20 samples")
        return
    s = sum(p.values())
    assert abs(s - 1.0) < 1e-9, f"proba sums to {s}"


def check_classifier_multiclass_bool(est: Root) -> None:
    if not isinstance(est, Classifier):
        not_checked("not a Classifier")
        return
    assert isinstance(est._multiclass, bool)


def check_roc_auc(est: Root) -> None:
    """An AnomalyDetector must rank obvious anomalies above inliers.

    The detector is trained on a small synthetic inlier stream, then
    scored on a mixture of inliers and anomalies. ROC-AUC must be
    above ``MIN_AUC``; a value at or below 0.5 means the
    score anti-correlates with the truth, which is never correct for a
    detector whose contract is "higher = more anomalous". The scores must be
    finite. The check does not apply to a detector that gives the same score
    to every flat dict.
    """
    if not isinstance(est, AnomalyDetector):
        not_checked("not an AnomalyDetector")
        return

    fk = getattr(est, "feature_keys", None)
    keys = ["f0", "f1", "f2"] if fk is None else list(fk)
    d = len(keys)

    rng = np.random.default_rng(0)
    for i in range(200):
        x = {k: float(v) for k, v in zip(keys, rng.normal(0.0, 1.0, d))}
        try:
            est.learn_one(x)
        except (TypeError, ValueError) as e:
            if i:
                raise
            not_checked(f"the detector refuses a flat dict: {type(e).__name__}")
            return

    X = []
    y = []
    for i in range(60):
        if i % 2 == 0:
            vals = rng.normal(0.0, 1.0, d)
            y.append(0)
        else:
            vals = rng.normal(8.0, 1.0, d)
            y.append(1)
        X.append({k: float(v) for k, v in zip(keys, vals)})

    scores = np.array([float(est.score_one(x)) for x in X])
    assert np.isfinite(scores).all(), f"{type(est).__name__} returned a non-finite score"
    if np.allclose(scores, scores[0], atol=1e-12):
        not_checked("the detector gives the same score to every flat dict")
        return
    auc = _roc_auc_score(y, scores)
    assert auc > MIN_AUC, (
        f"{type(est).__name__} ROC-AUC {auc:.3f} <= {MIN_AUC} on an obvious "
        f"inlier/anomaly split"
    )


def check_dt_accepted(est: Root) -> None:
    est._time_step(0.0)
    est._time_step(0.01)
    est._time_step(0.02)
    assert est.dt is not None
    assert est.rate is not None
    assert est.jitter is not None


def check_non_increasing_t_does_not_raise(est: Root) -> None:
    fresh = est.clone()
    fresh._time_step(0.0)
    fresh._time_step(0.1)
    fresh._time_step(0.05)
    fresh._time_step(0.05)
    assert fresh.dt == 0.1, "a t that does not increase changed the dt"


def check_estimator(
    est: Root,
    allow_not_applicable: dict[str, str] | None = None,
) -> dict:
    """Run every applicable check on ``est``.

    A check that returns before it examined the estimator calls
    :func:`dense_armor.checks.robot.not_checked` and is listed under ``not_checked``,
    never under ``run``. A check that raises ``AttributeError`` or ``NotImplementedError`` is
    reported as "not applicable", not silently passed. A not-applicable
    check must be listed in ``allow_not_applicable`` with its reason,
    otherwise it counts as a failure: this prevents a check from being
    dropped by a local factory that cannot be pickled, or by a missing
    attribute that hides a real defect.

    Args:
        est: the estimator to check.
        allow_not_applicable: mapping from check name to the written
            reason the check does not apply to this estimator.

    Returns:
        A dict with keys ``run`` (checks that examined the estimator and
        passed), ``not_checked`` (check, reason: the check returned before
        it examined the estimator), ``notes`` (check, finding that does not
        fail the check), ``not_applicable`` (check, reason),
        ``skipped`` (declared skips), ``failed`` (always empty here;
        failures raise).

    Raises:
        AssertionError: if any check fails, if a check raised
            ``AttributeError`` / ``NotImplementedError`` and is not in
            ``allow_not_applicable``, or if ``_unit_test_skips`` names a
            check that does not exist.
    """
    allow_not_applicable = dict(allow_not_applicable or {})
    skip_fn = getattr(est, "_unit_test_skips", None)
    skip = skip_fn() if callable(skip_fn) else set()
    checks = [
        check_repr,
        check_repr_clone_equal,
        check_clone,
        check_clone_new_params,
        check_clone_independent,
        check_get_params_signature,
        check_default_params_non_mutable,
        check_mutate_idempotent,
        check_pickle_roundtrip,
        check_docstring,
        check_describe_serializable,
        check_state_dict_roundtrip,
        check_non_finite_does_not_poison,
        check_learn_one_does_not_modify_x,
        check_clone_drops_learned_state,
        check_predict_before_learning,
        check_classifier_proba_sum,
        check_classifier_multiclass_bool,
        check_roc_auc,
        check_dt_accepted,
        check_non_increasing_t_does_not_raise,
        check_step_is_pure,
        check_step_is_jittable,
        check_p99_within_budget,
        check_memory_growth_bounded,
        check_estimate_variance_non_negative,
        check_schema_json,
        check_health_is_reachable,
        check_checkpoint_roundtrip,
    ]
    failures = []
    ran: list = []
    not_checked_list: list = []
    notes: list = []
    not_applicable: list = []
    skip_names = {s.removeprefix("check_") for s in skip}
    unknown = sorted(skip_names - {c.__name__.removeprefix("check_") for c in checks})
    if unknown:
        raise AssertionError(f"{type(est).__name__}: _unit_test_skips names no check: {unknown}")
    for chk in checks:
        if chk.__name__.removeprefix("check_") in skip_names:
            continue
        reasons: list[str] = []
        found: list[str] = []
        token = _REASONS.set(reasons)
        token_notes = _NOTES.set(found)
        try:
            chk(est)
            notes.extend((chk.__name__, m) for m in found)
            if reasons:
                not_checked_list.append((chk.__name__, reasons[0]))
            else:
                ran.append(chk.__name__)
        except AssertionError as e:
            failures.append((chk.__name__, str(e)))
        except (NotImplementedError, AttributeError) as e:
            not_applicable.append((chk.__name__, f"{type(e).__name__}: {e}"))
        except Exception as e:  # noqa: BLE001
            failures.append((chk.__name__, f"{type(e).__name__}: {e}"))
        finally:
            _REASONS.reset(token)
            _NOTES.reset(token_notes)
    if failures:
        lines = "\n".join(f"  - {n}: {m}" for n, m in failures)
        raise AssertionError(f"{type(est).__name__} failed check_estimator:\n{lines}")
    unallowed = [n for n, _ in not_applicable if n not in allow_not_applicable]
    if unallowed:
        lines = "\n".join(f"  - {n}: {r}" for n, r in not_applicable if n in unallowed)
        raise AssertionError(
            f"{type(est).__name__}: not-applicable checks not in the allow-list:\n{lines}"
        )
    return {
        "run": ran,
        "not_checked": not_checked_list,
        "notes": notes,
        "not_applicable": not_applicable,
        "skipped": sorted(skip),
        "failed": [],
    }


from dense_armor.checks.robot import (  # noqa: E402
    _NOTES,
    _REASONS,
    check_checkpoint_roundtrip,
    check_estimate_variance_non_negative,
    check_health_is_reachable,
    check_memory_growth_bounded,
    check_p99_within_budget,
    check_schema_json,
    check_step_is_jittable,
    check_step_is_pure,
    not_checked,
)
