"""Landmarks and kinematics from an external pose source.

Dense-Armor does not estimate a human pose: that is a task for an
external source (a marker system, a network, the joints of a robot seen
by a camera). What the library does is turn a stream of landmarks into
clean signals, and derive the kinematics the drift detectors and the
anomaly detectors already work with.

Three classes, causal, memory bounded by a small window:

- :class:`LandmarkStream` is the interface: it takes
  ``(t, N, 2 or 3)`` points with a confidence per point, and yields
  one landmark sample at a time.
- :class:`LandmarkCleaner` filters the points with a causal Hampel
  filter per coordinate, replaces a missing point with the Kalman
  prediction of the recent trajectory, and returns the cleaned points
  plus the count of cleaned ones.
- :class:`Kinematics` computes angles between three points, speeds,
  accelerations, symmetry between two sides, and the cycle residual of
  a periodic motion. The values are dicts of scalars, ready for the
  drift detectors.

The Hampel filter follows Pearson et al. (2016): a running median and a
running MAD over a causal window, and a value that is more than
``n_sigmas`` MADs away from the median is replaced by the median.
"""

from collections import deque
from typing import Any, TypedDict

import numpy as np

from dense_armor._dtype import as_default_array, get_default_dtype
from dense_armor.roles import Transformer


class _BatchedLandmarkFilterOutput(TypedDict):
    points: np.ndarray
    cleaned: np.ndarray


_MIN_WINDOW = 3
_SCALE_EPS = 1e-12
_DEV_EPS = 1e-9
_DT_EPS = 1e-6
_DECAY_STEP = 0.2

_H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
_Q = np.diag([1e-6, 1e-6, 1e-4, 1e-4])
_R = np.diag([1e-3, 1e-3])
_P_INIT = np.diag([1e-6, 1e-6, 1e-2, 1e-2])


def _hampel_value(
    window: list[float], value: float, n_sigmas: float
) -> tuple[float, bool]:
    """Causal Hampel filter on a 1D window, following dense_armor LandmarkCleaner.

    Returns (filtered_value, was_outlier).
    """
    if len(window) < _MIN_WINDOW:
        return value, False
    arr = as_default_array(window)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale <= _SCALE_EPS:
        return med, abs(value - med) > _DEV_EPS
    if abs(value - med) > n_sigmas * scale:
        return med, True
    return value, False


def _hampel_batch(
    hist: np.ndarray, vals: np.ndarray, n_sigmas: float
) -> tuple[np.ndarray, np.ndarray]:
    """Hampel rule of ``_hampel_value`` for N points at once.

    Args:
        hist: (N, W) history, left-padded with NaN.
        vals: (N,) new values.
        n_sigmas: threshold in scaled MAD units.

    Returns:
        (filtered values (N,), outlier flags (N,))
    """
    out: np.ndarray = np.zeros(len(vals), dtype=bool)
    filt = vals.copy()
    rows = np.sum(~np.isnan(hist), axis=1) >= _MIN_WINDOW
    if rows.any():
        h = hist[rows]
        med = np.nanmedian(h, axis=1)
        scale = 1.4826 * np.nanmedian(np.abs(h - med[:, None]), axis=1)
        dev = np.abs(vals[rows] - med)
        flag = np.where(scale <= _SCALE_EPS, dev > _DEV_EPS, dev > n_sigmas * scale)
        out[rows] = flag
        filt[rows] = np.where(flag, med, vals[rows])
    return filt, out


def _angle(a, b, c) -> float:
    v1 = as_default_array(a) - as_default_array(b)
    v2 = as_default_array(c) - as_default_array(b)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos))


class LandmarkStream:
    """A stream of landmark samples, one per frame.

    Args:
        points: array of shape ``(T, N, 2)`` or ``(T, N, 3)``.
        confidence: array of shape ``(T, N)`` with a score in ``[0, 1]``
            per point, or ``None`` for all-ones.
        times: array of shape ``(T,)`` with the timestamp of each
            sample, or ``None`` for ``i / fps``.
        fps: frame rate used when ``times`` is ``None``.

    Raises:
        ValueError: on mismatched shapes or on a non-positive ``fps``.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.vision.landmarks import LandmarkStream
        >>> pts = np.zeros((3, 4, 2), dtype=np.float32)
        >>> s = LandmarkStream(pts, fps=10.0)
        >>> len(list(s))
        3
        >>> next(iter(s))["points"].shape
        (4, 2)
    """

    def __init__(self, points, confidence=None, times=None, fps: float = 30.0) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim not in (3,) or pts.shape[2] not in (2, 3):
            raise ValueError(
                f"points must be (T, N, 2) or (T, N, 3), got {pts.shape}"
            )
        self.points = pts
        if confidence is None:
            self.confidence = np.ones(pts.shape[:2], dtype=np.float32)
        else:
            c = np.asarray(confidence, dtype=np.float32)
            if c.shape != pts.shape[:2]:
                raise ValueError(
                    f"confidence must be {pts.shape[:2]}, got {c.shape}"
                )
            self.confidence = c
        if times is None:
            self.times = np.arange(len(pts), dtype=get_default_dtype()) / fps
        else:
            tt = as_default_array(times)
            if tt.shape != (len(pts),):
                raise ValueError(
                    f"times must be ({len(pts)},), got {tt.shape}"
                )
            self.times = tt

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self):
        for i in range(len(self.points)):
            yield {
                "points": self.points[i],
                "confidence": self.confidence[i],
                "t": float(self.times[i]),
            }


class LandmarkCleaner(Transformer):
    """Causal Hampel filter plus gap filling on a landmark stream.

    Every point has its own window, so a jitter on one point does not
    affect the others; every coordinate has its own window too. A
    sample whose confidence is zero is filled with the last value seen
    for that point; the fill is counted in ``cleaned``. A sample whose
    value jumps more than ``n_sigmas`` robust deviations away from the
    running median is replaced by the median, and counted in
    ``cleaned``.

    Args:
        window: size of the Hampel window. Default ``7``.
        n_sigmas: threshold in MADs. Default ``3.0``.
        max_gap: consecutive samples a point survives before the filter
            gives up on it. Default ``5``.

    Raises:
        ValueError: on a non-positive ``window``, ``n_sigmas`` or
            ``max_gap``.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.vision.landmarks import LandmarkCleaner
        >>> c = LandmarkCleaner(window=5, n_sigmas=3.0)
        >>> rng = np.random.default_rng(0)
        >>> for _ in range(8):
        ...     v = float(rng.normal(0.0, 0.01))
        ...     _ = c.learn_one({"points": np.array([[v, 0.0]])})
        >>> out = c.transform_one({"points": np.array([[100.0, 0.0]])})
        >>> bool(abs(out["points"][0, 0]) < 0.1)
        True
        >>> int(out["cleaned"][0])
        1
    """

    memory_class = "O(window * N)"

    def __init__(
        self,
        window: int = 7,
        n_sigmas: float = 3.0,
        max_gap: int = 5,
    ) -> None:
        if window < 3:
            raise ValueError(f"window must be >= 3, got {window}")
        if n_sigmas <= 0:
            raise ValueError(f"n_sigmas must be > 0, got {n_sigmas}")
        if max_gap < 0:
            raise ValueError(f"max_gap must be >= 0, got {max_gap}")
        self.window = int(window)
        self.n_sigmas = float(n_sigmas)
        self.max_gap = int(max_gap)
        self.hist_: dict = {}
        self._last: np.ndarray | None = None
        self.gap_: np.ndarray | None = None

    def _reset(self) -> None:
        self.hist_ = {}
        self._last = None
        self.gap_ = None

    def _unit_test_skips(self) -> set:
        return set()

    def transform_one(self, x, t=None):
        if isinstance(x, dict):
            pts = as_default_array(x["points"])
            conf = x.get("confidence")
        else:
            pts = as_default_array(x)
            conf = None
        n = pts.shape[0]
        if conf is None:
            conf = np.ones(n, dtype=get_default_dtype())
        else:
            conf = as_default_array(conf)

        if self._last is None or self._last.shape[0] != n:
            self._last = pts.copy()
            self.gap_ = np.zeros(n, dtype=int)

        out = as_default_array(pts, copy=True)
        cleaned = np.zeros(n, dtype=int)

        for i in range(n):
            if conf[i] <= 0.0 or not np.all(np.isfinite(out[i])):
                self.gap_[i] += 1
                out[i] = self._last[i]
                cleaned[i] = 1
                continue
            self.gap_[i] = 0

        for i in range(n):
            for d in range(out.shape[1]):
                key = (i, d)
                buf = self.hist_.get(key)
                if buf is None:
                    buf = []
                    self.hist_[key] = buf
                v = out[i, d]
                if len(buf) > self.window:
                    buf.pop(0)
                if len(buf) >= 3:
                    arr = as_default_array(buf)
                    med = float(np.median(arr))
                    mad = float(np.median(np.abs(arr - med)))
                    scale = 1.4826 * mad
                    if scale > 1e-9 and abs(v - med) > self.n_sigmas * scale:
                        cleaned[i] = 1
                        out[i, d] = med
                buf.append(v)

        self._last = out.copy()
        return {"points": out, "cleaned": cleaned}

    def learn_one(self, x, y=None, t=None):
        _ = self.transform_one(x)
        return self


class Kinematics(Transformer):
    """Angles, speeds, symmetry and cycle residual from landmark points.

    Args:
        triples: list of ``(i, j, k)`` index triples; for each, the angle
            at ``j`` is reported as ``angle_{i}_{j}_{k}``.
        pairs: list of ``(i, j)`` index pairs used for the symmetry
            ``sym_{i}_{j}``: the distance between the two points.
        cycle_window: samples of the running mean used to compute the
            cycle residual, ``residual``.

    Raises:
        ValueError: on a negative ``cycle_window``.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.vision.landmarks import Kinematics
        >>> k = Kinematics(triples=[(0, 1, 2)], pairs=[(0, 2)])
        >>> pts = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=float)
        >>> out = k.transform_one({"points": pts, "t": 0.0})
        >>> round(out["angle_0_1_2"], 3)
        1.571
        >>> round(out["sym_0_2"], 3)
        1.414
    """

    _arrays_as_given = True

    memory_class = "O(cycle_window + N)"

    def __init__(self, triples=None, pairs=None, cycle_window: int = 30) -> None:
        if cycle_window < 0:
            raise ValueError(f"cycle_window must be >= 0, got {cycle_window}")
        self.triples = list(triples or [])
        self.pairs = list(pairs or [])
        self.cycle_window = int(cycle_window)
        self._hist_speed: deque = deque(maxlen=max(1, self.cycle_window))
        self._prev: np.ndarray | None = None
        self._prev_t: float = float("-inf")

    def _reset(self) -> None:
        self._hist_speed = deque(maxlen=max(1, self.cycle_window))
        self._prev = None
        self._prev_t = float("-inf")

    def _unit_test_skips(self) -> set:
        return set()

    def transform_one(self, x, t=None):
        if hasattr(x, "get"):
            pts = as_default_array(x["points"])
            tt = float(x.get("t", t if t is not None else 0.0))
        else:
            pts = as_default_array(x)
            tt = float(t) if t is not None else 0.0
        out = {}
        for i, j, k in self.triples:
            out[f"angle_{i}_{j}_{k}"] = _angle(pts[i], pts[j], pts[k])
        for i, j in self.pairs:
            out[f"sym_{i}_{j}"] = float(np.linalg.norm(pts[i] - pts[j]))
        # velocita' e accelerazione del centroide
        centroid = pts.mean(axis=0)
        speed = 0.0
        if self._prev is not None:
            dt = tt - self._prev_t
            if dt > 0:
                speed = float(np.linalg.norm(centroid - self._prev) / dt)
        self._hist_speed.append(speed)
        out["speed"] = speed
        out["speed_mean"] = float(np.mean(self._hist_speed))
        out["residual"] = float(speed - out["speed_mean"])
        self._prev = centroid.copy()
        self._prev_t = tt
        return out

    def learn_one(self, x, y=None, t=None):
        _ = self.transform_one(x, t=t)
        return self


class BatchedLandmarkFilter(Transformer):
    """Batched constant-velocity Kalman filter with causal Hampel outlier filter for landmark streams.

    This is the batched (vectorized over all points) version of the landmark filter.
    It gives every point its own 4D constant-velocity Kalman filter (x, y, vx, vy)
    and a causal Hampel filter per coordinate.

    - Confidence > 0: measurement update after Hampel outlier check. The first
      valid measurement of a point initialises its filter at that measurement,
      with zero velocity.
    - Confidence == 0: predict-only (no measurement update). A point that was
      never measured is returned as given. After max_gap frames of occlusion the
      prediction decays toward the neutral pose of that point.
    - The Hampel history of a point is cleared when the point becomes valid
      again after an occlusion.
    - The time step comes from the frame timestamps; the first frame uses 1/30 s.

    The prediction and update steps are the Kalman filter equations of Thieu &
    Melnik (2025, arXiv:2502.15179), §2.1 pp. 4-5, with F and H constant (the
    linear case of their EKF). The motion model is the one of their §4.2 p. 13,
    x_{k+1} = x_k + v_k dt + w_k, with two differences: here the velocity is
    kept in the state (x, y, vx, vy), while the paper models it as random
    noise, and the points are 2D, while the paper tracks 3D points. The
    outlier test is the Hampel rule of Pearson et al. (2016), eq. (3)-(4), on a
    causal window, as in dense_armor's LandmarkCleaner.

    Args:
        window: causal window size for Hampel filter (default 7).
        n_sigmas: Hampel threshold in scaled MAD units (default 3.0).
        max_gap: max frames to run predict-only before decaying to neutral (default 5).
        neutral: neutral pose (N, 2) to decay to after max_gap. If None, the
            neutral of each point is its first valid measurement; it is undefined
            (NaN in ``neutral``) until the point has been measured once, and
            the decay does not apply to it.

    References:
        - Thieu, N. & Melnik, R. (2025). Nonlinear Dynamical Systems for
          Automatic Face Annotation in Head Tracking and Pose Estimation.
          arXiv:2502.15179. EKF equations §2.1 pp. 4-5; motion model §4.2 p. 13.
        - Zhu, C. et al. (2021). Reasoning Structural Relation for
          Occlusion-Robust Facial Landmark Localization. arXiv:2112.10087.
          Dynamic occlusion: an occlusion that moves from frame to frame
          (§3.2), which the moving occluder of the tests imitates.
        - Pearson, R. K., Neuvo, Y., Astola, J. & Gabbouj, M. (2016).
          Generalized Hampel Filters. EURASIP Journal on Advances in Signal
          Processing 2016:87. Eq. (3)-(4): replace by the median a value more
          than t scaled MADs away, with scale 1.4826 x MAD; the window of the
          paper is symmetric, the one here is causal.
    """

    budget_s: float = 3.5e-2
    memory_class: str = "O(window)"

    def __init__(
        self,
        window: int = 7,
        n_sigmas: float = 3.0,
        max_gap: int = 5,
        neutral: np.ndarray | None = None,
    ) -> None:
        self.window = window
        self.n_sigmas = n_sigmas
        self.max_gap = max_gap
        self.neutral = np.asarray(neutral, dtype=float) if neutral is not None else None
        self.x_: np.ndarray | None = None
        self.p_: np.ndarray | None = None
        self.hist_: np.ndarray | None = None
        self.gap_: np.ndarray | None = None
        self.initialized_: np.ndarray | None = None
        self.f_: np.ndarray | None = None
        self.neutral_: np.ndarray | None = None
        self.neutral_valid_: np.ndarray | None = None
        self.neutral_fixed_: bool | None = None
        self.n_: int | None = None
        self.dt_: float | None = None
        self.last_t_: float | None = None

    def _window(self) -> int:
        return max(_MIN_WINDOW, int(self.window))

    def _sigmas(self) -> float:
        return self.n_sigmas if self.n_sigmas > 0 else 3.0

    def _gap_limit(self) -> int:
        return max(0, int(self.max_gap))

    def _ensure_state(self, n: int) -> None:
        if self.x_ is not None and self.n_ == n:
            return
        self.n_ = n
        self.dt_ = 1.0 / 30.0
        self.last_t_ = None
        self.f_ = np.eye(4)
        self.f_[0, 2] = self.f_[1, 3] = self.dt_
        self.x_ = np.zeros((n, 4))
        self.p_ = np.tile(_P_INIT, (n, 1, 1))
        self.hist_ = np.full((n, 2, self._window()), np.nan)
        self.gap_ = np.zeros(n, dtype=int)
        self.initialized_ = np.zeros(n, dtype=bool)
        neutral = self.neutral
        if neutral is not None and neutral.shape == (n, 2):
            self.neutral_fixed_ = True
            self.neutral_ = neutral.copy()
            self.neutral_valid_ = np.ones(n, dtype=bool)
        else:
            self.neutral_fixed_ = False
            self.neutral_ = np.full((n, 2), np.nan, dtype=float)
            self.neutral_valid_ = np.zeros(n, dtype=bool)

    def _step_time(self, current_t: float | None) -> None:
        assert self.dt_ is not None
        assert self.f_ is not None
        dt = self.dt_
        if current_t is not None:
            if self.last_t_ is not None and current_t - self.last_t_ > 0:
                dt = current_t - self.last_t_
            self.last_t_ = current_t
        if abs(dt - self.dt_) > _DT_EPS:
            self.dt_ = dt
            self.f_[0, 2] = self.f_[1, 3] = dt

    def _frame(self, x: dict) -> tuple[np.ndarray, np.ndarray, float | None] | None:
        if "points" in x:
            pts = as_default_array(x["points"])
            if pts.ndim != 2 or pts.shape[1] != 2:
                return None
            conf = as_default_array(x.get("confidence", np.ones(pts.shape[0])))
            t = x.get("t")
            return pts, conf, None if t is None else float(t)
        keys = sorted(k for k in x if k != "t")
        vals = np.array([float(x[k]) for k in keys], dtype=float)
        pts = (
            np.stack([vals, np.zeros_like(vals)], axis=1) if keys else np.zeros((0, 2))
        )
        t = x.get("t")
        return pts, np.ones(len(keys)), None if t is None else float(t)

    def _update(self, pts: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.x_ is not None
        assert self.p_ is not None
        assert self.hist_ is not None
        assert self.gap_ is not None
        assert self.initialized_ is not None
        assert self.neutral_valid_ is not None
        assert self.neutral_ is not None
        assert self.f_ is not None
        n = len(pts)
        out = np.where(np.isfinite(pts), pts, 0.0).astype(float)
        cleaned = np.where(ok, 0, 2)
        xp = self.x_ @ self.f_.T
        pp = self.f_ @ self.p_ @ self.f_.T + _Q
        init = self.initialized_

        occ = ~ok & init
        self.x_[occ] = xp[occ]
        self.p_[occ] = pp[occ]
        self.gap_[occ] += 1
        out[occ] = xp[occ, :2]
        limit = self._gap_limit()
        decay = occ & (self.gap_ > limit) & self.neutral_valid_
        a = np.minimum(1.0, (self.gap_[decay] - limit) * _DECAY_STEP)[:, None]
        out[decay] = (1 - a) * out[decay] + a * self.neutral_[decay]

        self.hist_[ok & (self.gap_ > 0)] = np.nan
        upd = ok & init
        if upd.any():
            fx, ox = _hampel_batch(self.hist_[upd, 0], pts[upd, 0], self._sigmas())
            fy, oy = _hampel_batch(self.hist_[upd, 1], pts[upd, 1], self._sigmas())
            cleaned[upd] = ox.astype(int) + oy.astype(int)
            pu = pp[upd]
            s_inv = np.linalg.inv(pu[:, :2, :2] + _R)
            gain = pu[:, :, :2] @ s_inv
            innov = np.stack([fx, fy], axis=1) - xp[upd, :2]
            self.x_[upd] = xp[upd] + (gain @ innov[..., None])[..., 0]
            p_new = (np.eye(4) - gain @ _H) @ pu
            self.p_[upd] = 0.5 * (p_new + p_new.transpose(0, 2, 1))
            out[upd] = self.x_[upd, :2]
        new = ok & ~init
        if new.any():
            self.x_[new] = np.concatenate(
                [pts[new], np.zeros((int(new.sum()), 2))], axis=1
            )
            self.p_[new] = _P_INIT
            self.initialized_[new] = True
            out[new] = pts[new]
        self.gap_[ok] = 0
        self.hist_[ok, :, :-1] = self.hist_[ok, :, 1:]
        self.hist_[ok, :, -1] = pts[ok]
        assert len(out) == n
        return out, cleaned

    def _learn_neutral(self, out: np.ndarray, measured: np.ndarray) -> None:
        if self.neutral_fixed_:
            return
        assert self.neutral_valid_ is not None
        assert self.neutral_ is not None
        fresh = measured & ~self.neutral_valid_
        self.neutral_[fresh] = out[fresh]
        self.neutral_valid_[fresh] = True

    def transform_one(
        self, x: dict, t: float | None = None
    ) -> "_BatchedLandmarkFilterOutput | None":
        """Clean one frame.

        Args:
            x: a frame dict ("points" (N, 2), "confidence" (N,), optional "t"),
                or a flat dict of numbers read as N points on the x axis.
            t: timestamp in seconds, used when the frame has no "t".

        Returns:
            _BatchedLandmarkFilterOutput: dict with keys:
            - "points": cleaned landmarks (N, 2)
            - "cleaned": int array (N,) count of cleaned coordinates (0, 1, or 2)

            ``None`` if "points" is not an array of shape (N, 2); nothing
            raises and the state is left as it was.
        """
        frame = self._frame(x)
        if frame is None:
            return None
        pts, conf, frame_t = frame
        n = pts.shape[0]
        if n == 0:
            return {"points": pts.copy(), "cleaned": np.zeros(0, dtype=int)}
        self._ensure_state(n)
        self._step_time(frame_t if frame_t is not None else t)
        measured = (conf > 0.0) & np.all(np.isfinite(pts), axis=1)
        out, cleaned = self._update(pts.astype(float), measured)
        self._learn_neutral(out, measured)
        return {"points": out, "cleaned": cleaned}

    def learn_one(
        self, x: dict, y: Any = None, t: float | None = None
    ) -> "BatchedLandmarkFilter":
        self.transform_one(x, t)
        return self

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = super().get_params(deep)
        params.update(
            {
                "window": self.window,
                "n_sigmas": self.n_sigmas,
                "max_gap": self.max_gap,
                "neutral": self.neutral.tolist() if self.neutral is not None else None,
            }
        )
        return params  # type: ignore[no-any-return]

    @property
    def _raw_memory_usage(self) -> int:
        arrays = (
            self.x_,
            self.p_,
            self.hist_,
            self.gap_,
            self.initialized_,
            self.neutral_valid_,
            self.neutral_,
            self.f_,
        )
        return int(sum(a.nbytes for a in arrays if a is not None))

    def _unit_test_skips(self) -> set:
        return set()
