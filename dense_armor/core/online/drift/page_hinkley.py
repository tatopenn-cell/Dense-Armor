"""Page-Hinkley test for a change in the mean of a scalar stream.

Page, E. S. (1954). Continuous inspection schemes. Biometrika
41(1-2), 100-115. The formulation used here is the log-likelihood-ratio
CUSUM written down in Xie, Zou, Xie, Veeravalli (2021), "Sequential
(Quickest) Change Detection: Classical Results and New Directions",
Section II-C2: the log-likelihood ratio l(X) is accumulated and
compared with its running minimum (eq. 2),

    W_n = S_n - min_{0 <= k <= n} S_k,   S_n = sum_{k=1}^{n} l(X_k),

and the detector alarms when W_n exceeds a threshold b (eq. 3, the
maximum-likelihood form). With a Gaussian reference of unit variance
the log-likelihood ratio reduces to (x - mu_ref) / sigma_ref - delta,
where mu_ref is the running mean, sigma_ref the running standard
deviation of the stream, and delta is the slack in scale units.
Working in scale units makes delta and threshold independent of the
stream units, so the same parameters detect the same change on x and
on 1e-4 * x.
"""

import math

import numpy as np

from dense_armor.roles import DriftDetector


class PageHinkley(DriftDetector):
    """Page-Hinkley test for a change in the mean of a scalar stream.

    The running mean and the running standard deviation are those of all the
    samples since the last restart, not of a window. After a flag the
    detector restarts (``reset_on_drift=True``, the default): the totals, the
    mean, the standard deviation and the sample count are cleared, the new
    level becomes the reference and the first ``warmup`` samples after the
    flag are not checked, so a step that lasts is flagged once. With
    ``reset_on_drift=False`` only the total that fired (and its minimum)
    restarts: the mean and the standard deviation of the whole stream are
    kept, so a step that lasts keeps flagging every few samples (29 flags in
    the 500 samples after a step of 3 standard deviations, with
    ``delta=0.05, threshold=20``). A value that is not finite is skipped and
    counted in ``n_missing``, which a restart does not clear.

    Args:
        delta: reference slack, in scale units (multiples of the
            running standard deviation). Classical choice: half the
            shift size worth detecting. Default ``0.005``.
        threshold: alarm threshold on the accumulated deviation from
            its running minimum, in scale units. Default ``50.0``.
        two_sided: if ``True`` both upward and downward shifts are
            monitored; if ``False`` only upward. Default ``True``.
        warmup: number of samples before the first check. They are not
            ignored: they feed the running mean and standard deviation.
            Default ``30``. After a restart they are counted again.
        reset_on_drift: if ``True``, a flag restarts the whole state (mean,
            standard deviation, count and totals) so that the detector
            follows the new level; if ``False``, only the total that fired
            restarts. Default ``True``.

    Examples:
        >>> from dense_armor.core.online.drift.page_hinkley import PageHinkley
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> det = PageHinkley(delta=0.05, threshold=20.0)
        >>> stream = list(rng.normal(0, 1, 500)) + list(rng.normal(2, 1, 500))
        >>> for i, x in enumerate(stream):
        ...     _ = det.update(x)
        ...     if det.drift_detected:
        ...         print(i)
        ...         break
        508
    """

    def __init__(self, delta: float = 0.005, threshold: float = 50.0,
                 two_sided: bool = True, warmup: int = 30,
                 reset_on_drift: bool = True) -> None:
        super().__init__()
        self.delta = delta
        self.threshold = threshold
        self.two_sided = two_sided
        self.warmup = warmup
        self.reset_on_drift = reset_on_drift
        self._sum_x = 0.0
        self._sum_x2 = 0.0
        self._mean = 0.0
        self._n = 0
        self._s_pos = 0.0
        self._min_pos = 0.0
        self._s_neg = 0.0
        self._min_neg = 0.0
        self.n_missing_ = 0

    def _reset(self) -> None:
        super()._reset()
        self._sum_x = 0.0
        self._sum_x2 = 0.0
        self._mean = 0.0
        self._n = 0
        self._s_pos = 0.0
        self._min_pos = 0.0
        self._s_neg = 0.0
        self._min_neg = 0.0
        self.n_missing_ = 0

    def _unit_test_skips(self) -> set:
        return set()

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    def update(self, x: float, t: float | None = None) -> "PageHinkley":
        self._drift_detected = False
        if not np.isfinite(x):
            self.n_missing_ += 1
            return self
        x = float(x)
        self._n += 1
        self._sum_x += x
        self._sum_x2 += x * x
        self._mean = self._sum_x / self._n
        var = max(0.0, self._sum_x2 / self._n - self._mean * self._mean)
        scale = math.sqrt(var) if var > 1e-12 else 1.0
        if self._n < self.warmup:
            return self
        z = (x - self._mean) / scale
        self._s_pos += z - self.delta
        if self.two_sided:
            self._s_neg += -z - self.delta
        self._min_pos = min(self._min_pos, self._s_pos)
        if self.two_sided and self._s_neg < self._min_neg:
            self._min_neg = self._s_neg
        if self._s_pos - self._min_pos > self.threshold:
            self._flag(up=True)
        elif self.two_sided and self._s_neg - self._min_neg > self.threshold:
            self._flag(up=False)
        return self

    def _flag(self, up: bool) -> None:
        if self.reset_on_drift:
            missing = self.n_missing_
            self._reset()
            self.n_missing_ = missing
        elif up:
            self._s_pos = 0.0
            self._min_pos = 0.0
        else:
            self._s_neg = 0.0
            self._min_neg = 0.0
        self._drift_detected = True
