"""
armor.py — Armor: it arms the algorithms of the library, putting a detector, a drift detector, a
classifier, a regressor or a limit guard into the graph of Orca (``Armor().arm(...)``).

Use from code:
    from dense_armor import Armor
    orca = Armor().arm(detector, name="mine")
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .core.graph.orca import Orca


class Armor:
    """Arms the algorithms of the library.

    ``arm(thing)`` takes a detector, a drift detector, a classifier, a regressor or a
    limit guard, puts it in the graph of ``Orca`` and returns the ``Orca`` that has it.
    """

    def arm(
        self,
        thing: Any,
        name: str | None = None,
        orca: dict[str, Any] | None = None,
        **options: Any,
    ) -> "Orca":
        """Arm: put a tool in the graph of ``Orca`` and return the ``Orca`` that has it.

        Args:
            thing: the tool to arm, one of the two kinds below.
            name: the name of the opinion in the answer (default the name of the class).
            orca: a dict of arguments for ``Orca`` (``feature``, ``start_on``,
                ``advice``...); ``limits`` and ``opinions`` are set by ``arm`` and
                cannot be given here.
            **options: the arguments of the opinion of a role (``threshold``,
                ``feature``, ``features``).

        ``thing`` is one of:

        * a detector or a model of a role (``AnomalyDetector``, ``DriftDetector``,
          ``Classifier``, ``Regressor``): it becomes an opinion of the graph, read by
          :class:`~dense_armor.core.graph.opinion.RoleOpinion`; ``options`` are its
          arguments (``threshold``, ``feature``, ``features``). A classifier or a regressor
          needs the true value: ``orca.update(x, y=...)``;
        * a guard of a limit (``BandGuard``, ``PretradeGuard``, ``PhysicalLimitsGuard``): a
          violated limit gives the label ``limit``, whatever the other opinions say. One guard
          at a time.

        A model from tensor to tensor is not armed here: give it to
        ``orca.protect_and_forward(model, x)``, which reads its input and its output. Any
        other function is refused: its signature is not known.

        Each call adds to what the earlier calls armed, and returns a new ``Orca`` with
        all of it; arm everything before the first ``update``. Nothing is changed in the
        data.

        Raises:
            TypeError: if ``thing`` is none of the above.
            ValueError: if a guard is already armed, the name is taken, or ``orca`` has
                the key ``limits`` or ``opinions``.
        """
        from dense_armor.core.graph.opinion import BandGuard, PretradeGuard, RoleOpinion
        from dense_armor.core.graph.orca import Orca
        from dense_armor.roles import (
            AnomalyDetector,
            Classifier,
            DriftDetector,
            Regressor,
        )
        from dense_armor.roles.physics import PhysicalLimitsGuard

        taken = {"limits", "opinions"} & set(orca or {})
        if taken:
            raise ValueError(f"arm sets {sorted(taken)} itself: do not pass them in orca")
        pieces = self.__dict__.setdefault("_pieces", {})
        if isinstance(thing, (BandGuard, PretradeGuard, PhysicalLimitsGuard)):
            if self.__dict__.get("_guard") is not None:
                raise ValueError("a guard is already armed: one limit at a time")
            self._guard = thing
        elif isinstance(thing, (AnomalyDetector, DriftDetector, Classifier, Regressor)):
            base = name or type(thing).__name__.lower()
            key, k = base, 2
            while key in pieces or key in ("raw", "decision", "advice", "anomaly", "drift",
                                           "pressure", "limits"):
                if name is not None:
                    raise ValueError(f"the name {key!r} is taken: choose another")
                key, k = f"{base}_{k}", k + 1
            pieces[key] = RoleOpinion(thing, **options)
        else:
            raise TypeError(
                "arm takes a detector or a model of a role, or a guard of a limit; "
                "a model from tensor to tensor goes to Orca.protect_and_forward")
        return Orca(limits=self.__dict__.get("_guard"), opinions=dict(pieces), **(orca or {}))
