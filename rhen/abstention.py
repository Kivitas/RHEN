"""Geometry-based selective abstention: the verdict, the gate and its hull solver.

Split out of :mod:`rhen.rhen`, which still re-exports every name defined here.
The strict-JSON helpers shared by verdicts and results live here too, because this
module is the lowest layer of the engine (it imports nothing else from ``rhen``).
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Optional, get_args, get_origin

import torch

# --------------------------------------------------------------------------------------
# Strict JSON helpers (shared with rhen.primitives)
# --------------------------------------------------------------------------------------

#: String stand-ins for non-finite floats in strict JSON output.
_NONFINITE_TO_JSON = {math.inf: "Infinity", -math.inf: "-Infinity"}
_JSON_TO_NONFINITE = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def _json_safe(val: Any) -> Any:
    """Replace non-finite floats with strings so ``json.dumps(allow_nan=False)`` succeeds."""
    if isinstance(val, float) and not math.isfinite(val):
        return "NaN" if math.isnan(val) else _NONFINITE_TO_JSON[val]
    if isinstance(val, dict):
        return {k: _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    return val


def _strict_json_dumps(data: Any, indent: Optional[int] = None) -> str:
    return json.dumps(_json_safe(data), indent=indent, allow_nan=False)


def _leaf_value_types(tp: Any) -> list[Any]:
    """Leaf types a value of annotation ``tp`` can hold (dict keys excluded).

    ``get_origin`` also covers PEP 604 unions (``float | None``, whose origin is
    ``types.UnionType``), which carry no ``__origin__`` attribute.
    """
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is dict and len(args) == 2:
        return _leaf_value_types(args[1])
    if origin is not None and args:
        out: list[Any] = []
        for a in args:
            out.extend(_leaf_value_types(a))
        return out
    return [tp]


def _is_numeric_field(f: Any) -> bool:
    """Whether a dataclass field holds only numbers (so a sentinel string must be a float)."""
    leaves = _leaf_value_types(f.type)
    return float in leaves and all(t in (float, int, bool, type(None)) for t in leaves)


def _restore_nonfinite(val: Any) -> Any:
    if isinstance(val, str) and val in _JSON_TO_NONFINITE:
        return _JSON_TO_NONFINITE[val]
    if isinstance(val, list):
        return [_restore_nonfinite(v) for v in val]
    if isinstance(val, dict):
        return {k: _restore_nonfinite(v) for k, v in val.items()}
    return val


def _restore_nonfinite_fields(cls: Any, data: dict[str, Any]) -> dict[str, Any]:
    """Undo :func:`_json_safe` for the numeric fields of dataclass ``cls``.

    Only fields annotated as numbers are restored, so text such as an extracted
    value of ``"NaN"`` stays text.
    """
    out = dict(data)
    for f in fields(cls):
        if f.name in out and _is_numeric_field(f):
            out[f.name] = _restore_nonfinite(out[f.name])
    return out


# --------------------------------------------------------------------------------------
# Unified Geometry-Based Selective Abstention
# --------------------------------------------------------------------------------------

#: Decision labels emitted by the abstention gate.
ANSWER = "Answer"
ABSTAIN = "Abstain"
NEED_CLARIFICATION = "NeedClarification"


@dataclass
class AbstentionVerdict:
    """Outcome of the unified geometry-based selective abstention gate.

    Attributes:
        decision: One of ``"Answer"``, ``"Abstain"`` or ``"NeedClarification"``.
        reasons: Human-readable names of every detector that fired.
        free_energy: Helmholtz free energy, when available.
        conformal_size: ``|C(S)|``, when a conformal set was supplied.
        hull_distance: Distance from the query latent to the candidate convex hull.
        max_probability: Largest calibrated option probability.
    """

    decision: str
    reasons: list[str] = field(default_factory=list)
    free_energy: Optional[float] = None
    conformal_size: Optional[int] = None
    hull_distance: Optional[float] = None
    max_probability: Optional[float] = None

    @property
    def should_answer(self) -> bool:
        """Whether a decision may be returned to the caller."""
        return self.decision == ANSWER

    @property
    def should_abstain(self) -> bool:
        """Whether the engine must refuse rather than guess."""
        return self.decision in (ABSTAIN, NEED_CLARIFICATION)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "free_energy": self.free_energy,
            "conformal_size": self.conformal_size,
            "hull_distance": self.hull_distance,
            "max_probability": self.max_probability,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return _strict_json_dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AbstentionVerdict":
        valid_fields = {f.name for f in fields(cls)}
        data = _restore_nonfinite_fields(cls, data)
        return cls(**{k: v for k, v in data.items() if k in valid_fields})

    @classmethod
    def from_json(cls, data_str: str) -> "AbstentionVerdict":
        return cls.from_dict(json.loads(data_str))


def _affine_min_norm_weights(points: torch.Tensor) -> torch.Tensor:
    """Weights ``alpha`` with ``sum(alpha) = 1`` minimising ``||points^T alpha||``.

    ``points`` is ``[m, D]``. The solution of the KKT system is unique for an
    affinely independent set; a singular system falls back to least squares.
    """
    m = points.shape[0]
    kkt = torch.zeros(m + 1, m + 1, dtype=points.dtype)
    kkt[:m, :m] = points @ points.transpose(0, 1)
    kkt[:m, m] = 1.0
    kkt[m, :m] = 1.0
    rhs = torch.zeros(m + 1, dtype=points.dtype)
    rhs[m] = 1.0
    try:
        sol = torch.linalg.solve(kkt, rhs)
    except RuntimeError:
        sol = torch.linalg.pinv(kkt) @ rhs
    return sol[:m]


def _min_norm_point(points: torch.Tensor, max_iter_scale: int = 20) -> torch.Tensor:
    """Exact minimum-norm point of ``conv(rows of points)`` (Wolfe, 1976).

    The minimum-norm point is the Euclidean projection of the origin onto the
    hull, so its norm is the distance from the origin to the hull. Wolfe's
    active-set method reaches it in finitely many steps, which makes it exact
    where projected gradient descent is only sublinear: a query inside the hull
    is recognised as inside (distance ~ 0) regardless of conditioning.
    """
    pts = points.to(torch.float64)
    norms = (pts * pts).sum(dim=1)
    tol = 1e-12 * max(1.0, float(norms.max()))
    start = int(torch.argmin(norms))
    corral = [start]
    lam = torch.ones(1, dtype=torch.float64)
    x = pts[start].clone()
    budget = max_iter_scale * (pts.shape[0] ** 2) + 100
    for _ in range(budget):
        # Optimality: <x, p_j> >= ||x||^2 for every point. Otherwise add the worst one.
        j = int(torch.argmin(pts @ x))
        if float(x @ x) - float(x @ pts[j]) <= tol or j in corral:
            break
        corral.append(j)
        lam = torch.cat([lam, lam.new_zeros(1)])
        # Minor cycle: move the corral's affine minimiser back into the simplex.
        for _inner in range(budget):
            alpha = _affine_min_norm_weights(pts[corral])
            if bool((alpha >= -1e-12).all()):
                lam = alpha.clamp(min=0.0)
                lam = lam / lam.sum()
                break
            neg = alpha < 0
            theta = float((lam[neg] / (lam[neg] - alpha[neg])).min())
            lam = lam + theta * (alpha - lam)
            keep = lam > 1e-12
            corral = [corral[i] for i in range(len(corral)) if bool(keep[i])]
            lam = lam[keep]
            lam = lam / lam.sum()
        x = (lam.unsqueeze(1) * pts[corral]).sum(dim=0)
    return x


class GeometricAbstentionGate:
    """Combines free energy, conformal sets and latent convex-hull geometry.

    A decision engine that always emits an answer is a hallucination engine. This
    gate is the refusal path, and it fires on the union of three *independent*
    failure detectors -- each covering a case the others structurally cannot see:

    ==================  =======================================================
    Detector            Catches
    ==================  =======================================================
    Free energy         A state far off-manifold: every answer is a guess.
    Conformal set       No candidate carries enough mass to commit to
                       (``|C(S)| = 0``).
    Convex hull         The query lies outside the hull of the candidate
                       latents -- the state supports *no* candidate, even when
                       the probabilities look confident.
    ==================  =======================================================

    The convex-hull detector is the one that matters most in practice: a softmax
    can be confidently wrong, because it always produces a distribution. Checking
    whether the query is actually *inside* the region the options span catches
    that specific failure.

    Args:
        free_energy_threshold: ``E`` above which the state is off-manifold.
        max_conformal_set_size: At or below this, the conformal set is treated as
            uninformative.
        hull_distance_threshold: Distance outside the hull that counts as
            unsupported.
        min_margin: Below this probability margin the top two options are
            treated as indistinguishable, which warrants clarification rather
            than abstention.

    The energy threshold has a single source. A gate built without an explicit
    ``free_energy_threshold`` uses :data:`DEFAULT_FREE_ENERGY_THRESHOLD` when it
    is used on its own, and the engine's ``ood_detector.ood_threshold`` when a
    :class:`RhenEngine` evaluates through it. An explicit value (constructor or
    attribute assignment) always wins.

    The gate fails closed: non-finite probabilities, a non-finite hull distance
    and a failing hull solver all abstain. Mismatched latent shapes are a caller
    error and raise ``ValueError``.

    Margin modes (keyword ``margin_mode`` of :meth:`evaluate`):

    * ``"top2"``: the two most probable options must differ by ``min_margin``
      (mutually exclusive options: Noul, Choice, Score).
    * ``"threshold"``: every label must lie at least ``min_margin / 2`` from the
      selection ``threshold`` (independent labels: MultiChoice). For a binary
      Noul this is the same rule as ``"top2"``.
    * ``"confidence"``: ``probabilities`` is ``[c]``, a single confidence that the
      answer is right (Extract); the gate abstains unless ``c - (1 - c) >=
      min_margin``.
    """

    #: Energy cut-off of a gate used on its own (no engine, no explicit value).
    DEFAULT_FREE_ENERGY_THRESHOLD = 4.5

    _MARGIN_MODES = ("top2", "threshold", "confidence")

    def __init__(
        self,
        free_energy_threshold: Optional[float] = None,
        max_conformal_set_size: int = 0,
        hull_distance_threshold: float = 1e-3,
        min_margin: float = 0.10,
    ) -> None:
        self.free_energy_threshold = free_energy_threshold
        self.max_conformal_set_size = int(max_conformal_set_size)
        self.hull_distance_threshold = float(hull_distance_threshold)
        self.min_margin = float(min_margin)

    @property
    def free_energy_threshold(self) -> float:
        """Energy above which a state is off-manifold (see the class docstring)."""
        explicit = getattr(self, "_free_energy_threshold", None)
        return self.DEFAULT_FREE_ENERGY_THRESHOLD if explicit is None else explicit

    @free_energy_threshold.setter
    def free_energy_threshold(self, value: Optional[float]) -> None:
        self._free_energy_threshold = None if value is None else float(value)

    @property
    def has_explicit_free_energy_threshold(self) -> bool:
        """Whether the energy threshold was set explicitly rather than defaulted."""
        return getattr(self, "_free_energy_threshold", None) is not None

    @staticmethod
    def _as_matrix(latents: Sequence[Sequence[float]]) -> torch.Tensor:
        return torch.as_tensor(latents, dtype=torch.float64)

    def convex_hull_distance(
        self,
        option_latents: Sequence[Sequence[float]],
        query_latent: Sequence[float],
    ) -> float:
        """Signed distance from ``query_latent`` to the candidates' convex hull.

        Returns ``<= 0`` when the query is inside the hull, and the (positive)
        distance to the closest point on the hull when it is outside.

        The distance from ``q`` to ``conv(z_1..z_K)`` equals the norm of the
        minimum-norm point of ``conv(z_i - q)``, which is computed exactly by
        Wolfe's active-set method. ``K`` is small (typically 2-8), so no Qhull
        construction is needed, and the result does not depend on grid resolution
        or on iteration counts: a query that is a convex combination of the
        candidates is always reported inside.

        Args:
            option_latents: ``[K, D]`` candidate option latents.
            query_latent: ``[D]`` query / state latent.

        Returns:
            Negative inside the hull, positive outside, ``nan`` when either input
            is not finite.

        Raises:
            ValueError: ``option_latents`` is not a non-empty ``[K, D]`` matrix, or
                the query's dimension differs from ``D``.
        """
        opts = self._as_matrix(option_latents)
        if opts.ndim != 2 or opts.shape[0] == 0 or opts.shape[1] == 0:
            raise ValueError(
                f"option_latents must be a non-empty [K, D] matrix, got shape {tuple(opts.shape)}"
            )

        q = torch.as_tensor(query_latent, dtype=torch.float64).reshape(-1)
        if q.numel() != opts.shape[1]:
            raise ValueError(
                f"query_latent has dimension {q.numel()} but option latents have dimension {opts.shape[1]}"
            )
        if not (bool(torch.isfinite(opts).all()) and bool(torch.isfinite(q).all())):
            return float("nan")

        best = float(torch.linalg.vector_norm(_min_norm_point(opts - q)))

        # Inside test: a distance of ~0 means q is a convex combination of the
        # candidates, so report it as inside (negative).
        return -best if best <= self.hull_distance_threshold else best

    def evaluate(
        self,
        probabilities: dict[str, float] | list[float] | None = None,
        free_energy: Optional[float] = None,
        conformal_set: Optional[dict[str, Any]] = None,
        option_latents: Optional[Sequence[Sequence[float]]] = None,
        query_latent: Optional[Sequence[float]] = None,
        *,
        margin_mode: str = "top2",
        threshold: float = 0.5,
        free_energy_threshold: Optional[float] = None,
    ) -> AbstentionVerdict:
        """Run all applicable detectors and return the combined verdict.

        Args:
            probabilities: Option probabilities, as a dict or a list.
            free_energy: Helmholtz free energy for the branch.
            conformal_set: A conformal prediction set, as returned by
                :class:`ConformalPredictionEngine`.
            option_latents: ``[K, D]`` candidate option latents.
            query_latent: ``[D]`` query / state latent.
            margin_mode: ``"top2"``, ``"threshold"`` or ``"confidence"`` (see the
                class docstring).
            threshold: Selection threshold for ``margin_mode="threshold"``.
            free_energy_threshold: Energy cut-off for this call. Used only when the
                gate has no explicit threshold of its own; the engine passes its
                OOD detector's threshold here.

        Returns:
            An :class:`AbstentionVerdict`.

        Raises:
            ValueError: unknown ``margin_mode``, or mismatched latent shapes.
        """
        if margin_mode not in self._MARGIN_MODES:
            raise ValueError(f"margin_mode must be one of {self._MARGIN_MODES}, got {margin_mode!r}")
        reasons: list[str] = []

        # Normalize probabilities to a list.
        if probabilities is None:
            probs: list[float] = []
        elif isinstance(probabilities, dict):
            probs = [float(p) for p in probabilities.values()]
        else:
            probs = [float(p) for p in probabilities]

        # A non-finite probability is a model failure, not a confident answer.
        probs_fired = any(not math.isfinite(p) for p in probs)
        if probs_fired:
            reasons.append("non-finite probabilities")
            max_prob = None
        else:
            max_prob = max(probs) if probs else None

        if self.has_explicit_free_energy_threshold or free_energy_threshold is None:
            energy_threshold = self.free_energy_threshold
        else:
            energy_threshold = float(free_energy_threshold)

        # Detector 1: free energy (off-manifold state).
        energy_fired = False
        energy_value: Optional[float] = None
        if free_energy is not None:
            try:
                f = float(free_energy)
                energy_value = f
                # NaN energy is a detector failure, not a low-energy state.
                energy_fired = math.isnan(f) or f > energy_threshold
                if energy_fired:
                    reasons.append(f"free_energy {f:.3f} > {energy_threshold}")
            except (TypeError, ValueError):
                energy_fired = False

        # Detector 2: conformal set emptiness.
        conformal_size: Optional[int] = None
        conformal_fired = False
        if isinstance(conformal_set, dict) and conformal_set.get("calibrated") is False:
            # An uncalibrated set carries no coverage guarantee, so its size is not
            # evidence either way. Record why this detector is silent; do not fire.
            reasons.append("conformal uncalibrated")
        elif conformal_set is not None:
            if isinstance(conformal_set, dict):
                for key in ("set", "prediction_set", "options", "candidates"):
                    if key in conformal_set:
                        conformal_size = len(conformal_set[key])
                        break
            elif isinstance(conformal_set, (list, tuple, set)):
                conformal_size = len(conformal_set)
            if conformal_size is not None:
                conformal_fired = conformal_size <= self.max_conformal_set_size
                if conformal_fired:
                    reasons.append(f"empty conformal set |C(S)|={conformal_size}")

        # Detector 3: latent convex hull geometry. Shape errors propagate; a
        # non-finite distance or a solver failure abstains.
        hull_distance: Optional[float] = None
        hull_fired = False
        if option_latents is not None and query_latent is not None:
            try:
                hull_distance = self.convex_hull_distance(option_latents, query_latent)
            except (RuntimeError, IndexError) as exc:
                hull_fired = True
                reasons.append(f"hull detector failed ({type(exc).__name__})")
            else:
                if not math.isfinite(hull_distance):
                    hull_fired = True
                    reasons.append("non-finite hull distance")
                    hull_distance = None
                else:
                    hull_fired = hull_distance > self.hull_distance_threshold
                    if hull_fired:
                        reasons.append(f"query outside option convex hull (d={hull_distance:.4f})")

        # Margin / confidence test for the answer itself.
        clarify = False
        low_confidence = False
        if not probs_fired and probs:
            if margin_mode == "top2" and len(probs) >= 2:
                ordered = sorted(probs, reverse=True)
                margin = ordered[0] - ordered[1]
                if margin < self.min_margin:
                    clarify = True
                    reasons.append(f"top-2 margin {margin:.4f} < {self.min_margin}")
            elif margin_mode == "threshold":
                t = float(threshold)
                labels = list(probabilities.keys()) if isinstance(probabilities, dict) else list(range(len(probs)))
                distances = [abs(p - t) for p in probs]
                i_min = min(range(len(probs)), key=lambda i: distances[i])
                if distances[i_min] < self.min_margin / 2.0:
                    clarify = True
                    reasons.append(
                        f"label {labels[i_min]!r} p={probs[i_min]:.4f} within "
                        f"{self.min_margin / 2.0} of threshold {t}"
                    )
            elif margin_mode == "confidence":
                c = probs[0]
                if c - (1.0 - c) < self.min_margin:
                    low_confidence = True
                    reasons.append(f"confidence {c:.4f} < {(1.0 + self.min_margin) / 2.0:.4f}")

        # Aggregation. A structurally unanswerable state (off-manifold, with no
        # admissible candidate at all, or with a failed detector) is an Abstain.
        # A state that is on-manifold and has candidates, but where the top two
        # are indistinguishable, is a NeedClarification -- the answer probably
        # exists, the question is just under-specified.
        if probs_fired or energy_fired or hull_fired or conformal_fired or low_confidence:
            decision = ABSTAIN
        elif clarify:
            decision = NEED_CLARIFICATION
        else:
            decision = ANSWER

        return AbstentionVerdict(
            decision=decision,
            reasons=reasons,
            free_energy=energy_value,
            conformal_size=conformal_size,
            hull_distance=hull_distance,
            max_probability=max_prob,
        )
