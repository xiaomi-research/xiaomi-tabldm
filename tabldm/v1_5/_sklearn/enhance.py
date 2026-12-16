# Copyright (C) 2026 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Optional inference-time enhancement for the v1.5 estimators (numpy / scikit-learn only).

Configuration
-------------
:class:`EnhanceConfig` holds every enhancement knob and, through :class:`ConfReuseOptions`, the
only copy of every default. The estimators expose two arguments, which
:meth:`EnhanceConfig.from_params` turns into that object:

``enhance``
    ``True`` / ``"all"`` (default): every arm is on.
    ``False`` / ``"off"``: enhancement off.
    Any combination of the arm names ``"binary"``, ``"multiclass"`` and ``"regression"``, as a
    comma/space-separated string (``"binary,regression"``) or a sequence (``["binary", "regression"]``).

    An arm only runs where it applies: the classifier takes ``binary`` for two classes and
    ``multiclass`` for three or more, the regressor takes ``regression``. An arm that does not
    apply to the estimator, or to the class count, is inert rather than an error, so one setting
    can be shared by a mixed binary / multiclass / regression evaluation (for example
    ``enhance="binary,regression"`` runs the binary arm on the two-class datasets, the regression
    arm on the regression ones, and leaves the multiclass datasets plain).
``enhance_options``
    Overrides keyed by the :class:`EnhanceConfig` field names: ``binary``, ``binary_cat_random``,
    ``multiclass``, ``views``, ``regression``, ``tail_clip``, and ``conf_reuse`` (a dict of
    :class:`ConfReuseOptions`). ``None`` or an omitted key keeps the default. Unknown keys and
    out-of-range values raise in ``fit``. ``binary_cat_random`` is the binary arm's per-member
    categorical code permutation: ``"auto"`` (default), ``"all_categorical"``, ``"by_idx"`` or
    ``"off"``. It travels with the arm, so multiclass and regression
    are unaffected; the estimator's own ``cat_random*`` flags remain explicit overrides for every
    task.

``fit`` validates the two into ``enhance_config_`` and then resolves them for the task at hand
(:meth:`EnhanceConfig.for_classifier` / :meth:`EnhanceConfig.for_regression`); the estimator stores that
resolution and reads nothing else. The multiclass view sub-estimators are cloned with
``enhance=False``, so they never re-enter this configuration.

Methods
-------
Multiclass (``enhance_options={"multiclass": ...}``, ``"multiview_deadzone"`` by default)
    1. *Multi-view*: the model is run once per input view and the probabilities are merged by a
       geometric mean (clip, renormalise, mean of the logs, exp, renormalise).

       * ``v0``: the original table;
       * ``v2``: numerical columns through a ``QuantileTransformer`` (normal output);
       * ``v9``: categorical columns with 3 to 10 levels expanded to one-hot dummies.
    2. *Dead-zone prior matching* (``"multiview_deadzone"``): the mean predicted probability over
       the test table is pulled towards the training class frequencies ``pi``, but only as far as
       the sampling resolution ``delta = 1 / n_test`` demands: the target is the projection of the
       mean onto ``[pi - delta, pi + delta]``, and a multiplicative fixed point finds per-class
       weights that reach it. A mean already inside the zone leaves the output unchanged.
       ``"multiview_prior"`` matches the mean to ``pi`` itself (no zone) and ``"multiview"`` stops
       after step 1.

Binary (``enhance_options={"binary": "conf_reuse"}``, the default)
    Two rounds on the model itself, with no extra views. The arm also carries
    ``cat_random="auto"`` by default: the columns ``auto`` selects get a per-member code
    permutation and the target class order is shuffled per member.
    1. Round one predicts every test row and keeps the per-member logits. The confidence of a row
       is the mean over members of its maximum class probability.
    2. The rows at or above ``high_threshold`` are injected into the context as pseudo-labelled
       rows, each member keeping its own argmax (``select_conf_reuse_rows`` caps them at
       ``max_inject`` of the query rows); the preprocessing stays the one fitted on the original
       context (see :func:`frozen_recipe`).
    3. The rows below ``low_threshold`` are predicted again from that larger context, and their
       logits are blended ``blend`` with round one before the softmax. Rows between the two
       thresholds keep their first-round probability.

    The second round is skipped, leaving round one, when the context is smaller than
    ``min_samples``, when the context reaches ``gate`` rows, when there are no low-confidence rows,
    when no row clears ``high_threshold``, or when ``blend`` is 0. Nothing reads the test labels:
    the pseudo labels are the model's own predictions.

Regression (``enhance_options={"regression": "target_power_tail"}``, the default)
    Not in this module: the recipe routes half of the members through a target-side
    ``PowerTransform`` and clamps their inverted quantile grids (see
    :func:`tabldm.v1_5._model.recipe.default_recipe`).

Prior matching is *transductive*: it uses the mean prediction over everything passed to one
``predict_proba`` call (never test labels). Call it on the whole test table at once. With
``n_test`` small, or a test table whose class mix really differs from the training one, leave it
off (``enhance_options={"multiclass": "multiview"}``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional, Sequence

import numpy as np

VIEW_NAMES = ("v0", "v2", "v9")
BINARY_METHODS = ("conf_reuse",)
MULTICLASS_METHODS = ("multiview", "multiview_prior", "multiview_deadzone")
REGRESSION_METHODS = ("target_power_tail",)
#: Modes of the binary arm's per-member categorical code permutation (``binary_cat_random``).
CAT_RANDOM_MODES = ("off", "auto", "all_categorical", "by_idx")
#: The arms ``enhance`` may name; each applies to one task and is inert everywhere else.
ENHANCE_ARMS = ("binary", "multiclass", "regression")
#: The arms ``enhance`` runs by default; ``True``/``"all"`` still names every arm explicitly.
DEFAULT_ARMS = frozenset({"binary", "multiclass"})
#: The two whole-set keywords; ``True``/``False`` fold into them.
ENHANCE_KEYWORDS = ("all", "off")

_PROB_EPS = 1e-12
_ONEHOT_MIN_LEVELS = 3
_ONEHOT_MAX_LEVELS = 10


@dataclass(frozen=True)
class ConfReuseOptions:
    """Knobs of the binary ``conf_reuse`` arm; see :func:`select_conf_reuse_rows`.

    The defaults are the binary arm of the reference evaluation: high 0.85 / low 0.60 / blend 0.4
    / max_inject 0.5, plus a 32768-row context gate that turns the second round off on tables large
    enough for it to be too expensive.
    """

    high_threshold: float = 0.85
    low_threshold: float = 0.60
    blend: float = 0.4
    max_inject: float = 0.5
    min_samples: int = 50
    gate: int = 30000

    @classmethod
    def from_dict(cls, options: Optional[dict] = None) -> "ConfReuseOptions":
        """Overlay ``options`` on the defaults and check every value; ``None`` keeps the default."""
        options = {} if options is None else dict(options)
        unknown = set(options) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown conf_reuse option(s) {sorted(unknown)}. Use {sorted(f.name for f in fields(cls))}.")
        resolved = {item.name: item.default for item in fields(cls)}
        for name, value in options.items():
            if value is None:
                continue
            if isinstance(value, bool):
                raise ValueError(f"conf_reuse {name} must be numeric, not boolean")
            value = float(value)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"conf_reuse {name} must be finite and nonnegative")
            if name in ("high_threshold", "low_threshold", "blend"):
                if value > 1:
                    raise ValueError(f"conf_reuse {name} must be in [0, 1]")
            elif name in ("min_samples", "gate") or (name == "max_inject" and value >= 1):
                if not value.is_integer():
                    raise ValueError(f"conf_reuse {name} must be an integer count")
                value = int(value)
            resolved[name] = value
        options = cls(**resolved)
        if options.low_threshold > options.high_threshold:
            raise ValueError("conf_reuse low_threshold must not exceed high_threshold")
        return options


@dataclass(frozen=True)
class ClassifierEnhancement:
    """The classifier arm chosen for one class count; the predictor reads only this."""

    method: str
    views: tuple = VIEW_NAMES
    conf_reuse: Optional[ConfReuseOptions] = None
    #: Per-member categorical code permutation carried by the arm (``"off"`` means none).
    cat_random: str = "off"


@dataclass(frozen=True)
class RegressionEnhancement:
    """The regressor arm; ``tail_clip`` bounds are computed from the context target at fit."""

    method: str
    tail_clip: bool


@dataclass(frozen=True)
class EnhanceConfig:
    """Every enhancement knob, with the defaults in one place.

    Built from the estimator's ``enhance`` and ``enhance_options`` by :meth:`from_params`, then
    specialised by :meth:`for_classifier` or :meth:`for_regression`.
    """

    arms: frozenset = DEFAULT_ARMS                       # set by ``enhance`` alone
    binary: str = "conf_reuse"                          # classifier, two classes
    binary_cat_random: str = "auto"                     # classifier, binary arm augmentation
    multiclass: str = "multiview_deadzone"              # classifier, three or more classes
    views: tuple = VIEW_NAMES                           # classifier, multiclass views
    regression: str = "target_power_tail"               # regressor
    tail_clip: bool = True                              # regressor, power members only
    conf_reuse: ConfReuseOptions = field(default=ConfReuseOptions())  # classifier, binary knobs

    @classmethod
    def from_params(
        cls, enhance: bool | str | Sequence[str] = "binary,multiclass", options: Optional[dict] = None
    ) -> "EnhanceConfig":
        """Validate the estimator's two enhancement arguments and return the config."""
        arms = _enhance_arms(enhance)
        options = {} if options is None else dict(options)
        # ``arms`` is set by ``enhance`` alone: keeping it out of the options bag leaves one switch.
        allowed = {item.name for item in fields(cls)} - {"arms"}
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unknown enhance option(s) {sorted(unknown)}. Use {sorted(allowed)}.")
        values = {name: value for name, value in options.items() if value is not None}
        if "binary" in values and values["binary"] not in BINARY_METHODS:
            raise ValueError(f"Unknown enhance binary {values['binary']!r}. Use one of {BINARY_METHODS}.")
        if "binary_cat_random" in values and values["binary_cat_random"] not in CAT_RANDOM_MODES:
            raise ValueError(
                f"Unknown enhance binary_cat_random {values['binary_cat_random']!r}. "
                f"Use one of {CAT_RANDOM_MODES}."
            )
        if "multiclass" in values and values["multiclass"] not in MULTICLASS_METHODS:
            raise ValueError(f"Unknown enhance multiclass {values['multiclass']!r}. Use one of {MULTICLASS_METHODS}.")
        if "regression" in values and values["regression"] not in REGRESSION_METHODS:
            raise ValueError(f"Unknown enhance regression {values['regression']!r}. Use one of {REGRESSION_METHODS}.")
        if "views" in values:
            views = tuple(values["views"])
            if not views or any(view not in VIEW_NAMES for view in views) or len(set(views)) != len(views):
                raise ValueError(f"enhance views must be a non-empty, duplicate-free subset of {VIEW_NAMES}, got {views}.")
            values["views"] = views
        if "tail_clip" in values and not isinstance(values["tail_clip"], bool):
            raise ValueError("enhance tail_clip must be a boolean")
        if "conf_reuse" in values:
            conf_reuse = values["conf_reuse"]
            values["conf_reuse"] = (
                conf_reuse if isinstance(conf_reuse, ConfReuseOptions) else ConfReuseOptions.from_dict(conf_reuse)
            )
        return cls(arms=arms, **values)

    def for_classifier(self, n_classes: int) -> Optional[ClassifierEnhancement]:
        """The classifier arm for ``n_classes``; ``None`` leaves the model plain."""
        if n_classes <= 2:
            if "binary" not in self.arms:
                return None
            return ClassifierEnhancement(
                self.binary,
                conf_reuse=self.conf_reuse,
                cat_random=self.binary_cat_random,
            )
        if "multiclass" not in self.arms:
            return None
        return ClassifierEnhancement(self.multiclass, views=self.views)

    def for_regression(self) -> Optional[RegressionEnhancement]:
        """The regressor arm; ``None`` leaves the model plain."""
        if "regression" not in self.arms:
            return None
        return RegressionEnhancement(self.regression, self.tail_clip)


def _enhance_arms(enhance: bool | str | Sequence[str]) -> frozenset:
    """``True``/``False``, ``"all"``/``"off"`` and any arm combination to one arm set."""
    if isinstance(enhance, bool):
        return frozenset(ENHANCE_ARMS) if enhance else frozenset()
    if isinstance(enhance, str):
        tokens = enhance.replace(",", " ").split()
    elif isinstance(enhance, (list, tuple, set, frozenset)):
        tokens = [str(token).strip() for token in enhance]
    else:
        raise ValueError(f"Unknown enhance {enhance!r}. Use True/False, 'all', 'off', or arm names from {ENHANCE_ARMS}.")
    tokens = [token.lower() for token in tokens if token]
    if not tokens:
        raise ValueError(f"enhance={enhance!r} names no arm. Use 'off', 'all', or names from {ENHANCE_ARMS}.")
    if len(tokens) > 1 and (set(tokens) & set(ENHANCE_KEYWORDS)):
        raise ValueError(f"enhance={enhance!r} mixes {ENHANCE_KEYWORDS} with arm names; use one or the other.")
    if "all" in tokens:
        return frozenset(ENHANCE_ARMS)
    if "off" in tokens:
        return frozenset()
    unknown = sorted(set(tokens) - set(ENHANCE_ARMS))
    if unknown:
        raise ValueError(f"Unknown enhance arm(s) {unknown}. Use 'all', 'off', or names from {ENHANCE_ARMS}.")
    return frozenset(tokens)


def softmax_logits(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax over ``axis`` (float64)."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def injection_limit(max_inject, query_rows: int) -> int:
    """Rows the pseudo-context may take: a fraction of the query rows, or an absolute count."""
    if 0 < max_inject < 1:
        return max(1, int(query_rows * max_inject))
    return min(int(max_inject), query_rows)


def select_conf_reuse_rows(confidence: np.ndarray, context_rows: int, options: ConfReuseOptions) -> tuple:
    """Split the query rows of one ``predict`` call into pseudo-context and re-inferred rows.

    ``confidence`` is one value per query row (the mean over members of the maximum class
    probability). Returns ``(high, low, reason)``: the row indices injected into the context, the
    row indices re-inferred in the second round, and why the second round was skipped (``None``
    when it runs). No label is read.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    high = np.flatnonzero(confidence >= options.high_threshold)
    low = np.flatnonzero(
        (confidence < options.low_threshold) & (confidence < options.high_threshold)
    )
    reason = None
    if context_rows < options.min_samples:
        reason = "insufficient_context"
    elif len(confidence) < 2:
        reason = "insufficient_query_rows"
    elif options.blend == 0:
        reason = "zero_blend"
    elif not len(low):
        reason = "no_low_confidence_queries"
    elif not len(high):
        reason = "no_high_confidence_queries"
    limit = injection_limit(options.max_inject, len(confidence))
    if len(high) > limit:
        high = high[np.argsort(-confidence[high], kind="stable")[:limit]]
    if reason is None and not len(high):
        reason = "zero_injection_limit"
    if reason is None and options.gate and context_rows >= options.gate:
        reason = "context_rows_gate"
    return high, low, reason


def frozen_recipe(recipe):
    """The same ``recipe`` with feature and target pipelines that only transform, never refit.

    The second round of ``conf_reuse`` adds query rows to the context; fitting the recipe again on
    that larger table would move every standardization, clip and power statistic. This keeps the
    preprocessing fitted on the original context and applies it to the injected rows, and drops
    the output pipeline so the caller gets the per-member logits.
    """
    from tabldm.v1_5._model.preprocess_common import Identity
    from tabldm.v1_5._model.preprocess_core import EnsembleProcessor, Recipe

    class _Frozen(EnsembleProcessor):
        requires_fit = False

        def __init__(self, processor) -> None:
            super().__init__()
            self.processor = processor
            self.handles_stypes = processor.handles_stypes

        def _transform_ensemble(self, ensemble_table):
            return self.processor.transform_ensemble(ensemble_table)

    return Recipe(
        features=_Frozen(recipe.features),
        target=_Frozen(recipe.target),
        output=Identity(),
    )


# ---------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------
class ViewBuilder:
    """Builds the input tables of the enabled views; transformers are fitted on the train table only.

    ``cat_indices`` are the user's categorical columns (the one-hot view expands only these),
    ``merged_cat`` additionally holds the numerical columns that the model types as categorical
    (low-cardinality inference). Those are never transformed, so a view changes the values and not
    the column typing.
    """

    def __init__(self, views, cat_indices, merged_cat, random_state: int, onehot_columns=None):
        self.views = tuple(views)
        self.cat_indices = sorted({int(i) for i in cat_indices})
        # Columns the one-hot view may expand; default the categorical ones. They differ when the
        # categorical columns enter as numbers (matched recipe): expanded, but never typed categorical.
        self.onehot_columns = self.cat_indices if onehot_columns is None else sorted({int(i) for i in onehot_columns})
        self.merged_cat = sorted({int(i) for i in merged_cat})
        self.random_state = int(random_state)

    def fit(self, X: np.ndarray) -> "ViewBuilder":
        X = np.asarray(X, dtype=np.float64)
        n_cols = X.shape[1]
        self.merged_num_ = [i for i in range(n_cols) if i not in set(self.merged_cat)]
        self.quantile_ = None
        if "v2" in self.views and self.merged_num_:
            from sklearn.preprocessing import QuantileTransformer

            # NaN is ignored in fit and kept in transform (scikit-learn >= 1.1).
            self.quantile_ = QuantileTransformer(output_distribution="normal", random_state=self.random_state)
            self.quantile_.fit(X[:, self.merged_num_])
        self.onehot_ = None
        self.expand_: list[int] = []
        if "v9" in self.views:
            self._fit_onehot(X)
        return self

    def _fit_onehot(self, X: np.ndarray) -> None:
        for c in self.onehot_columns:
            col = X[:, c]
            nan = np.isnan(col)
            levels = len(np.unique(col[~nan])) + (1 if nan.any() else 0)  # NaN counts as one level
            if _ONEHOT_MIN_LEVELS <= levels <= _ONEHOT_MAX_LEVELS:
                self.expand_.append(c)
        if not self.expand_:
            return
        from sklearn.preprocessing import OneHotEncoder

        # Unseen categories at predict time give an all-zero dummy row.
        self.onehot_ = OneHotEncoder(categories="auto", handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        self.onehot_.fit(X[:, self.expand_])
        kept = [c for c in range(X.shape[1]) if c not in set(self.expand_)]
        n_dummies = int(sum(len(c) for c in self.onehot_.categories_))
        pos = {c: i for i, c in enumerate(kept)}
        # Layout: kept original columns, then the dummy block (all categorical).
        self.onehot_cat_ = [pos[c] for c in self.merged_cat if c not in set(self.expand_)] + list(
            range(len(kept), len(kept) + n_dummies)
        )

    def transform(self, view: str, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """``(table, categorical column indices)`` of ``view`` for the table ``X``."""
        X = np.asarray(X, dtype=np.float64)
        if view == "v0":
            return X, list(self.merged_cat)
        if view == "v2":
            out = X.copy()
            if self.quantile_ is not None:
                out[:, self.merged_num_] = self.quantile_.transform(X[:, self.merged_num_])
            return out, list(self.merged_cat)
        if view == "v9":
            if self.onehot_ is None:  # nothing to expand: the original table
                return X, list(self.merged_cat)
            keep = np.ones(X.shape[1], dtype=bool)
            keep[self.expand_] = False
            dummies = self.onehot_.transform(X[:, self.expand_])
            return np.ascontiguousarray(np.hstack([X[:, keep], dummies])), list(self.onehot_cat_)
        raise ValueError(f"Unknown view {view!r}")


def geometric_mean(prob_list) -> np.ndarray:
    """Merge per-view probabilities: clip, renormalise, mean of logs, exp, renormalise (float64)."""
    log_sum = None
    for probas in prob_list:
        p = np.clip(np.asarray(probas, dtype=np.float64), _PROB_EPS, 1.0)
        log_p = np.log(p / p.sum(axis=1, keepdims=True))
        log_sum = log_p if log_sum is None else log_sum + log_p
    combined = np.exp(log_sum / len(prob_list))
    return combined / combined.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# prior matching
# ---------------------------------------------------------------------------
def match_to_prior(p: np.ndarray, prior: np.ndarray, max_iter: int = 5000, tol: float = 1e-13):
    """Multiplicative fixed point: ``q ~ w * p`` (rows renormalised) with ``mean(q) == prior``.

    Returns ``(q, info)``; ``info["converged"]`` is False when ``max_iter`` ran out.
    """
    p = np.asarray(p, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    w = np.ones(p.shape[1])
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        q = p * w
        q = q / q.sum(axis=1, keepdims=True)
        m = q.mean(axis=0)
        if np.max(np.abs(m - prior)) < tol:
            converged = True
            break
        w = w * prior / np.maximum(m, 1e-300)
    q = p * w
    q = q / q.sum(axis=1, keepdims=True)
    info = {
        "weights": w.tolist(),
        "n_iter": int(n_iter),
        "converged": bool(converged),
        "mean_before": (p / p.sum(axis=1, keepdims=True)).mean(axis=0).tolist(),
        "mean_after": q.mean(axis=0).tolist(),
    }
    return q, info


def target_dz(m: np.ndarray, pi: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Project ``m`` onto the box ``[pi - delta, pi + delta]`` and spread the simplex gap.

    The gap ``1 - sum(t)`` is redistributed over the classes that still have room, in proportion
    to ``m``, until ``sum(t) == 1``. Raises instead of returning a non-finite or non-simplex target.
    """
    t = np.clip(m, pi - delta, pi + delta)
    for _ in range(100):
        gap = 1 - t.sum()
        if abs(gap) < 1e-15:
            break
        free = (t < pi + delta - 1e-15) if gap > 0 else (t > pi - delta + 1e-15)
        t[free] += gap * (m[free] / m[free].sum())
        t = np.clip(t, pi - delta, pi + delta)
    if not np.all(np.isfinite(t)):
        raise ValueError("target_dz produced a non-finite target (the free classes carry zero mean probability).")
    if abs(float(t.sum()) - 1.0) > 1e-12 or float(np.max(np.abs(t - np.clip(t, pi - delta, pi + delta)))) > 1e-12:
        raise ValueError("target_dz redistribution did not close onto the simplex.")
    return t


def match_deadzone_inv_n(p: np.ndarray, prior: np.ndarray, max_iter: int = 5000, tol: float = 1e-13):
    """Dead-zone prior matching with ``delta = 1 / n_test``; see the module docstring.

    A mean prediction inside the zone gives target == mean, the weights stay exactly 1 and the
    output is the row-renormalised input.
    """
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    m = p.mean(axis=0)
    prior = np.asarray(prior, dtype=np.float64)
    delta = np.full(p.shape[1], 1.0 / p.shape[0])
    t = target_dz(m, prior, delta)
    q, info = match_to_prior(p, t, max_iter=max_iter, tol=tol)
    binding = (m < prior - delta) | (m > prior + delta)
    info.update({"delta": float(delta[0]), "target": t.tolist(), "binding": binding.tolist(), "noop": not bool(binding.any())})
    return q, info
