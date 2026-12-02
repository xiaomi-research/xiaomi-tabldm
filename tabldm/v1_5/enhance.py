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
"""Optional inference-time enhancement for the v1.5 classifier (numpy / scikit-learn only).

The enhancement is chosen by the number of classes; the two cases use different methods.

Multiclass (``enhance_multiclass``)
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

Binary (``enhance_binary``)
    Currently only ``"none"``: the plain model is used. A monotone post-processing such as prior
    matching cannot change the AUC of a two-class problem, and the multi-view merge has not been
    validated there. The option is the extension point for a binary-specific method.

Prior matching is *transductive*: it uses the mean prediction over everything passed to one
``predict_proba`` call (never test labels). Call it on the whole test table at once. With
``n_test`` small, or a test table whose class mix really differs from the training one, leave it
off (``enhance_multiclass="multiview"``).
"""

from __future__ import annotations

import numpy as np

VIEW_NAMES = ("v0", "v2", "v9")
DEFAULT_VIEWS = VIEW_NAMES
BINARY_METHODS = ("none",)
MULTICLASS_METHODS = ("multiview", "multiview_prior", "multiview_deadzone")

_PROB_EPS = 1e-12
_ONEHOT_MIN_LEVELS = 3
_ONEHOT_MAX_LEVELS = 10


def validate_enhance_options(enhance_binary, enhance_multiclass, enhance_views) -> tuple:
    """Check the enhancement options and return ``enhance_views`` as a tuple."""
    if enhance_binary not in BINARY_METHODS:
        raise ValueError(f"Unknown enhance_binary {enhance_binary!r}. Use one of {BINARY_METHODS}.")
    if enhance_multiclass not in MULTICLASS_METHODS:
        raise ValueError(f"Unknown enhance_multiclass {enhance_multiclass!r}. Use one of {MULTICLASS_METHODS}.")
    views = tuple(enhance_views)
    unknown = [v for v in views if v not in VIEW_NAMES]
    if unknown or not views:
        raise ValueError(f"enhance_views must be a non-empty subset of {VIEW_NAMES}, got {views}.")
    if len(set(views)) != len(views):
        raise ValueError(f"Duplicate enhance_views: {views}.")
    return views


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
            return X, list(self.cat_indices)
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
