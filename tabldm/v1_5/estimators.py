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
"""scikit-learn estimators for the v1.5 model line.

``TabLDMv15Classifier`` and ``TabLDMv15Regressor`` load a v1.5 checkpoint and run
in-context prediction through ``sdm``'s Kumo inference harness. ``fit`` does not train: it
subsamples the context, builds the context table and records the key/value cache.

Differences from the v1 estimators, all forced by the model line:

* ``model_path`` is required. v1.5 weights are local files and are not downloaded.
* The inference recipe is chosen with ``recipe_mode`` (``"official"`` or ``"matched"``, see
  :data:`tabldm.v1_5.model.config.RECIPES`). Any knob the recipe pins can be overridden by
  passing it explicitly.
* ``fit(X, y)`` takes a DataFrame or an array that may hold numbers, NaN, ``inf``, strings,
  bool, datetime and numeric strings; ``preprocess="auto"`` (default) types the columns and
  encodes them, see :mod:`tabldm.v1_5.preprocess`. ``cat_indices`` (positions, or names for a
  DataFrame) force columns to categorical. Categorical columns enter the model's categorical
  stype with the ``official`` recipe and as ordinal numbers with ``matched`` (whose training never
  saw the categorical path). With ``low_cardinality="infer"`` numerical columns with 2 to 3
  distinct train values are typed categorical too. Missing numbers stay NaN (the model handles
  them); unseen categories become missing; classification labels can be any sortable values and
  ``classes_`` holds them. ``preprocess="off"`` keeps the old contract: a numeric array, with
  ``cat_indices`` holding 0-based integer codes (a negative code is missing).
* Inference is single process, so ``n_jobs``, ``kv_cache`` and ``offload_mode`` do not exist
  here. ``fit`` and ``predict`` run under ``torch.autocast`` with ``amp_dtype="auto"``, which is
  bfloat16 on a CUDA device that supports it and float32 otherwise. Pass ``None`` for float32
  or ``"float16"`` (it can overflow in attention). Outputs are always returned as float32.
* ``memory_mode`` guards against running out of device memory, see :mod:`tabldm.v1_5.memory`:
  ``"off"`` changes nothing; ``"retry"`` halves the ``predict`` batch and, in ``fit``, retries
  with smaller ``estimator_batch_size`` and chunk size, neither of which changes the result;
  ``"on_oom"`` (default) tries the data exactly as given and, only after a real CUDA OOM,
  walks the same ladder as ``"auto"`` (the lossless steps first, then rows and columns);
  ``"auto"`` also plans the context against the free device memory before the first fit: if
  the estimate is over budget it subsamples rows (stratified) and drops columns without
  waiting for an OOM. Whatever was reduced is recorded in ``memory_report_`` and raised as a
  warning. ``kv_cache_on_device=True`` keeps the key/value cache on the device from the first
  ``fit`` instead of offloading it to pinned host memory: it trades device memory for skipping
  the host copy, and a real OOM still sends the cache back to the host first.

* ``enhance`` (classifier only; the regressor ignores it, so the option is harmless there)
  switches on inference-time enhancement, with a
  different method for two classes (``enhance_binary``) and for more (``enhance_multiclass``);
  see :mod:`tabldm.v1_5.enhance`. The default multiclass method runs the model on three input
  views (original, quantile-normalised, one-hot) and merges them by a geometric mean, then
  applies dead-zone prior matching. It costs one ``fit`` + ``predict`` per view, and ``fit``
  only stores the context (the views are fitted in ``predict_proba``).

Regression: the recipe's target ``Standardize`` is fitted and inverted inside the model, so
``y`` can be passed raw, and normalising it first does not conflict with it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from tabldm.v1_5 import memory as mem
from tabldm.v1_5.enhance import (
    DEFAULT_VIEWS,
    ViewBuilder,
    geometric_mean,
    match_deadzone_inv_n,
    match_to_prior,
    validate_enhance_options,
)
from tabldm.v1_5.model.config import RECIPES
from tabldm.v1_5.preprocess import (
    TabularPreprocessor,
    _to_frame,
    clean_regression_target,
    encode_classification_target,
)

_PREPROCESS_MODES = ("auto", "off")
_MEMORY_MODES = ("off", "retry", "on_oom", "auto")
_MIN_PREDICT_BATCH = 64
_DEFAULT_CHUNK_FRACTION = 0.05
_RECIPE_KEYS = ("n_estimators", "feature_cap", "max_context_rows", "low_cardinality", "feat_shuffle_method")


class _TabLDMv15Base(BaseEstimator):
    _task: str = "classification"  # set by the subclasses

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        recipe_mode: str = "official",
        n_estimators: Optional[int] = None,
        feature_cap: Optional[int] = None,
        max_context_rows: Optional[int] = -1,
        low_cardinality: Optional[str] = None,
        feat_shuffle_method: Optional[str] = None,
        cat_indices: Optional[Sequence[int]] = None,
        size: str = "large",
        outlier_threshold: float = 4.0,
        flip_sign: bool = False,
        batch_size: int = 4096,
        estimator_batch_size: int = 1,
        device=None,
        amp_dtype: Optional[str] = "auto",
        memory_mode: str = "on_oom",
        max_oom_retries: int = 10,
        min_context_rows: int = 10240,
        chunk_memory_fraction: Optional[float] = None,
        kv_cache_dtype: Optional[str] = None,
        kv_cache_on_device: bool = False,
        preprocess: str = "off",
        enhance: bool = True,
        enhance_binary: str = "none",
        enhance_multiclass: str = "multiview_deadzone",
        enhance_views: Sequence[str] = DEFAULT_VIEWS,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.model_path = model_path
        self.recipe_mode = recipe_mode
        self.n_estimators = n_estimators
        self.feature_cap = feature_cap
        self.max_context_rows = max_context_rows
        self.low_cardinality = low_cardinality
        self.feat_shuffle_method = feat_shuffle_method
        self.cat_indices = cat_indices
        self.size = size
        self.outlier_threshold = outlier_threshold
        self.flip_sign = flip_sign
        self.batch_size = batch_size
        self.estimator_batch_size = estimator_batch_size
        self.device = device
        self.amp_dtype = amp_dtype
        self.memory_mode = memory_mode
        self.max_oom_retries = max_oom_retries
        self.min_context_rows = min_context_rows
        self.chunk_memory_fraction = chunk_memory_fraction
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_cache_on_device = kv_cache_on_device
        self.preprocess = preprocess
        self.enhance = enhance
        self.enhance_binary = enhance_binary
        self.enhance_multiclass = enhance_multiclass
        self.enhance_views = enhance_views
        self.random_state = random_state
        self.verbose = verbose

    # ---- resolution of the recipe and the device ----
    def _resolved(self) -> dict:
        """The recipe preset with every explicitly passed knob applied on top.

        ``max_context_rows`` uses ``-1`` for "take it from the recipe", because ``None`` is
        already a value (the whole training split).
        """
        if self.recipe_mode not in RECIPES:
            raise ValueError(f"Unknown recipe_mode {self.recipe_mode!r}. Available: {sorted(RECIPES)}.")
        resolved = dict(RECIPES[self.recipe_mode])
        for key in _RECIPE_KEYS:
            value = getattr(self, key)
            if key == "max_context_rows":
                if value != -1:
                    resolved[key] = value or None  # 0 and None both mean the full context
            elif value is not None:
                resolved[key] = value
        return resolved

    def _resolve_device(self):
        import torch

        if isinstance(self.device, torch.device):
            return self.device
        if self.device in (None, "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _autocast(self, device):
        """``torch.autocast`` context for ``amp_dtype``; a no-op when it resolves to float32."""
        import contextlib

        import torch

        dtype = mem.resolve_amp_dtype(self.amp_dtype, device)
        if dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype)

    def _build_model(self, device, resolved: dict) -> None:
        from tabldm.v1_5.model.wrapper import KumoTabularLocal

        shuffle = resolved["feat_shuffle_method"]
        self.model_ = KumoTabularLocal(
            task=self._task,
            size=self.size,
            device=device,
            model_path=self.model_path,
            recipe_mode=resolved["recipe_mode"],
            recipe_params=dict(
                outlier_threshold=self.outlier_threshold,
                feat_shuffle_method=shuffle if shuffle in ("random", "latin") else "none",
                flip_sign=self.flip_sign,
                max_columns=int(resolved["feature_cap"]),
            ),
        )

    # ---- stype handling (parity with sdm's TALENT adapter) ----
    def _resolve_cat_columns(self, X: np.ndarray, low_cardinality: str, col_index=None) -> list[int]:
        """Column indices of ``X`` that enter as categorical stype.

        ``cat_indices``, plus with ``low_cardinality="infer"`` the numerical columns holding 2
        to 3 distinct train values. The matched recipe keeps the inference off: the GraphSCM prior
        trains all-numerical tables, so the categorical cell path is untrained and must not be
        activated.
        """
        cat_columns = {int(i) for i in self.cat_indices_}
        if col_index is not None:  # ``X`` holds only these original columns
            cat_columns = {new for new, old in enumerate(col_index) if int(old) in cat_columns}
        if low_cardinality == "infer":
            import pandas as pd

            from tabldm.v1_5._vendor.sdm import Stype, infer_stypes

            rest = [i for i in range(X.shape[1]) if i not in cat_columns]
            if rest:
                frame = pd.DataFrame(X[:, rest]).rename(columns=str)
                stypes = infer_stypes(frame)
                cat_columns.update(c for c in rest if stypes.get(str(c)) == Stype.categorical)
        elif low_cardinality != "off":
            raise ValueError(f"Unknown low_cardinality: {low_cardinality!r}")
        return sorted(cat_columns)

    def _to_table(self, X: np.ndarray, cat_columns: Sequence[int], device):
        """Build the mixed-stype input table for the sdm recipe.

        Numerical columns stay float (the recipe standardizes them). Categorical columns carry
        integer codes, which the official recipe maps through ``AlignCategories`` so the model's
        categorical cell path handles them; a code outside the fitted vocabulary becomes missing.
        """
        import torch
        from tabldm.v1_5._vendor.sdm import CategoricalTensor, Stype, TableTensor

        cat_set = set(cat_columns)
        num_columns = [i for i in range(X.shape[1]) if i not in cat_set]
        columns: dict = {}
        blocks: dict = {}
        if num_columns:
            columns[Stype.numerical] = [f"num_{i}" for i in num_columns]
            blocks["numerical"] = torch.from_numpy(
                np.ascontiguousarray(X[:, num_columns], dtype=np.float32)
            ).to(device)
        if cat_columns:
            codes = torch.from_numpy(np.rint(X[:, list(cat_columns)]).astype(np.int64)).to(device)
            columns[Stype.categorical] = [f"cat_{i}" for i in cat_columns]
            blocks["categorical"] = CategoricalTensor.from_tensor(codes)
        if not columns:
            raise ValueError("Input table has no columns")
        return TableTensor(columns=columns, **blocks)

    # ---- memory planning ----
    def _preflight(self, state: dict, dims, elem: int, n_members: int, cap_cols: int, device,
                   *, plan: bool = True) -> dict:
        """Compare the estimated peak of ``fit`` with the free memory; in ``auto`` mode shrink
        ``state`` (rows first, then columns) until it fits. Returns the estimate.

        ``plan=False`` only estimates, for ``memory_report_``: it measures no budget and changes
        nothing, so the first fit sees exactly the data it was given.
        """
        kv_elem = 1 if self.kv_cache_dtype == "fp8_per_head" else elem

        def budgets() -> tuple:
            gpu_free = mem.gpu_free_bytes(device)
            host_free = mem.host_available_bytes()
            return (
                None if gpu_free is None else int(gpu_free * mem.GPU_BUDGET_FRACTION),
                None if host_free is None else int(host_free * mem.HOST_BUDGET_FRACTION),
            )

        def estimate(rows: int, cols: int, on_device: Optional[bool] = None) -> dict:
            return mem.estimate_fit(
                rows, min(cols, cap_cols), dims, elem_bytes=elem, n_members=n_members,
                estimator_batch_size=state["est_bs"], kv_elem_bytes=kv_elem,
                cache_on_device=state["cache_on_device"] if on_device is None else on_device,
            )

        def over(est: dict) -> bool:
            return (gpu_budget is not None and est["gpu_bytes"] > gpu_budget) or (
                host_budget is not None and est["host_bytes"] > host_budget
            )

        est = estimate(state["rows"], state["cols"])
        if not plan:
            return est
        gpu_budget, host_budget = budgets()
        if over(est):
            # Blocks cached by earlier fits in this process count as used but can be reused:
            # give them back and measure again before cutting any data.
            mem.release_memory()
            gpu_budget, host_budget = budgets()
        state["gpu_budget"], state["host_budget"] = gpu_budget, host_budget
        if over(est):
            # Lossless first: with the host memory short and the device roomy, keep the key/value
            # cache on the device. Same result, no rows dropped.
            if n_members > 1 and not over(estimate(state["rows"], state["cols"], True)):
                state["cache_on_device"] = True
                est = estimate(state["rows"], state["cols"])
            elif self.memory_mode == "auto":
                effective = min(state["cols"], cap_cols)
                plans = [
                    (
                        mem.plan_context(
                            state["rows"], effective, dims, elem_bytes=elem, n_members=n_members,
                            estimator_batch_size=state["est_bs"], gpu_budget=gpu_budget,
                            host_budget=host_budget, min_rows=int(self.min_context_rows),
                            kv_elem_bytes=kv_elem, cache_on_device=on_device,
                        ),
                        on_device,
                    )
                    for on_device in ((False, True) if n_members > 1 else (False,))
                ]
                (rows, cols), on_device = max(plans, key=lambda plan: plan[0])  # most rows; host on a tie
                state["rows"], state["cache_on_device"] = rows, on_device
                if cols < effective:
                    state["cols"] = cols
                est = estimate(state["rows"], state["cols"])
                if host_budget is not None and est["host_bytes"] > host_budget:
                    raise mem.TabLDMOutOfMemoryError(
                        f"The key/value cache needs about {est['host_bytes'] / 2**30:.1f} GiB of host memory "
                        f"({n_members} members), above the {host_budget / 2**30:.1f} GiB available, even at "
                        f"{state['rows']} context rows. Lower n_estimators or pass kv_cache_dtype='fp8_per_head'."
                    )
            else:
                warnings.warn(
                    f"Estimated fit memory ({est['gpu_bytes'] / 2**30:.1f} GiB device, "
                    f"{est['host_bytes'] / 2**30:.1f} GiB host) exceeds the budget; trying anyway "
                    f"because memory_mode={self.memory_mode!r} does not reduce the data.",
                    RuntimeWarning,
                    stacklevel=3,
                )
        return est

    def _degrade_step(self, state: dict) -> Optional[str]:
        """Apply the next smaller ``fit`` setting to ``state``; ``None`` when none is left.

        Lossless steps first (they do not change the prediction), then, in ``auto`` and
        ``on_oom`` mode, the lossy ones. ``retry`` stops before the lossy ones.
        """
        if state["cache_on_device"]:  # the device itself ran out: the cache goes back to the host
            state["cache_on_device"] = False
            return "kv_cache=host"
        if state["est_bs"] != 1:
            state["est_bs"] = 1
            return "estimator_batch_size=1"
        fraction = state["chunk_fraction"] or _DEFAULT_CHUNK_FRACTION
        if fraction > _DEFAULT_CHUNK_FRACTION / 4 + 1e-9:
            state["chunk_fraction"] = fraction / 2
            return f"chunk_memory_fraction={state['chunk_fraction']:g}"
        if self.memory_mode not in ("auto", "on_oom"):
            return None
        min_rows = min(int(self.min_context_rows), state["rows"])
        if state["rows"] > min_rows:
            state["rows"] = max(min_rows, int(state["rows"] * 0.8))
            return f"context_rows={state['rows']}"
        min_cols = min(32, state["cols"])
        if state["cols"] > min_cols:
            state["cols"] = max(min_cols, int(state["cols"] * 0.75))
            return f"columns={state['cols']}"
        return None

    # ---- sklearn protocol ----
    # ---- input preprocessing ----
    def _prepare(self, X, y):
        """Preprocess a train table: ``(numeric X, encoded y)``. Sets ``prep_`` and the cat indices."""
        if self.preprocess not in _PREPROCESS_MODES:
            raise ValueError(f"Unknown preprocess {self.preprocess!r}. Use one of {_PREPROCESS_MODES}.")
        self.prep_ = None
        self.label_classes_ = None
        if self.preprocess == "off":
            self.cat_indices_ = [int(i) for i in (self.cat_indices or [])]
            self.onehot_indices_ = list(self.cat_indices_)
            X = np.asarray(X)
            self._n_features_raw_ = X.shape[1] if X.ndim == 2 else None
            return X, np.asarray(y)
        frame = _to_frame(X)
        n_rows = len(frame)
        if self._task == "classification":
            y_enc, classes, valid = encode_classification_target(y)
            self.label_classes_ = classes
        else:
            y_enc, valid = clean_regression_target(y)
        if len(valid) != n_rows:
            raise ValueError(f"X and y have different lengths: {n_rows} != {len(valid)}.")
        if not valid.all():
            frame = frame.iloc[np.flatnonzero(valid)]
        as_numeric = self.recipe_mode == "matched"
        prep = TabularPreprocessor(self.cat_indices, "numeric" if as_numeric else "stype")
        Xn = prep.fit_transform(frame)
        self.prep_ = prep
        self.cat_indices_ = list(prep.cat_out_)
        self.onehot_indices_ = list(prep.categorical_out_)
        self._n_features_raw_ = len(prep.columns_in_)
        return Xn, y_enc

    def _transform_X(self, X) -> np.ndarray:
        if getattr(self, "prep_", None) is not None:
            return self.prep_.transform(X)
        return np.asarray(X)

    def _finalize(self) -> None:
        """After a fit: sklearn attributes in the caller's terms (original columns, original labels)."""
        if self._n_features_raw_ is not None:
            self.n_features_in_ = self._n_features_raw_
        if self._task == "classification" and self.label_classes_ is not None:
            self.classes_ = self.label_classes_[np.asarray(self._model_classes_, dtype=np.int64)]

    def fit(self, X, y):
        X, y = self._prepare(X, y)
        self._fit_core(X, y)
        self._finalize()
        return self

    def _fit_core(self, X, y):
        import torch

        if not self.model_path:
            raise ValueError("model_path is required: v1.5 checkpoints are local files and are not downloaded.")
        if self.memory_mode not in _MEMORY_MODES:
            raise ValueError(f"Unknown memory_mode {self.memory_mode!r}. Use one of {_MEMORY_MODES}.")
        if self.kv_cache_dtype not in (None, "fp8_per_head"):
            raise ValueError(f"Unknown kv_cache_dtype {self.kv_cache_dtype!r}. Use None or 'fp8_per_head'.")
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}.")
        if len(X) != len(y):
            raise ValueError(f"X and y have different lengths: {len(X)} != {len(y)}.")
        if self._task == "regression":
            # The core never edits the data: a non-finite target would corrupt the target
            # Standardize. preprocess="auto" drops such rows (with a warning) before this point.
            y = np.asarray(y, dtype=np.float64)
            if not np.isfinite(y).all():
                raise ValueError(
                    f"y has {int((~np.isfinite(y)).sum())} non-finite value(s) (NaN or inf). "
                    "Remove them, or use preprocess='auto' to drop those rows."
                )
        resolved = self._resolved()
        self.n_features_in_ = X.shape[1]
        device = self._resolve_device()
        classification = self._task == "classification"
        if self.memory_mode != "off" and device.type == "cuda":
            mem.configure_allocator()
            # Blocks that earlier fits in this process left in the allocators are still counted as
            # used by the cgroup: return them before the budget is measured.
            mem.release_memory()
        rows_in = X.shape[0]

        # Subsample the context when the recipe caps it; None keeps the whole training split.
        cap = resolved["max_context_rows"]
        if cap and X.shape[0] > cap:
            if classification:  # stratified, so a rare class is not dropped by the cut
                keep = mem.stratified_subsample(y, int(cap), classification=True, seed=self.random_state)
            else:
                keep = np.random.RandomState(self.random_state).choice(X.shape[0], size=int(cap), replace=False)
            X, y = X[keep], y[keep]
        y = y.astype(np.int64) if classification else np.ascontiguousarray(y, dtype=np.float32)

        # The model is built first: its config sizes the memory estimate.
        self._build_model(device, resolved)
        amp = mem.resolve_amp_dtype(self.amp_dtype, device)
        n_members = int(resolved["n_estimators"])
        cap_cols = int(resolved["feature_cap"])
        state = {
            "rows": X.shape[0], "cols": X.shape[1], "est_bs": self.estimator_batch_size,
            "chunk_fraction": self.chunk_memory_fraction, "steps": [],
            "cache_on_device": bool(self.kv_cache_on_device),
        }
        estimate = None
        if self.memory_mode == "auto":
            dims = mem.ModelDims.from_config(self.model_.memory_config)
            estimate = self._preflight(state, dims, mem.element_bytes(amp), n_members, cap_cols, device)
        elif self.memory_mode == "on_oom":
            # No planning: the estimate is only recorded, so the fit sees the data as given and
            # any reduction happens after a real OOM (see ``_degrade_step``).
            dims = mem.ModelDims.from_config(self.model_.memory_config)
            estimate = self._preflight(
                state, dims, mem.element_bytes(amp), n_members, cap_cols, device, plan=False
            )
        rows_planned, cols_planned = state["rows"], state["cols"]
        column_order = np.random.RandomState(self.random_state + 1).permutation(X.shape[1])

        def attempt() -> None:
            Xa, ya = X, y
            if state["rows"] < len(Xa):
                keep = mem.stratified_subsample(
                    ya, state["rows"], classification=classification, seed=self.random_state
                )
                Xa, ya = Xa[keep], ya[keep]
            col_index = None
            if state["cols"] < X.shape[1]:
                col_index = np.sort(column_order[: state["cols"]])
                Xa = Xa[:, col_index]
            self.col_index_ = col_index
            self.cat_columns_ = self._resolve_cat_columns(Xa, resolved["low_cardinality"], col_index)
            if self.verbose:
                print(
                    f"[tabldm v1.5] {Xa.shape[0]} context rows x {Xa.shape[1]} columns; "
                    f"categorical stype: {len(self.cat_columns_)} column(s)",
                    flush=True,
                )
            x_table = self._to_table(Xa, self.cat_columns_, device)
            if classification:
                self.classes_ = self._model_classes_ = np.unique(ya)
            y_tensor = torch.from_numpy(ya.reshape(-1, 1)).to(device)  # classification: categorical
            # Deterministic per-seed ensembling (column permutations, ECOC codebook). The generator
            # must live on the data device: sdm draws with device=<tensor device>, and torch rejects
            # a generator on another one.
            generator = torch.Generator(device=device).manual_seed(self.random_state)
            extra = {} if self.kv_cache_dtype is None else {"kv_cache_dtype": self.kv_cache_dtype}
            if state["cache_on_device"]:
                extra["offload_cache"] = False
            with self._autocast(device), mem.chunk_fraction(state["chunk_fraction"]):
                self.model_.fit(
                    x=x_table,
                    y=y_tensor,
                    num_estimators=n_members,
                    estimator_batch_size=state["est_bs"],
                    generator=generator,
                    **extra,
                )
            state["rows_used"], state["cols_used"] = Xa.shape

        if self.memory_mode == "off":
            attempt()
        else:
            def degrade(_attempt: int) -> Optional[str]:
                step = self._degrade_step(state)
                if step is not None:
                    state["steps"].append(step)
                    warnings.warn(f"Out of device memory in fit; retrying with {step}.", RuntimeWarning, stacklevel=2)
                return step

            mem.run_with_oom_retry(
                attempt,
                degrade,
                max_retries=int(self.max_oom_retries),
                cleanup=lambda: (self.model_.clear(), mem.release_memory()),
                what="fit",
            )
        self.memory_report_ = {
            "memory_mode": self.memory_mode,
            "amp_dtype": None if amp is None else str(amp).removeprefix("torch."),
            "rows_in": rows_in,
            "rows_used": state["rows_used"],
            "columns_in": self.n_features_in_,
            "columns_used": state["cols_used"],
            "n_estimators": n_members,
            "estimator_batch_size": state["est_bs"],
            "chunk_memory_fraction": state["chunk_fraction"],
            "kv_cache_on_device": state["cache_on_device"],
            "preflight_reduced": (rows_planned, cols_planned) != (X.shape[0], self.n_features_in_),
            "retry_steps": list(state["steps"]),
            "estimate_gpu_bytes": None if estimate is None else estimate["gpu_bytes"],
            "estimate_host_bytes": None if estimate is None else estimate["host_bytes"],
            "gpu_budget_bytes": state.get("gpu_budget"),
            "host_budget_bytes": state.get("host_budget"),
        }
        reduced = (rows_planned, cols_planned) != (X.shape[0], self.n_features_in_) or any(
            step.startswith(("context_rows", "columns")) for step in state["steps"]
        )
        if reduced:
            warnings.warn(
                f"Memory limits reduced the context from {X.shape[0]} rows x {self.n_features_in_} columns "
                f"to {state['rows_used']} x {state['cols_used']}; see memory_report_.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def _predict_table(self, X) -> np.ndarray:
        from tabldm.v1_5._vendor.sdm import Stype, TableTensor

        if not hasattr(self, "model_"):
            raise RuntimeError("This estimator is not fitted yet; call fit first.")
        X = self._transform_X(X)
        if getattr(self, "col_index_", None) is not None:
            X = X[:, self.col_index_]
        device = self._resolve_device()
        n_rows = X.shape[0]
        batch = max(1, int(self.batch_size))
        result: Optional[np.ndarray] = None  # written in place: no concatenate of the chunks
        start = 0
        retries = 0
        with mem.chunk_fraction(self.memory_report_.get("chunk_memory_fraction")):
            while start < n_rows:
                chunk = X[start : start + batch]
                oom = False
                try:
                    with self._autocast(device):
                        out = self.model_.predict(self._to_table(chunk, self.cat_columns_, device))
                    tensor = out.numerical if hasattr(out, "numerical") else out
                    if self._task == "classification" and isinstance(out, TableTensor):
                        # sdm aligns ensemble members by name and keeps the first member's shuffled class
                        # order. Restore the sklearn contract before dropping the column metadata.
                        columns = list(out.columns[Stype.numerical])
                        expected = [str(value) for value in self._model_classes_]
                        if len(columns) != len(expected) or set(columns) != set(expected):
                            raise ValueError(f"Output columns {columns} do not match classes_ {expected}")
                        if columns != expected:
                            tensor = tensor[..., [columns.index(name) for name in expected]]
                    values = tensor.detach().float().cpu().numpy()
                except BaseException as error:  # noqa: BLE001 - re-raised unless it is a CUDA OOM
                    if self.memory_mode == "off" or not mem.is_oom(error):
                        raise
                    oom = True
                if not oom:
                    if result is None:
                        result = np.empty((n_rows, *values.shape[1:]), dtype=np.float32)
                    result[start : start + len(chunk)] = values
                    start += len(chunk)
                    continue
                # Retry outside the except block, so the traceback no longer holds the tensors.
                mem.release_memory()
                if batch <= _MIN_PREDICT_BATCH or retries >= int(self.max_oom_retries):
                    raise mem.TabLDMOutOfMemoryError(
                        f"predict ran out of device memory at batch_size={batch}. Lower batch_size, "
                        "or fit with fewer context rows or members."
                    )
                batch = max(_MIN_PREDICT_BATCH, batch // 2)
                retries += 1
                warnings.warn(f"Out of device memory in predict; retrying with batch_size={batch}.", RuntimeWarning, stacklevel=2)
        if result is None:  # no rows
            width = len(self._model_classes_) if self._task == "classification" else 0
            return np.empty((0, width), dtype=np.float32)
        return result  # [N, K] or [N, Q]

    def clear(self) -> None:
        """Drop the KV cache and the model, to return the memory before garbage collection."""
        model = getattr(self, "model_", None)
        if model is not None:
            model.clear()
            del self.model_
        if self.memory_mode != "off":
            mem.release_memory()  # the pinned key/value blocks go back to the system, not the pool


class TabLDMv15Classifier(ClassifierMixin, _TabLDMv15Base):
    """v1.5 classifier. See the module docstring and :class:`_TabLDMv15Base` parameters.

    Enhancement parameters (all inactive unless ``enhance=True``):

    ``enhance_binary``
        Method for two classes: ``"none"`` (plain model; the only one so far).
    ``enhance_multiclass``
        Method for three or more classes: ``"multiview"`` (geometric mean over the views),
        ``"multiview_prior"`` (plus matching the mean prediction to the train class frequencies)
        or ``"multiview_deadzone"`` (default; the matching is capped at ``1 / n_test``).
    ``enhance_views``
        Views for the multiclass methods, a subset of ``("v0", "v2", "v9")``.

    With the matching methods ``predict_proba`` is transductive, see :mod:`tabldm.v1_5.enhance`.
    """

    _task = "classification"

    def _enhance_method(self, n_classes: int) -> Optional[str]:
        """The enhancement method for ``n_classes``; ``None`` for the plain model."""
        self._enhance_views_ = validate_enhance_options(self.enhance_binary, self.enhance_multiclass, self.enhance_views)
        if not self.enhance:
            return None
        if n_classes <= 2:
            return None if self.enhance_binary == "none" else self.enhance_binary
        return self.enhance_multiclass

    def fit(self, X, y):
        self._views_ = None
        X, y = self._prepare(X, y)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)  # the only label pass of the enhanced path
        self._enhance_method_ = method = self._enhance_method(len(classes))
        if method is None:
            self._fit_core(X, y)
            self._finalize()
            return self
        if not self.model_path:
            raise ValueError("model_path is required: v1.5 checkpoints are local files and are not downloaded.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}.")
        if len(X) != len(y):
            raise ValueError(f"X and y have different lengths: {len(X)} != {len(y)}.")
        resolved = self._resolved()
        self.n_features_in_ = X.shape[1]
        self.classes_ = self._model_classes_ = classes
        self.prior_ = counts / counts.sum()  # train class frequencies, classes_ order
        # Columns typed categorical by the model are resolved once on the original table and kept
        # fixed, so a view changes the values of the other columns only, never the typing.
        merged_cat = self._resolve_cat_columns(X, resolved["low_cardinality"])
        self._views_ = ViewBuilder(
            self._enhance_views_, self.cat_indices_, merged_cat, self.random_state, onehot_columns=self.onehot_indices_
        ).fit(X)
        self._X_context_, self._y_context_ = X, y
        self.view_memory_reports_ = {}
        self._finalize()
        return self

    def _view_estimator(self, view: str, cat_columns) -> "TabLDMv15Classifier":
        params = self.get_params()
        # The typing was resolved once on the original table (``cat_columns`` is final for every
        # view): the member never infers it again.
        params.update(enhance=False, preprocess="off", cat_indices=list(cat_columns), low_cardinality="off")
        return TabLDMv15Classifier(**params)

    def _predict_proba_enhanced(self, X) -> np.ndarray:
        X = np.asarray(self._transform_X(X), dtype=np.float64)
        if len(X) == 0:  # nothing to predict (and prior matching needs n_test > 0)
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        probas = []
        for view in self._views_.views:
            x_train, cat = self._views_.transform(view, self._X_context_)
            x_test, _ = self._views_.transform(view, X)
            estimator = self._view_estimator(view, cat)
            try:
                estimator.fit(x_train, self._y_context_)
                p = estimator.predict_proba(x_test)
                if p.shape[1] != len(self.classes_) or not np.array_equal(estimator.classes_, self._model_classes_):
                    raise RuntimeError(
                        f"View {view!r} saw classes {estimator.classes_.tolist()}, expected {self._model_classes_.tolist()}; "
                        "a memory-mode context reduction dropped a class."
                    )
                self.view_memory_reports_[view] = estimator.memory_report_
            finally:
                estimator.clear()
                mem.release_memory()
            probas.append(np.asarray(p, dtype=np.float64))
            del x_train, x_test
        merged = probas[0] if len(probas) == 1 else geometric_mean(probas)
        self.deploy_agg_ = merged  # the merged probabilities before prior matching
        method = self._enhance_method_
        if method == "multiview":
            result = merged
        else:
            if method == "multiview_prior":
                result, info = match_to_prior(merged, self.prior_)
            else:
                result, info = match_deadzone_inv_n(merged, self.prior_)
            info["n_test"] = len(merged)
            self.prior_match_info_ = info
            if not info["converged"]:
                warnings.warn("Prior matching did not converge; see prior_match_info_.", RuntimeWarning, stacklevel=3)
            if self.verbose:
                print(f"[tabldm v1.5] prior match: iters={info['n_iter']} weights={np.round(info['weights'], 4).tolist()}", flush=True)
        return result.astype(np.float32)

    def predict_proba(self, X):
        """Class probabilities, ``(n_samples, n_classes)``, column ``j`` is ``classes_[j]``."""
        if getattr(self, "_views_", None) is not None:
            return self._predict_proba_enhanced(X)
        return self._predict_table(X).astype(np.float32)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def clear(self) -> None:
        """Drop the model and, with enhancement, the stored context."""
        super().clear()
        for name in ("_X_context_", "_y_context_"):
            if hasattr(self, name):
                delattr(self, name)
        self._views_ = None


class TabLDMv15Regressor(RegressorMixin, _TabLDMv15Base):
    """v1.5 regressor. Predicts from the 999 output quantiles.

    ``enhance`` is a classifier-only option; the regressor ignores it.
    """

    _task = "regression"

    def predict(self, X, output_type: str = "mean"):
        """``"mean"`` or ``"median"`` over the predicted quantiles, in the target's own scale."""
        quantiles = self._predict_table(X)  # [N, Q]
        if output_type == "mean":
            return quantiles.mean(axis=1).astype(np.float32)
        if output_type == "median":
            return np.median(quantiles, axis=1).astype(np.float32)
        raise ValueError(f"Unknown output_type: {output_type!r}")
