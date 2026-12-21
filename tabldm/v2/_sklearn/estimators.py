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


"""scikit-learn estimators for the v2 model line.

``TabLDMv2Classifier`` and ``TabLDMv2Regressor`` load a v2 checkpoint and run
in-context prediction through the v2 in-context inference harness. ``fit`` does not train: it
subsamples the context, builds the context table and records the key/value cache.

Differences from the v1 estimators, all forced by the model line:

* ``model_path`` is optional. v2 weights are loaded from the local file when it exists;
  otherwise the default v2 checkpoint is downloaded from the Hugging Face Hub (or from the
  local cache when already cached).
* The inference recipe is chosen with ``recipe_mode`` (``"official"`` or ``"matched"``, see
  :data:`tabldm.v2._model.config.RECIPES`). Any knob the recipe pins can be overridden by
  passing it explicitly.
* ``fit(X, y)`` takes a DataFrame or an array that may hold numbers, NaN, ``inf``, strings,
  bool, datetime and numeric strings; ``preprocess="auto"`` (default) types the columns and
  encodes them, see :mod:`tabldm.v2._sklearn.encoding`. ``cat_indices`` (positions, or names for a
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
* ``memory_mode`` guards against running out of device memory, see :mod:`tabldm.v2._sklearn.memory`:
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

* ``enhance`` switches on inference-time enhancement; see
  :mod:`tabldm.v2._sklearn.enhance`. The default, ``"binary,multiclass"``, runs the binary arm
  on two-class data and the multiclass arm on three-or-more-class data; the regression arm is off
  by default and runs when ``"regression"`` is named (or with ``True``/``"all"``). It takes
  ``True``/``False`` or any combination of the arm names ``"binary"``, ``"multiclass"`` and
  ``"regression"`` (``"binary,regression"``, a sequence, ...); an arm only runs where it applies,
  so one setting covers a mixed evaluation. The
  classifier picks its method by the number of classes: ``multiclass`` for three or more (three
  views merged by a geometric mean, then dead-zone prior matching) and ``binary`` for two
  (``conf_reuse``: two rounds with the confident query rows injected as pseudo-labelled context,
  then a logit blend). Multiclass views are fitted inside ``fit`` (one model per view);
  ``predict_proba`` only reuses the fitted view models and applies the transductive matching.
  The regressor uses ``regression`` instead: a target-side identity/power round robin, plus the
  optional tail clip of the power members' quantile grids. ``enhance_options`` overrides the
  methods and their knobs. The defaults live in
  :class:`tabldm.v2._sklearn.enhance.EnhanceConfig` only.

* ``cat_random`` gives every ensemble member its own random permutation of the categorical codes
  (see :mod:`tabldm.v2._sklearn.cat_random`), and switches the target shuffle to
  ``ShuffleCategories(method="random")``. Columns are the explicit ``cat_indices``, or, without
  them, every column with 2 to 9 observed values. ``cat_random_all_categorical`` takes every
  categorical-stype column instead; ``cat_random_by_idx`` takes only ``cat_indices``. Setting
  either mode flag on its own also enables ``cat_random``. The three flags are explicit overrides
  that apply to every task; without them the resolved enhancement arm decides, and the binary arm
  turns on ``auto`` by default (multiclass and regression stay off). The processors are
  fitted on the context, so it composes with ``enhance``: the second ``conf_reuse`` round reuses
  the same permutations.

Regression: the recipe's target ``Standardize`` is fitted and inverted inside the model, so
``y`` can be passed raw, and normalising it first does not conflict with it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import asdict
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from tabldm.v2._sklearn import memory as mem
from tabldm.v2._sklearn.enhance import (
    EnhanceConfig,
    ViewBuilder,
    frozen_recipe,
    geometric_mean,
    match_deadzone_inv_n,
    match_to_prior,
    select_conf_reuse_rows,
    softmax_logits,
)
from tabldm.v2._model.config import RECIPES
from tabldm.v2._sklearn.calibration import (
    calibrate_predictions,
    previous_year_reference,
    target_stats,
    to_calendar_day,
    validate_calibrate_mode,
)
from tabldm.v2._sklearn.encoding import (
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


class _TabLDMv2Base(BaseEstimator):
    _task: str = "classification"  # set by the subclasses
    #: Set by the classifier's conf_reuse path: ``_fit_core`` then keeps the rows it fitted on.
    _record_context_: bool = False
    #: Set by ``fit``: the enhancement resolved for this task (see ``EnhanceConfig``); ``None``
    #: leaves the model plain. ``_new_model`` and the predictor read only this.
    _enhance_: Optional[object] = None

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
        preprocess: str = "auto",
        enhance: bool | str = "binary,multiclass",
        enhance_options: Optional[dict] = None,
        cat_random: bool = False,
        cat_random_all_categorical: bool = False,
        cat_random_by_idx: bool = False,
        random_state: int = 42,
        verbose: bool = False,
        calibrate: str = "season_align_gated",
        calibrate_min_skew: float = 1.0,
        calibrate_min_train: int = 100_000,
        calibrate_min_signed_bias_std: float = 0.5,
        calibrate_min_predict_rows: int = 1_000,
    ):
        self.model_path = model_path
        self.recipe_mode = recipe_mode
        self.n_estimators = n_estimators
        self.feature_cap = feature_cap
        self.max_context_rows = max_context_rows
        self.low_cardinality = low_cardinality
        self.feat_shuffle_method = feat_shuffle_method
        self.cat_indices = cat_indices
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
        self.enhance_options = enhance_options
        self.cat_random = cat_random
        self.cat_random_all_categorical = cat_random_all_categorical
        self.cat_random_by_idx = cat_random_by_idx
        self.random_state = random_state
        self.verbose = verbose
        self.calibrate = calibrate
        self.calibrate_min_skew = calibrate_min_skew
        self.calibrate_min_train = calibrate_min_train
        self.calibrate_min_signed_bias_std = calibrate_min_signed_bias_std
        self.calibrate_min_predict_rows = calibrate_min_predict_rows
        validate_calibrate_mode(calibrate)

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

    def _enhance_config(self) -> EnhanceConfig:
        """``enhance`` + ``enhance_options`` validated into one config; defaults live in it."""
        return EnhanceConfig.from_params(self.enhance, self.enhance_options)

    def _select_enhancement(self, config: EnhanceConfig):
        """The enhancement this task runs; ``None`` leaves the model plain.

        Overridden by the regressor. The classifier resolves in its own ``fit``: its arm depends on
        the number of classes, which is only known once the labels are prepared.
        """
        return None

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

    def _new_model(self, device, resolved: dict):
        """A fresh model for this recipe; the caller owns it (``fit`` assigns it to ``model_``)."""
        from tabldm.v2._model.wrapper import TabLDMModel

        shuffle = resolved["feat_shuffle_method"]
        official = {}
        regression = self._enhance_ if self._task == "regression" else None
        if regression is not None:
            if resolved["recipe_mode"] != "official":
                raise ValueError(
                    f"enhance regression {regression.method!r} needs recipe_mode='official': the "
                    "matched recipe has no target power transform."
                )
            official["target_power_round_robin"] = True
            if regression.tail_clip:
                official["tail_clip"] = tuple(self._tail_clip_bounds_)
        return TabLDMModel(
            task=self._task,
            device=device,
            model_path=self.model_path,
            recipe_mode=resolved["recipe_mode"],
            recipe_params=dict(
                outlier_threshold=self.outlier_threshold,
                feat_shuffle_method=shuffle if shuffle in ("random", "latin") else "none",
                flip_sign=self.flip_sign,
                max_columns=int(resolved["feature_cap"]),
            ),
            official_recipe_params=official,
        )

    def _build_model(self, device, resolved: dict) -> None:
        self.model_ = self._new_model(device, resolved)

    def _cat_random_mode(self) -> str:
        """The effective cat-random mode: explicit flags first, then the resolved enhancement arm.

        The binary arm carries ``auto`` by default, so a plain classifier gets it on two-class
        data only; multiclass and regression leave it off.
        The three estimator flags stay as explicit overrides and apply to every task.
        """
        if self.cat_random_by_idx and self.cat_random_all_categorical:
            raise ValueError("cat_random_by_idx and cat_random_all_categorical cannot both be enabled.")
        if self.cat_random_by_idx:
            return "by_idx"
        if self.cat_random_all_categorical:
            return "all_categorical"
        if self.cat_random:
            return "auto"
        return getattr(getattr(self, "_enhance_", None), "cat_random", "off") or "off"

    def _cat_random_recipe(self, col_index):
        """The configured recipe with per-member random categorical codes, or ``None`` when off.

        The mode comes from :meth:`_cat_random_mode`: any explicit estimator flag wins, otherwise
        the resolved enhancement arm decides (binary: ``auto`` by default; multiclass
        and regression: ``off``). The processor goes first in the feature pipeline, so it sees
        ``num_<i>``/``cat_<i>`` as :meth:`_to_table` built them and before any column selection.
        The target shuffle is switched to ``"random"`` too, so feature and target orderings move
        independently per member. See :mod:`tabldm.v2._sklearn.cat_random`.
        """
        mode = self._cat_random_mode()
        if mode == "off":
            return None

        from tabldm.v2._model.preprocess_categorical import ShuffleCategories
        from tabldm.v2._sklearn.cat_random import RandomCategoryCodes

        recipe = self.model_.default_recipe()
        recipe.prepend_features(
            RandomCategoryCodes(
                # Only columns the caller asked to treat as categorical are matched by position;
                # without them the processor falls back to its own cardinality rule.
                columns=self.cat_indices_ if self.cat_indices else None,
                selected=None if col_index is None else [int(i) for i in col_index],
                mode=mode,
                random_state=self.random_state,
            )
        )
        for processor in recipe.target.modules():
            if isinstance(processor, ShuffleCategories):
                processor.method = "random"
        return recipe

    # ---- stype handling (parity with the TALENT benchmark adapter) ----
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

            from tabldm.v2._model import Stype, infer_stypes

            rest = [i for i in range(X.shape[1]) if i not in cat_columns]
            if rest:
                frame = pd.DataFrame(X[:, rest]).rename(columns=str)
                stypes = infer_stypes(frame)
                cat_columns.update(c for c in rest if stypes.get(str(c)) == Stype.categorical)
        elif low_cardinality != "off":
            raise ValueError(f"Unknown low_cardinality: {low_cardinality!r}")
        return sorted(cat_columns)

    def _to_table(self, X: np.ndarray, cat_columns: Sequence[int], device):
        """Build the mixed-stype input table for the default recipe.

        Numerical columns stay float (the recipe standardizes them). Categorical columns carry
        integer codes, which the official recipe maps through ``AlignCategories`` so the model's
        categorical cell path handles them; a code outside the fitted vocabulary becomes missing.
        """
        import torch
        from tabldm.v2._model import CategoricalTensor, Stype, TableTensor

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
            state["rows"] = max(min_rows, int(state["rows"] * 0.7))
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

    def fit(self, X, y, dates=None):
        X, y = self._prepare(X, y)
        self.enhance_config_ = self._enhance_config()
        self._enhance_ = self._select_enhancement(self.enhance_config_)
        self._fit_core(X, y)
        self._record_calibration_state(X, y, dates=dates)
        self._finalize()
        return self

    def _record_calibration_state(self, X, y, dates=None) -> None:
        """Hook for regression calibration state; the classifier needs none."""
        return None

    def _fit_core(self, X, y):
        import torch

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

        # Tail-clip bounds: fixed 0.1% / 99.9% quantiles of the context target of this fit, in the
        # target's own scale, never tuned. They are read once, before the model is built, because
        # the recipe carries them into the regression output pipeline.
        self._tail_clip_bounds_ = None
        self.regression_enhancement_ = None
        regression = self._enhance_ if not classification else None
        if regression is not None:
            bounds = None
            if regression.tail_clip:
                low, high = np.quantile(np.asarray(y, dtype=np.float64), [0.001, 0.999])
                bounds = (float(low), float(high))
            self._tail_clip_bounds_ = bounds
            self.regression_enhancement_ = {
                "method": regression.method,
                "target_power_round_robin": True,
                "tail_clip": bounds,
            }

        # The model is built first: its config sizes the memory estimate.
        self._build_model(device, resolved)
        if self.model_path is None:
            self.model_path = str(self.model_.model_path)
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
            if self._record_context_:
                # The row set actually entering the key/value cache, which the second conf_reuse
                # round extends. Copies: the caller's arrays are theirs.
                self._context_used_ = (np.array(Xa, copy=True), np.array(ya, copy=True))
            if self.verbose:
                print(
                    f"[tabldm v2] {Xa.shape[0]} context rows x {Xa.shape[1]} columns; "
                    f"categorical stype: {len(self.cat_columns_)} column(s)",
                    flush=True,
                )
            x_table = self._to_table(Xa, self.cat_columns_, device)
            recipe = self._cat_random_recipe(col_index)
            if classification:
                self.classes_ = self._model_classes_ = np.unique(ya)
            y_tensor = torch.from_numpy(ya.reshape(-1, 1)).to(device)  # classification: categorical
            # Deterministic per-seed ensembling (column permutations, ECOC codebook). The generator
            # must live on the data device: the model draws with device=<tensor device>, and torch rejects
            # a generator on another one.
            generator = torch.Generator(device=device).manual_seed(self.random_state)
            extra = {} if self.kv_cache_dtype is None else {"kv_cache_dtype": self.kv_cache_dtype}
            if state["cache_on_device"]:
                extra["offload_cache"] = False
            with self._autocast(device), mem.chunk_fraction(state["chunk_fraction"]):
                self.model_.fit(
                    x=x_table,
                    y=y_tensor,
                    recipe=recipe,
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

    def _output_values(self, out) -> np.ndarray:
        """Model output as a float32 array with ``classes_`` order; ``[N, K]`` or ``[E, N, K]``."""
        from tabldm.v2._model import Stype, TableTensor

        tensor = out.numerical if hasattr(out, "numerical") else out
        if self._task == "classification" and isinstance(out, TableTensor):
            # the model aligns ensemble members by name and keeps the first member's shuffled class
            # order. Restore the sklearn contract before dropping the column metadata.
            columns = list(out.columns[Stype.numerical])
            expected = [str(value) for value in self._model_classes_]
            if len(columns) != len(expected) or set(columns) != set(expected):
                raise ValueError(f"Output columns {columns} do not match classes_ {expected}")
            if columns != expected:
                tensor = tensor[..., [columns.index(name) for name in expected]]
        return tensor.detach().float().cpu().numpy()

    def _member_output(self, members: bool):
        """With ``members=True``, temporarily replace ``recipe.output`` by ``Identity`` so that
        ``model.predict`` returns the raw per-member logits ``[E, N, K]`` (as the reference does)."""
        import contextlib

        from tabldm.v2._model.preprocess_common import Identity

        if not members:
            return contextlib.nullcontext()
        recipe = self.model_._cache["recipe_execution"].recipe

        @contextlib.contextmanager
        def swap():
            original = recipe.output
            recipe.output = Identity()
            try:
                yield
            finally:
                recipe.output = original

        return swap()

    def _prepared(self, X) -> np.ndarray:
        """Raw input -> the matrix the model reads: one ``TabularPreprocessor`` pass plus the
        column selection fitted during ``fit``.

        ``prep_`` only transforms at predict time; running it on its own output re-maps the already
        encoded category codes through the raw-value mapping and turns them into missing (``-1``).
        Every inference path must therefore enter the model through this method once.
        """
        X = self._transform_X(X)
        if getattr(self, "col_index_", None) is not None:
            X = X[:, self.col_index_]
        return X

    def _predict_table(self, X, *, members: bool = False) -> np.ndarray:
        """Predictions for raw ``X``: ``[N, K]`` (or ``[N, Q]``), or ``[N, E, K]`` with ``members=True``."""
        return self._predict_ready(self._prepared(X), members=members)

    def _predict_ready(self, X, *, members: bool = False) -> np.ndarray:
        """Predictions for a matrix already passed through :meth:`_prepared`."""
        if not hasattr(self, "model_"):
            raise RuntimeError("This estimator is not fitted yet; call fit first.")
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
                    with self._member_output(members), self._autocast(device):
                        out = self.model_.predict(self._to_table(chunk, self.cat_columns_, device))
                    values = self._output_values(out)
                    if members:
                        if values.ndim != 3:
                            raise RuntimeError(f"Expected member logits [E, N, K], got shape {values.shape}.")
                        values = values.transpose(1, 0, 2)  # [N, E, K]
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
            return np.empty((0, 0, width) if members else (0, width), dtype=np.float32)
        return result  # [N, K], [N, Q] or [N, E, K]

    def clear(self) -> None:
        """Drop the KV cache and the model, to return the memory before garbage collection."""
        model = getattr(self, "model_", None)
        if model is not None:
            model.clear()
            del self.model_
        if self.memory_mode != "off":
            mem.release_memory()  # the pinned key/value blocks go back to the system, not the pool


class TabLDMv2Classifier(ClassifierMixin, _TabLDMv2Base):
    """v2 classifier. See the module docstring and :class:`_TabLDMv2Base` parameters.

    Enhancement is configured with ``enhance`` and ``enhance_options`` (default
    ``"binary,multiclass"``). ``enhance`` names the arms to run; ``"binary"`` covers two-class
    problems and ``"multiclass"`` three-or-more-class ones, and an arm that does not fit the data's
    class count is inert. So ``enhance="binary"`` on a three-class problem, or ``"multiclass"`` on a
    two-class one, leaves the model plain, and a ``"regression"`` arm is simply skipped here.

    ``enhance_options`` keys (defaults in :class:`tabldm.v2._sklearn.enhance.EnhanceConfig`):

    ``binary``
        Method for two classes: ``"conf_reuse"`` (two rounds, pseudo-context injection and a logit
        blend). Its knobs go under ``"conf_reuse"``: ``high_threshold`` (0.85), ``low_threshold``
        (0.60), ``blend`` (0.4), ``max_inject`` (0.5 of the query rows), ``min_samples`` (50) and
        ``gate`` (32768 context rows; at or above it the second round is skipped).
    ``multiclass``
        Method for three or more classes: ``"multiview"`` (geometric mean over the views),
        ``"multiview_prior"`` (plus matching the mean prediction to the train class frequencies)
        or ``"multiview_deadzone"`` (the matching is capped at ``1 / n_test``).
    ``views``
        Views for the multiclass methods, a subset of ``("v0", "v2", "v9")``.

    With the matching methods and with ``conf_reuse`` ``predict_proba`` is transductive, see
    :mod:`tabldm.v2._sklearn.enhance`. The binary method needs at least two ensemble members
    (``n_estimators``); with one it falls back to the plain model.
    """

    _task = "classification"

    def _clear_view_estimators(self) -> None:
        """Clear and forget the fitted multiclass view estimators (best effort)."""
        estimators = getattr(self, "_view_estimators_", None)
        if estimators:
            for estimator in estimators.values():
                try:
                    estimator.clear()
                except Exception:
                    pass
        self._view_estimators_ = {}

    def fit(self, X, y):
        self._clear_view_estimators()
        self._views_ = None
        self._context_used_ = None
        X, y = self._prepare(X, y)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)  # the only label pass of the enhanced path
        self.enhance_config_ = self._enhance_config()
        self._enhance_ = enhancement = self.enhance_config_.for_classifier(len(classes))
        if enhancement is None:
            self._fit_core(X, y)
            self._finalize()
            return self
        if enhancement.method == "conf_reuse":
            # Two-round inference on the model itself (no views): fit the context as usual, but
            # keep the rows that entered the key/value cache, because the second round extends them.
            self._record_context_ = True
            try:
                self._fit_core(X, y)
            finally:
                self._record_context_ = False
            if self._context_used_ is None:  # defensive: the context is recorded inside ``_fit_core``
                raise RuntimeError("conf_reuse did not record the fitted context; call fit again.")
            self._finalize()
            return self
        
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
            enhancement.views, self.cat_indices_, merged_cat, self.random_state, onehot_columns=self.onehot_indices_
        ).fit(X)
        self.view_memory_reports_ = {}
        estimators = {}
        try:
            # Fit one estimator per view here, in ``fit``: ``predict_proba`` must only reuse the
            # fitted models (and never refit them per call).
            for view in self._views_.views:
                x_train, cat = self._views_.transform(view, X)
                estimator = self._view_estimator(cat)
                try:
                    estimator.fit(x_train, y)
                    if not np.array_equal(estimator.classes_, self._model_classes_):
                        raise RuntimeError(
                            f"View {view!r} saw classes {estimator.classes_.tolist()}, expected "
                            f"{self._model_classes_.tolist()}; a memory-mode context reduction dropped a class."
                        )
                except BaseException:
                    estimator.clear()
                    raise
                estimators[view] = estimator
                self.view_memory_reports_[view] = estimator.memory_report_
                # v2's ``model_path`` is optional: remember the resolved checkpoint so the other
                # views load the same local copy instead of resolving it again.
                if self.model_path is None and estimator.model_path is not None:
                    self.model_path = estimator.model_path
                del x_train
        except BaseException:
            for estimator in estimators.values():
                try:
                    estimator.clear()
                except Exception:
                    pass
            self._view_estimators_ = {}
            self._views_ = None
            raise
        self._view_estimators_ = estimators
        self._finalize()
        return self

    def _view_estimator(self, cat_columns) -> "TabLDMv2Classifier":
        """A clone for one view: plain model, no enhancement (the views are the enhancement)."""
        params = self.get_params()
        # The typing was resolved once on the original table (``cat_columns`` is final for every
        # view): the member never infers it again.
        params.update(
            enhance=False, enhance_options=None, preprocess="off", cat_indices=list(cat_columns), low_cardinality="off"
        )
        return TabLDMv2Classifier(**params)

    def _predict_proba_enhanced(self, X) -> np.ndarray:
        X = np.asarray(self._transform_X(X), dtype=np.float64)
        if len(X) == 0:  # nothing to predict (and prior matching needs n_test > 0)
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        estimators = getattr(self, "_view_estimators_", None)
        if self._views_ is None or not estimators:
            raise RuntimeError("This estimator has no fitted view models; call fit first.")
        probas = []
        for view in self._views_.views:
            estimator = estimators.get(view)
            if estimator is None or not hasattr(estimator, "model_"):
                raise RuntimeError(f"View {view!r} was not fitted; call fit first.")
            x_test, _ = self._views_.transform(view, X)
            p = estimator.predict_proba(x_test)
            if p.shape[1] != len(self.classes_) or not np.array_equal(estimator.classes_, self._model_classes_):
                raise RuntimeError(
                    f"View {view!r} saw classes {estimator.classes_.tolist()}, expected {self._model_classes_.tolist()}; "
                    "a memory-mode context reduction dropped a class."
                )
            probas.append(np.asarray(p, dtype=np.float64))
            del x_test
        merged = probas[0] if len(probas) == 1 else geometric_mean(probas)
        self.deploy_agg_ = merged  # the merged probabilities before prior matching
        method = self._enhance_.method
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
                print(f"[tabldm v2] prior match: iters={info['n_iter']} weights={np.round(info['weights'], 4).tolist()}", flush=True)
        return result.astype(np.float32)

    def _conf_reuse_round_two(self, X_high, X_low, pseudo_classes: np.ndarray, num_members: int) -> np.ndarray:
        """Re-infer ``X_low`` with ``X_high`` injected into the context as pseudo-labelled rows.

        The preprocessing stays the one fitted on the original context (``frozen_recipe``), the
        pseudo labels are per member (each member keeps its own high-confidence prediction), and
        the same checkpoint weights are reused. Returns per-member logits ``[n_low, E, K]``.
        """
        import torch

        from tabldm.v2._model import EnsembleTable, TableTensor

        device = self._resolve_device()
        recipe = self.model_._cache["recipe_execution"].recipe
        context_X, context_y = self._context_used_
        labels = np.concatenate(
            [
                np.broadcast_to(context_y.reshape(-1, 1), (len(context_y), num_members)),
                pseudo_classes,
            ],
            axis=0,
        )
        x_aug = np.concatenate([context_X, X_high], axis=0)
        # One label column per member, member-major (the ensemble layout of the target table).
        per_member = np.ascontiguousarray(labels.T)[..., None]
        targets = TableTensor.from_tensor(torch.as_tensor(per_member, device=device))
        target_members = EnsembleTable(
            groups=(targets,), locations=tuple((0, member) for member in range(num_members))
        )
        model = self._new_model(device, self._resolved())
        try:
            # ``_autocast`` must wrap the fit too: the key/value cache is stored in the dtype the
            # context runs under, and a float32 cache rejects bfloat16 queries in ``predict``.
            # Same pairing as the main ``_fit_core`` path.
            with self._autocast(device), mem.chunk_fraction(self.memory_report_.get("chunk_memory_fraction")):
                model.fit(
                    x=self._to_table(x_aug, self.cat_columns_, device),
                    y=target_members,
                    recipe=frozen_recipe(recipe),
                    num_estimators=num_members,
                    estimator_batch_size=self.estimator_batch_size,
                    # Same seed as the first round: the same column permutations, only the context grew.
                    generator=torch.Generator(device=device).manual_seed(self.random_state),
                )
                batch = max(1, int(self.batch_size))
                outs = []
                for start in range(0, len(X_low), batch):
                    chunk = X_low[start : start + batch]
                    # Same autocast scope as the fit above: no second nested context needed.
                    out = model.predict(self._to_table(chunk, self.cat_columns_, device))
                    outs.append(self._output_values(out).transpose(1, 0, 2))  # [E, n, K] -> [n, E, K]
            return np.concatenate(outs, axis=0)
        finally:
            model.clear()
            del model
            mem.release_memory()

    def _predict_proba_conf_reuse(self, X) -> np.ndarray:
        """Two-round binary inference; see :mod:`tabldm.v2._sklearn.enhance`."""
        if len(X) == 0:  # nothing to predict
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        # Round one: hand the raw table to ``_predict_table``, which runs the one preprocessing
        # pass. Preprocessing the query here and letting ``_predict_table`` preprocess it again
        # would re-map the already encoded category codes and turn them into missing (``-1``).
        logits = self._predict_table(X, members=True)  # [N, E, K]
        if logits.ndim != 3:
            raise RuntimeError(f"conf_reuse needs per-member logits [N, E, K], got shape {logits.shape}.")
        if logits.shape[1] < 2:  # nothing to inject into
            self.conf_reuse_info_ = {"status": "skipped", "reason": "single_member"}
            return softmax_logits(logits.reshape(len(X), -1)).astype(np.float32)
        options = self._enhance_.conf_reuse
        num_members = logits.shape[1]
        probabilities = softmax_logits(logits)  # [N, E, K]
        confidence = probabilities.max(axis=-1).mean(axis=-1)  # [N]
        result = softmax_logits(logits.mean(axis=1))  # [N, K], round one
        high, low, reason = select_conf_reuse_rows(confidence, len(self._context_used_[1]), options)
        info = {
            "status": "skipped" if reason else "completed",
            "reason": reason,
            "settings": asdict(options),
            "context_rows": int(len(self._context_used_[1])),
            "query_rows": int(len(X)),
            "injected_rows": int(len(high)),
            "reinferred_rows": int(len(low)),
            "n_members": int(num_members),
            "mean_probability_change": 0.0,
        }
        if reason is None:
            # Round two reuses the same raw query through one preprocessing pass, column selection
            # included: the stored context was selected too, so the injected rows line up with it.
            features = np.asarray(self._prepared(X), dtype=np.float64)
            second = self._conf_reuse_round_two(
                features[high], features[low], self._model_classes_[logits[high].argmax(axis=-1)], num_members
            )
            blended = options.blend * second + (1 - options.blend) * logits[low]
            result[low] = softmax_logits(blended.mean(axis=1))
            info["mean_probability_change"] = float(
                np.abs(result[low] - probabilities[low].mean(axis=1)).mean()
            )
            if self.verbose:
                print(
                    f"[tabldm v2] conf_reuse: injected={len(high)} reinferred={len(low)} "
                    f"context={info['context_rows']}+{len(high)}",
                    flush=True,
                )
        elif self.verbose:
            print(f"[tabldm v2] conf_reuse: skipped ({reason})", flush=True)
        self.conf_reuse_info_ = info
        return result.astype(np.float32)

    def predict_proba(self, X):
        """Class probabilities, ``(n_samples, n_classes)``, column ``j`` is ``classes_[j]``."""
        enhancement = getattr(self, "_enhance_", None)
        if enhancement is not None and enhancement.method == "conf_reuse":
            return self._predict_proba_conf_reuse(X)
        if getattr(self, "_views_", None) is not None:
            return self._predict_proba_enhanced(X)
        return self._predict_table(X).astype(np.float32)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def clear(self) -> None:
        """Drop the model and, with enhancement, the fitted view models and stored context."""
        self._clear_view_estimators()
        super().clear()
        for name in ("_X_context_", "_y_context_", "_context_used_"):
            if hasattr(self, name):
                delattr(self, name)
        self._views_ = None


class TabLDMv2Regressor(RegressorMixin, _TabLDMv2Base):
    """v2 regressor. Predicts from the 999 output quantiles.

    ``enhance`` (off by default: pass ``enhance=True`` or ``"regression"``) runs the regression
    arm: ``enhance_options["regression"]``
    (default ``"target_power_tail"``, official recipe only) routes half of the ensemble members
    through a Yeo-Johnson power transform of the target, fitted on the context target alone;
    ``enhance_options["tail_clip"]`` (default ``True``) clamps the quantile grids those members
    produce to the 0.1%-99.9% quantiles of the context target, after the target transforms are
    inverted and before the members are averaged. ``enhance=False`` runs the plain recipe.
    ``enhance="binary"``/``"multiclass"`` only name classifier arms, so the regressor skips them;
    drop ``"regression"`` from ``enhance`` to run the plain recipe from a shared setting.
    """

    _task = "regression"

    def _select_enhancement(self, config: EnhanceConfig):
        return config.for_regression()

    def _record_calibration_state(self, X, y, dates=None) -> None:
        """Store the training target statistics and calendar dates used by the calibration."""
        validate_calibrate_mode(self.calibrate)
        y_arr = np.asarray(y, dtype=np.float64)
        y_arr = y_arr[np.isfinite(y_arr)]
        self._calib_y_train_ = y_arr
        self._calib_stats_ = target_stats(y_arr)
        self._calib_train_dates_ = None
        self._calib_time_pos_ = []
        if self.calibrate == "off":
            return
        if dates is not None:
            d = pd.Series(dates).reset_index(drop=True)
            if len(d) == len(y):
                self._calib_train_dates_ = to_calendar_day(d)
        elif getattr(self, "prep_", None) is not None and getattr(self.prep_, "time_out_", None):
            time_pos = list(self.prep_.time_out_)
            self._calib_train_dates_ = to_calendar_day(np.asarray(X, dtype=np.float64)[:, time_pos[0]])
            col_index = getattr(self, "col_index_", None)
            if col_index is None:
                self._calib_time_pos_ = time_pos
            else:
                col_index = np.asarray(col_index, dtype=np.int64)
                self._calib_time_pos_ = [
                    int(np.flatnonzero(col_index == t)[0]) for t in time_pos if t in col_index
                ]

    def predict(self, X, output_type: str = "mean", dates=None):
        """``"mean"`` or ``"median"`` over the predicted quantiles, in the target's own scale.

        With ``calibrate`` other than ``"off"`` the mean prediction on the whole passed table is
        shifted to the training target mean (or the previous-year calendar-window mean for the
        ``season_align`` modes) when the gated bias check passes; see
        :mod:`tabldm.v2._sklearn.calibration`.
        """
        Xp = self._prepared(X)
        quantiles = self._predict_ready(Xp)  # [N, Q]
        if output_type == "mean":
            pred = quantiles.mean(axis=1)
        elif output_type == "median":
            pred = np.median(quantiles, axis=1)
        else:
            raise ValueError(f"Unknown output_type: {output_type!r}")
        if self.calibrate != "off" and output_type == "mean" and hasattr(self, "_calib_stats_"):
            pred, info = self._calibrate_predictions(pred, Xp, dates=dates)
            if info.get("applied") and self.verbose:
                print(
                    f"[tabldm-calib] n_train={info['n_train']} skew={info['y_train_skew']:.3f} "
                    f"signed_bias_std={info['signed_bias_std']:.3f} shift={info['shift']:.3f} "
                    f"ref={info['reference_kind']}",
                    flush=True,
                )
        return pred.astype(np.float32)

    def _calibrate_predictions(self, pred, Xp, *, dates=None):
        reference_mean = None
        reference_kind = "train_mean"
        if self.calibrate.startswith("season_align") and self._calib_train_dates_ is not None:
            test_dates = None
            if dates is not None:
                test_dates = to_calendar_day(pd.Series(dates).reset_index(drop=True))
            elif self._calib_time_pos_:
                test_dates = to_calendar_day(np.asarray(Xp, dtype=np.float64)[:, self._calib_time_pos_[0]])
            if test_dates is not None and len(test_dates) == len(pred):
                ref = previous_year_reference(self._calib_y_train_, self._calib_train_dates_, test_dates)
                reference_mean = float(ref["mean"])
                reference_kind = str(ref["kind"])
        return calibrate_predictions(
            pred,
            self._calib_stats_,
            mode=self.calibrate,
            reference_mean=reference_mean,
            reference_kind=reference_kind,
            min_skew=self.calibrate_min_skew,
            min_train=self.calibrate_min_train,
            min_signed_bias_std=self.calibrate_min_signed_bias_std,
            min_predict_rows=self.calibrate_min_predict_rows,
        )
