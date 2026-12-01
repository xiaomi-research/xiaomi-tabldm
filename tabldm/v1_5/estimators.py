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
* ``fit(X, y)`` takes a numeric array. Columns listed in ``cat_indices`` hold 0-based integer
  codes and enter as the categorical stype; with ``low_cardinality="infer"`` numerical columns
  with 2 to 3 distinct train values are typed categorical too.
* Inference is single process, so ``n_jobs``, ``kv_cache`` and ``offload_mode`` do not exist
  here. It runs in float32 unless ``amp_dtype="bfloat16"`` or ``"float16"`` is passed, which
  wraps ``fit`` and ``predict`` in ``torch.autocast`` (bfloat16 is the safer choice; float16
  can overflow in attention). Outputs are always returned as float32.

Regression: the recipe's target ``Standardize`` is fitted and inverted inside the model, so
``y`` can be passed raw, and normalising it first does not conflict with it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from tabldm.v1_5.model.config import RECIPES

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
        amp_dtype: Optional[str] = None,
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
        """``torch.autocast`` context for ``amp_dtype``; a no-op for float32 (the default)."""
        import contextlib

        import torch

        names = {None: None, "float32": None, "fp32": None,
                 "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
                 "float16": torch.float16, "fp16": torch.float16}
        if self.amp_dtype not in names:
            raise ValueError(f"Unknown amp_dtype {self.amp_dtype!r}. Use None, 'bfloat16' or 'float16'.")
        dtype = names[self.amp_dtype]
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
    def _resolve_cat_columns(self, X: np.ndarray, low_cardinality: str) -> list[int]:
        """Column indices of ``X`` that enter as categorical stype.

        ``cat_indices``, plus with ``low_cardinality="infer"`` the numerical columns holding 2
        to 3 distinct train values. The matched recipe keeps the inference off: the GraphSCM prior
        trains all-numerical tables, so the categorical cell path is untrained and must not be
        activated.
        """
        cat_columns = {int(i) for i in (self.cat_indices or [])}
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

    # ---- sklearn protocol ----
    def fit(self, X, y):
        import torch

        if not self.model_path:
            raise ValueError("model_path is required: v1.5 checkpoints are local files and are not downloaded.")
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}.")
        if len(X) != len(y):
            raise ValueError(f"X and y have different lengths: {len(X)} != {len(y)}.")
        resolved = self._resolved()
        self.n_features_in_ = X.shape[1]
        device = self._resolve_device()

        # Subsample the context when the recipe caps it; None keeps the whole training split.
        cap = resolved["max_context_rows"]
        if cap and X.shape[0] > cap:
            rng = np.random.RandomState(self.random_state)
            keep = rng.choice(X.shape[0], size=int(cap), replace=False)
            X, y = X[keep], y[keep]

        self.cat_columns_ = self._resolve_cat_columns(X, resolved["low_cardinality"])
        if self.verbose:
            print(
                f"[tabldm v1.5] {X.shape[0]} context rows x {X.shape[1]} columns; "
                f"categorical stype: {len(self.cat_columns_)} column(s)",
                flush=True,
            )
        x_table = self._to_table(X, self.cat_columns_, device)

        if self._task == "classification":
            y = y.astype(np.int64)
            self.classes_ = np.unique(y)
            y_tensor = torch.from_numpy(y.reshape(-1, 1)).to(device)  # categorical
        else:
            y_tensor = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32).reshape(-1, 1)).to(device)

        self._build_model(device, resolved)
        # Deterministic per-seed ensembling (column permutations, ECOC codebook). The generator
        # must live on the data device: sdm draws with device=<tensor device>, and torch rejects
        # a generator on another one.
        generator = torch.Generator(device=device).manual_seed(self.random_state)
        with self._autocast(device):
            self.model_.fit(
                x=x_table,
                y=y_tensor,
                num_estimators=int(resolved["n_estimators"]),
                estimator_batch_size=self.estimator_batch_size,
                generator=generator,
            )
        return self

    def _predict_table(self, X) -> np.ndarray:
        from tabldm.v1_5._vendor.sdm import Stype, TableTensor

        if not hasattr(self, "model_"):
            raise RuntimeError("This estimator is not fitted yet; call fit first.")
        X = np.asarray(X)
        device = self._resolve_device()
        outputs = []
        for start in range(0, X.shape[0], self.batch_size):
            chunk = X[start : start + self.batch_size]
            with self._autocast(device):
                out = self.model_.predict(self._to_table(chunk, self.cat_columns_, device))
            tensor = out.numerical if hasattr(out, "numerical") else out
            if self._task == "classification" and isinstance(out, TableTensor):
                # sdm aligns ensemble members by name and keeps the first member's shuffled class
                # order. Restore the sklearn contract before dropping the column metadata.
                columns = list(out.columns[Stype.numerical])
                expected = [str(value) for value in self.classes_]
                if len(columns) != len(expected) or set(columns) != set(expected):
                    raise ValueError(f"Output columns {columns} do not match classes_ {expected}")
                if columns != expected:
                    tensor = tensor[..., [columns.index(name) for name in expected]]
            outputs.append(tensor.detach().float().cpu().numpy())
        return np.concatenate(outputs, axis=0)  # [N, K] or [N, Q]

    def clear(self) -> None:
        """Drop the KV cache and the model, to return the memory before garbage collection."""
        model = getattr(self, "model_", None)
        if model is not None:
            model.clear()
            del self.model_


class TabLDMv15Classifier(ClassifierMixin, _TabLDMv15Base):
    """v1.5 classifier. See the module docstring and :class:`_TabLDMv15Base` parameters."""

    _task = "classification"

    def predict_proba(self, X):
        """Class probabilities, ``(n_samples, n_classes)``, column ``j`` is ``classes_[j]``."""
        return self._predict_table(X).astype(np.float32)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TabLDMv15Regressor(RegressorMixin, _TabLDMv15Base):
    """v1.5 regressor. Predicts from the 999 output quantiles."""

    _task = "regression"

    def predict(self, X, output_type: str = "mean"):
        """``"mean"`` or ``"median"`` over the predicted quantiles, in the target's own scale."""
        quantiles = self._predict_table(X)  # [N, Q]
        if output_type == "mean":
            return quantiles.mean(axis=1).astype(np.float32)
        if output_type == "median":
            return np.median(quantiles, axis=1).astype(np.float32)
        raise ValueError(f"Unknown output_type: {output_type!r}")
