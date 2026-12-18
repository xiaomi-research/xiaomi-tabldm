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

"""Input preprocessing for the v2 estimators.

Turns whatever the caller passes (DataFrame, ndarray, list; numbers, NaN, strings, bool,
datetime, numeric strings) into the float table the default recipe expects, and encodes the target.
The default recipe itself is not touched: it standardizes, clips and shuffles inside the model, so
what is done here is only type handling.

Features (:class:`TabularPreprocessor`, fitted on the train table, reused at predict time):

* numeric / bool / nullable columns -> float64; ``inf`` -> NaN. NaN is *not* imputed: the model
  handles it natively (the recipe standardizes with nanmean/nanstd), as in the TALENT benchmark adapter.
* string / object / category columns -> ordinal codes. A column whose non-missing values parse
  as numbers (>= ``numeric_string_threshold``) is numeric instead; unparsable cells become NaN.
* datetime columns -> seconds since the epoch.
* columns forced by the caller (``cat_columns``) are always categorical.
* categories unseen in training and missing categories become *missing*: ``-1`` in
  ``categorical_as="stype"`` (the model's categorical path reads negative codes as missing) and
  NaN in ``categorical_as="numeric"`` (codes enter the numerical path, which is what the matched
  recipe was trained under).
* columns that are entirely missing in the train table are dropped.

Target (:func:`encode_classification_target`, :func:`clean_regression_target`): rows whose label
is missing (or, for regression, not finite) are dropped with a warning; classification labels may
be strings or any sortable values and are mapped to ``0..K-1``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd

_KIND_NUM = "num"
_KIND_CAT = "cat"
_KIND_TIME = "time"
_KIND_DROP = "drop"


def _key(value: Any) -> Optional[str]:
    """Hashable category key; numbers share one spelling (``1``, ``1.0`` and ``True`` -> ``"1.0"``)."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
        return repr(float(value))
    if value is pd.NA or value is pd.NaT:
        return None
    return str(value)


def _is_default_names(columns) -> bool:
    return isinstance(columns, pd.RangeIndex)


def _to_frame(X, what: str = "X") -> pd.DataFrame:
    if hasattr(X, "tocsr") or hasattr(X, "toarray"):
        raise TypeError(f"Sparse {what} is not supported; convert it with .toarray().")
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        raise ValueError(f"{what} must be 2-dimensional, got a Series.")
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"{what} must be 2-dimensional, got shape {arr.shape}.")
    frame = pd.DataFrame(arr)
    return frame.infer_objects() if arr.dtype == object else frame


def _numeric_values(col: pd.Series) -> np.ndarray:
    """Float64 values of a column; unparsable cells and inf become NaN."""
    if pd.api.types.is_bool_dtype(col):
        out = col.astype("float64") if col.dtype != object else pd.to_numeric(col, errors="coerce")
    else:
        out = pd.to_numeric(col, errors="coerce")
    arr = np.asarray(out, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def _time_values(col: pd.Series) -> np.ndarray:
    stamp = pd.to_datetime(col, errors="coerce", utc=True)
    seconds = (stamp - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return np.asarray(seconds, dtype=np.float64)


def _category_keys(col: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) and col.dtype != object:
        values = _numeric_values(col)
        keys = pd.Series(np.where(np.isnan(values), None, np.vectorize(repr, otypes=[object])(values)), index=col.index, dtype=object)
        return keys
    return col.astype(object).map(_key)


def _looks_like_datetime(col: pd.Series) -> bool:
    sample = col.dropna()
    if sample.empty:
        return False
    return isinstance(sample.iloc[0], (pd.Timestamp, np.datetime64)) or type(sample.iloc[0]).__name__ in ("datetime", "date")


class TabularPreprocessor:
    """Fit on the train table, transform any table with the same columns into a float64 array.

    Parameters
    ----------
    cat_columns
        Columns forced to categorical, as positions or (for DataFrames) names.
    categorical_as
        ``"stype"``: category codes with ``-1`` as missing, for the model's categorical path.
        ``"numeric"``: codes with NaN as missing, fed as numerical columns.
    numeric_string_threshold
        Share of non-missing cells of a string column that must parse as numbers for the column
        to be treated as numeric.
    """

    def __init__(
        self,
        cat_columns: Optional[Sequence] = None,
        categorical_as: str = "stype",
        numeric_string_threshold: float = 0.95,
    ) -> None:
        if categorical_as not in ("stype", "numeric"):
            raise ValueError(f"Unknown categorical_as {categorical_as!r}")
        self.cat_columns = list(cat_columns or [])
        self.categorical_as = categorical_as
        self.numeric_string_threshold = float(numeric_string_threshold)

    # ---- helpers ----
    def _forced_positions(self, frame: pd.DataFrame) -> set[int]:
        names = list(frame.columns)
        forced: set[int] = set()
        for item in self.cat_columns:
            if item in names:
                forced.add(names.index(item))
            elif isinstance(item, (int, np.integer)) and 0 <= int(item) < len(names):
                forced.add(int(item))
            else:
                raise ValueError(f"cat column {item!r} is not a column of X.")
        return forced

    def _classify(self, col: pd.Series, forced: bool) -> str:
        if forced:
            return _KIND_CAT
        if pd.api.types.is_datetime64_any_dtype(col):
            return _KIND_TIME
        if pd.api.types.is_bool_dtype(col) or (pd.api.types.is_numeric_dtype(col) and col.dtype != object):
            return _KIND_NUM
        present = col.notna()
        n_present = int(present.sum())
        if n_present == 0:
            return _KIND_NUM  # all missing; dropped later
        if col.dtype == object and _looks_like_datetime(col):
            return _KIND_TIME
        ok = int((pd.to_numeric(col, errors="coerce").notna() & present).sum())
        if ok / n_present >= self.numeric_string_threshold:
            return _KIND_NUM
        return _KIND_CAT

    def _column(self, col: pd.Series, kind: str, mapping: Optional[dict]) -> np.ndarray:
        if kind == _KIND_NUM:
            return _numeric_values(col)
        if kind == _KIND_TIME:
            return _time_values(col)
        codes = _category_keys(col).map(mapping)
        arr = np.asarray(codes, dtype=np.float64)  # unseen / missing -> NaN
        if self.categorical_as == "stype":
            arr = np.where(np.isnan(arr), -1.0, arr)
        return arr

    def _align(self, X) -> pd.DataFrame:
        frame = _to_frame(X)
        n_expected = len(self.columns_in_)
        if self.named_ and isinstance(X, pd.DataFrame) and not _is_default_names(frame.columns):
            missing = [c for c in self.columns_in_ if c not in frame.columns]
            if missing:
                raise ValueError(f"X is missing column(s) seen in fit: {missing[:5]}")
            extra = [c for c in frame.columns if c not in set(self.columns_in_)]
            if extra:
                warnings.warn(f"Ignoring {len(extra)} column(s) not seen in fit: {extra[:5]}", RuntimeWarning, stacklevel=3)
            return frame[self.columns_in_]
        if frame.shape[1] != n_expected:
            raise ValueError(f"X has {frame.shape[1]} columns, but the preprocessor was fitted on {n_expected}.")
        frame = frame.copy()
        frame.columns = self.columns_in_
        return frame

    # ---- API ----
    def fit(self, X) -> "TabularPreprocessor":
        frame = _to_frame(X)
        if frame.shape[1] == 0:
            raise ValueError("X has no columns.")
        self.columns_in_ = list(frame.columns)
        self.named_ = not _is_default_names(frame.columns)
        if len(set(self.columns_in_)) != len(self.columns_in_):
            frame = frame.copy()
            self.columns_in_ = list(range(frame.shape[1]))
            frame.columns = self.columns_in_
            self.named_ = False
        forced = self._forced_positions(frame)
        self.kinds_, self.mappings_ = [], []
        keep: list[int] = []
        for pos, name in enumerate(self.columns_in_):
            col = frame.iloc[:, pos]
            kind = self._classify(col, pos in forced)
            mapping = None
            if kind == _KIND_CAT:
                keys = _category_keys(col).dropna()
                try:
                    uniq = sorted(set(keys))
                except TypeError:  # pragma: no cover - keys are all str
                    uniq = sorted(set(map(str, keys)))
                mapping = {k: float(i) for i, k in enumerate(uniq)}
                if not mapping:
                    kind = _KIND_DROP
            elif kind in (_KIND_NUM, _KIND_TIME):
                values = self._column(col, kind, None)
                if np.isnan(values).all():
                    kind = _KIND_DROP
            self.kinds_.append(kind)
            self.mappings_.append(mapping)
            if kind != _KIND_DROP:
                keep.append(pos)
        if not keep:
            raise ValueError("No usable column: every column of X is empty or unparsable.")
        self.keep_ = keep
        dropped = [self.columns_in_[i] for i in range(len(self.columns_in_)) if i not in set(keep)]
        if dropped:
            warnings.warn(f"Dropped {len(dropped)} column(s) that are entirely missing: {dropped[:5]}", RuntimeWarning, stacklevel=3)
        self.dropped_columns_ = dropped
        self.n_features_out_ = len(keep)
        #: output positions of categorical columns (whatever the stype), and those typed categorical
        self.categorical_out_ = [i for i, p in enumerate(keep) if self.kinds_[p] == _KIND_CAT]
        self.cat_out_ = list(self.categorical_out_) if self.categorical_as == "stype" else []
        #: output positions of datetime columns, carried as epoch seconds
        self.time_out_ = [i for i, p in enumerate(keep) if self.kinds_[p] == _KIND_TIME]
        self.feature_names_out_ = [str(self.columns_in_[p]) for p in keep]
        return self

    def transform(self, X) -> np.ndarray:
        if not hasattr(self, "keep_"):
            raise RuntimeError("TabularPreprocessor is not fitted.")
        frame = self._align(X)
        out = np.empty((len(frame), len(self.keep_)), dtype=np.float64)
        for j, pos in enumerate(self.keep_):
            out[:, j] = self._column(frame.iloc[:, pos], self.kinds_[pos], self.mappings_[pos])
        return out

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
def _target_1d(y) -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"y must have one column, got {y.shape[1]}.")
        return y.iloc[:, 0].reset_index(drop=True)
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got shape {arr.shape}.")
    return pd.Series(arr)


def encode_classification_target(y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(codes, classes, valid)``: ``codes`` are ``0..K-1`` for the ``valid`` rows, ``classes`` the labels.

    ``classes[k]`` is the original label of code ``k``; rows with a missing label are not valid.
    """
    s = _target_1d(y)
    valid = s.notna().to_numpy()
    values = s[valid]
    try:
        classes = np.array(sorted(set(values.tolist())))
        index = {c: i for i, c in enumerate(classes.tolist())}
        codes = np.array([index[v] for v in values.tolist()], dtype=np.int64)
    except TypeError:  # labels of mixed types: compare by their string form
        strs = values.map(str)
        names = sorted(set(strs))
        index = {c: i for i, c in enumerate(names)}
        classes = np.array(names)
        codes = np.array([index[v] for v in strs], dtype=np.int64)
    if len(classes) < 2:
        raise ValueError(f"Classification needs at least 2 classes, y has {len(classes)}.")
    if not valid.all():
        warnings.warn(f"Dropped {int((~valid).sum())} row(s) with a missing label.", RuntimeWarning, stacklevel=3)
    return codes, classes, valid


def clean_regression_target(y) -> tuple[np.ndarray, np.ndarray]:
    """``(values, valid)``: float32 target of the valid rows; missing / non-finite / unparsable rows are dropped."""
    s = _target_1d(y)
    values = np.asarray(pd.to_numeric(s, errors="coerce"), dtype=np.float64)
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("y has no finite numeric value.")
    if not valid.all():
        warnings.warn(f"Dropped {int((~valid).sum())} row(s) whose target is missing or not finite.", RuntimeWarning, stacklevel=3)
    return values[valid].astype(np.float32), valid
