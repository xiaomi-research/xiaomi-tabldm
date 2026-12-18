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

"""Transductive prediction calibration for the v2 regression estimator.

The regression head can systematically over-predict on right-skewed regression targets under a
temporal split.  This module implements an optional post-processing step: when the model's
prediction mean on the test table is more than ``min_signed_bias_std`` training standard
deviations above the training target mean, the predictions are shifted so their mean matches the
training target mean (or, for the ``season_align`` modes, the training target mean over the same
calendar window one year before the test dates).

The calibration uses only training labels and the test table's predictions; it never reads test
labels.  Like the multiclass prior-matching enhancement it is transductive: the shift is computed
over the whole table passed to one ``predict`` call.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

CALIBRATE_MODES = ("off", "mean_align", "mean_align_gated", "season_align", "season_align_gated")


def validate_calibrate_mode(mode: str) -> str:
    if mode not in CALIBRATE_MODES:
        raise ValueError(f"Unknown calibrate mode {mode!r}; use one of {CALIBRATE_MODES}.")
    return mode


def target_stats(y: Any) -> dict[str, float | int]:
    """Mean, population std, adjusted Fisher-Pearson skew and count of a 1-D target array."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "skew": float("nan")}
    mean = float(arr.mean())
    if n == 1:
        return {"n": n, "mean": mean, "std": 0.0, "skew": float("nan")}
    std_pop = float(arr.std())
    if n < 3:
        return {"n": n, "mean": mean, "std": std_pop, "skew": float("nan")}
    std_sample = float(arr.std(ddof=1))
    if std_sample == 0.0:
        skew = 0.0
    else:
        skew = float((n / ((n - 1) * (n - 2))) * np.sum(((arr - mean) / std_sample) ** 3))
    return {"n": n, "mean": mean, "std": std_pop, "skew": skew}


def signed_bias_std(stats: Mapping[str, Any], pred: Any) -> float:
    """Signed ``(mean(pred) - mean(y_train)) / std(y_train)`` (positive = over-prediction)."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    if p.size == 0:
        return float("nan")
    std = float(stats.get("std", float("nan")))
    if not np.isfinite(std) or std <= 0.0:
        return float("inf") if float(p.mean()) > float(stats["mean"]) else float("-inf")
    return float((float(p.mean()) - float(stats["mean"])) / std)


def to_calendar_day(values: Any) -> pd.Series:
    """Normalised calendar days (naive UTC) from epoch seconds or date-like values."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        stamp = pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="s", utc=True)
    else:
        stamp = pd.to_datetime(s, errors="coerce", utc=True)
    # Noon keeps a float32 epoch-seconds value that rounds a few minutes before midnight on the
    # intended calendar day from slipping to the previous day.
    return (stamp.dt.tz_convert(None) + pd.Timedelta(hours=12)).dt.normalize()


def previous_year_reference(
    y_train: Any,
    train_dates: Any,
    test_dates: Any,
    *,
    min_rows: int = 200,
) -> dict[str, Any]:
    """Mean of ``y_train`` over the same calendar window one year before the test dates.

    Uses only training labels and dates (no test labels).  Falls back to the full-training mean
    when the shifted window holds fewer than ``min_rows`` rows or the dates do not align with
    ``y_train``.
    """
    y = np.asarray(y_train, dtype=np.float64).ravel()
    fallback = float(y.mean()) if y.size else float("nan")
    tr = to_calendar_day(train_dates).reset_index(drop=True)
    te = to_calendar_day(test_dates).dropna().reset_index(drop=True)
    if tr.dropna().empty or te.empty or y.size == 0 or len(tr) != y.size:
        return {"mean": fallback, "kind": "fallback_train_mean", "n_rows": 0, "start": None, "end": None}
    ref_start = (te.min() - pd.DateOffset(years=1)).normalize()
    ref_end = (te.max() - pd.DateOffset(years=1)).normalize()
    mask = ((tr >= ref_start) & (tr <= ref_end)).to_numpy()
    n_matched = int(mask.sum())
    if n_matched < int(min_rows):
        return {
            "mean": fallback,
            "kind": "fallback_train_mean",
            "n_rows": n_matched,
            "start": str(ref_start.date()),
            "end": str(ref_end.date()),
        }
    return {
        "mean": float(y[mask].mean()),
        "kind": "prev_year_window",
        "n_rows": n_matched,
        "start": str(ref_start.date()),
        "end": str(ref_end.date()),
    }


def calibrate_predictions(
    pred: Any,
    stats: Mapping[str, Any],
    *,
    mode: str = "season_align_gated",
    reference_mean: Optional[float] = None,
    reference_kind: str = "train_mean",
    min_skew: float = 1.0,
    min_train: int = 100_000,
    min_signed_bias_std: float = 0.5,
    min_predict_rows: int = 1_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shift ``pred`` so its mean matches ``reference_mean`` (default: the training target mean).

    ``mode`` is one of :data:`CALIBRATE_MODES`.  ``*_gated`` modes require all gate checks:
    ``n_train >= min_train``, ``skew(y_train) > min_skew`` and
    ``signed_bias_std > min_signed_bias_std``.  Only the training labels and the test table's
    predictions are used; test labels are never read.  The shift is computed over the whole
    ``pred`` array, so callers must pass the whole test table in one call.
    """
    validate_calibrate_mode(mode)
    p = np.asarray(pred, dtype=np.float64).ravel()
    info: dict[str, Any] = {
        "mode": mode,
        "applied": False,
        "shift": 0.0,
        "reference_kind": reference_kind,
        "target_mean": float("nan"),
        "signed_bias_std": float("nan"),
        "y_train_mean": float(stats.get("mean", float("nan"))),
        "y_train_std": float(stats.get("std", float("nan"))),
        "y_train_skew": float(stats.get("skew", float("nan"))),
        "n_train": int(stats.get("n", 0) or 0),
        "n_predict": int(p.size),
    }
    if mode == "off":
        return p, info
    if p.size < int(min_predict_rows):
        info["reason"] = "too_few_predict_rows"
        return p, info

    sbs = signed_bias_std(stats, p)
    info["signed_bias_std"] = sbs
    if mode.endswith("_gated"):
        checks = {
            "n_train": int(stats.get("n", 0) or 0) >= int(min_train),
            "skew": bool(np.isfinite(float(stats.get("skew", np.nan))) and float(stats["skew"]) > float(min_skew)),
            "signed_bias_std": bool(np.isfinite(sbs) and sbs > float(min_signed_bias_std)),
        }
        info["gate_checks"] = checks
        if not all(checks.values()):
            info["reason"] = "gate_failed"
            return p, info

    target_mean = float(stats.get("mean", float("nan"))) if reference_mean is None else float(reference_mean)
    if not np.isfinite(target_mean):
        info["reason"] = "no_train_mean"
        return p, info

    shift = target_mean - float(p.mean()) if p.size else 0.0
    out = p + shift
    info.update(
        applied=True,
        shift=shift,
        reference_kind=reference_kind,
        target_mean=target_mean,
        pred_mean_before=float(p.mean()) if p.size else float("nan"),
        pred_mean_after=float(out.mean()) if out.size else float("nan"),
    )
    return out, info
