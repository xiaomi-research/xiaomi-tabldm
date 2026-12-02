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
"""Tests for the v1.5 input preprocessing (strings, NaN, inf, bool, datetime, labels).

No ``sdm``, GPU or checkpoint needed: the model is replaced by a fake that records its input.
"""
from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402
from tabldm.v1_5.enhance import ViewBuilder  # noqa: E402
from tabldm.v1_5.preprocess import (  # noqa: E402
    TabularPreprocessor,
    clean_regression_target,
    encode_classification_target,
)


class _FakeModel:
    memory_config = {"cell_channels": 8, "num_icl_layers": 2, "icl_channels": 16, "num_icl_heads": 2}

    def __init__(self):
        self.x = self.y = None

    def fit(self, x, y, num_estimators, estimator_batch_size, generator, **kwargs):
        self.x, self.y = x, y
        self.k = int(y.max()) + 1 if y.dtype in (torch.int64, torch.int32) else 5

    def predict(self, table):
        return torch.full((table.shape[0], self.k), 1.0 / self.k)

    def clear(self):
        pass


def _make(cls, **kwargs):
    kwargs.setdefault("recipe_mode", "matched")
    kwargs.setdefault("max_context_rows", None)
    kwargs.setdefault("memory_mode", "off")
    model = _FakeModel()
    est = cls(model_path="fake.ckpt", device="cpu", **kwargs)
    est._build_model = lambda device, resolved: setattr(est, "model_", model)
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(X)
    return est, model


def _frame(n=60):
    rng = np.random.RandomState(0)
    colors = np.array(["red", "green", "blue"])[rng.randint(0, 3, n)].astype(object)
    colors[3] = None
    num = rng.randn(n)
    num[0], num[1], num[2] = np.nan, np.inf, -np.inf
    return pd.DataFrame(
        {
            "num": num,
            "color": colors,
            "flag": rng.rand(n) > 0.5,
            "when": pd.date_range("2024-01-01", periods=n, freq="h"),
            "price": [f"{v:.2f}" for v in rng.rand(n)],  # numeric strings
            "empty": np.nan,
        }
    )


# ---- TabularPreprocessor ----
def test_mixed_frame_becomes_a_float_table():
    frame = _frame()
    prep = TabularPreprocessor(categorical_as="stype")
    X = prep.fit_transform(frame)
    assert X.dtype == np.float64 and X.shape == (60, 5)  # the all-NaN column is gone
    assert prep.dropped_columns_ == ["empty"]
    assert np.isnan(X[0, 0]) and np.isnan(X[1, 0]) and np.isnan(X[2, 0])  # NaN kept, inf -> NaN
    assert prep.feature_names_out_ == ["num", "color", "flag", "when", "price"]
    assert prep.cat_out_ == [1]  # only the string column is categorical
    assert X[3, 1] == -1  # missing category
    assert set(np.unique(X[:, 1])) == {-1.0, 0.0, 1.0, 2.0}
    assert set(np.unique(X[:, 2])) <= {0.0, 1.0}  # bool
    assert X[1, 3] - X[0, 3] == 3600.0  # datetime in seconds
    assert np.allclose(X[:, 4], frame["price"].astype(float))  # numeric strings parsed


def test_numeric_mode_keeps_codes_as_numbers_with_nan_for_missing():
    prep = TabularPreprocessor(categorical_as="numeric")
    X = prep.fit_transform(_frame())
    assert prep.cat_out_ == [] and prep.categorical_out_ == [1]
    assert np.isnan(X[3, 1])


def test_predict_time_alignment_unseen_categories_and_columns():
    frame = _frame()
    prep = TabularPreprocessor(categorical_as="stype").fit(frame)
    test = frame.iloc[:5].copy()
    test["color"] = ["purple", "red", None, "blue", "green"]  # purple was never seen
    test.loc[test.index[1], "price"] = "n/a"  # unparsable at predict time
    shuffled = test[["price", "empty", "color", "num", "when", "flag"]]
    out = prep.transform(shuffled)
    assert out[0, 1] == -1 and out[2, 1] == -1  # unseen and missing
    assert out[1, 1] >= 0
    assert np.isnan(out[1, 4])  # unparsable -> NaN, no error
    with pytest.raises(ValueError, match="missing column"):
        prep.transform(test.drop(columns=["color"]))
    with pytest.warns(RuntimeWarning, match="not seen in fit"):
        prep.transform(test.assign(extra=1.0))
    with pytest.raises(ValueError, match="columns"):
        TabularPreprocessor().fit(np.zeros((4, 3))).transform(np.zeros((4, 2)))


def test_arrays_and_lists_and_forced_categories():
    X = np.array([["a", "1", "x"], ["b", "2", None], ["a", "3", "y"]], dtype=object)
    prep = TabularPreprocessor(cat_columns=[1]).fit(X)
    out = prep.transform(X)
    assert prep.categorical_out_ == [0, 1, 2]  # strings, forced numbers, strings
    assert out.shape == (3, 3)
    # a list of lists works the same way
    assert np.array_equal(TabularPreprocessor(cat_columns=[1]).fit_transform(X.tolist()), out)
    # forcing by name; numbers 1 and 1.0 share a category
    frame = pd.DataFrame({"k": [1, 2, 1, 2], "v": [0.1, 0.2, 0.3, 0.4]})
    prep = TabularPreprocessor(cat_columns=["k"]).fit(frame)
    assert prep.categorical_out_ == [0]
    assert np.array_equal(prep.transform(frame.assign(k=[1.0, 2.0, 1.0, 2.0]))[:, 0], [0, 1, 0, 1])
    with pytest.raises(ValueError, match="not a column"):
        TabularPreprocessor(cat_columns=["nope"]).fit(frame)


def test_errors_are_explicit():
    with pytest.raises(ValueError, match="No usable column"):
        TabularPreprocessor().fit(pd.DataFrame({"a": [np.nan, np.nan]}))
    with pytest.raises(ValueError, match="2-dimensional"):
        TabularPreprocessor().fit(np.zeros(5))
    with pytest.raises(TypeError, match="Sparse"):
        import scipy.sparse as sp

        TabularPreprocessor().fit(sp.eye(3))


# ---- targets ----
def test_classification_labels_may_be_strings_and_missing():
    codes, classes, valid = encode_classification_target(["yes", "no", None, "yes", np.nan])
    assert classes.tolist() == ["no", "yes"] and codes.tolist() == [1, 0, 1]
    assert valid.tolist() == [True, True, False, True, False]
    codes, classes, _ = encode_classification_target([-1, 1, 1, -1])
    assert classes.tolist() == [-1, 1] and codes.tolist() == [0, 1, 1, 0]
    codes, classes, _ = encode_classification_target([1, "a", 1, "a"])  # mixed types
    assert len(classes) == 2
    with pytest.raises(ValueError, match="at least 2 classes"):
        encode_classification_target(["a", "a"])


def test_regression_target_drops_unusable_rows():
    values, valid = clean_regression_target(["1.5", 2, None, np.inf, "x"])
    assert values.tolist() == [1.5, 2.0] and values.dtype == np.float32
    assert valid.tolist() == [True, True, False, False, False]
    with pytest.raises(ValueError, match="no finite"):
        clean_regression_target(["a", "b"])


# ---- estimators ----
def test_classifier_with_strings_everywhere():
    frame = _frame()
    y = np.array(["cat", "dog", "bird"] * 20, dtype=object)
    y[7] = None  # a row without a label is dropped
    est, model = _make(tabldm.TabLDMv15Classifier)
    with pytest.warns(RuntimeWarning, match="missing label"):
        est.fit(frame, y)
    assert est.classes_.tolist() == ["bird", "cat", "dog"]
    assert model.x.shape == (59, 5) and model.y.flatten().tolist()[:3] == [1, 2, 0]
    assert est.n_features_in_ == 6  # the caller's columns
    proba = est.predict_proba(frame.iloc[:4])
    assert proba.shape == (4, 3)
    assert set(est.predict(frame.iloc[:4])) <= {"bird", "cat", "dog"}
    # same result when the columns come in another order
    assert np.array_equal(est.predict_proba(frame[frame.columns[::-1]].iloc[:4]), proba)


def test_regressor_with_nan_target_and_strings():
    frame = _frame()
    y = np.random.RandomState(1).randn(60)
    y[[4, 5]] = np.nan
    est, model = _make(tabldm.TabLDMv15Regressor)
    with pytest.warns(RuntimeWarning, match="2 row"):
        est.fit(frame, y)
    assert model.x.shape[0] == 58 and np.isfinite(model.y.numpy()).all()
    assert est.predict(frame.iloc[:3]).shape == (3,)


def test_clean_numeric_input_is_unchanged_by_preprocessing():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 6).astype(np.float32)
    X[5, 2] = np.nan
    y = rng.randn(200).astype(np.float32)
    auto, m_auto = _make(tabldm.TabLDMv15Regressor, preprocess="auto")
    off, m_off = _make(tabldm.TabLDMv15Regressor, preprocess="off")
    auto.fit(X, y)
    off.fit(X, y)
    assert np.array_equal(m_auto.x.numpy().astype(np.float32), m_off.x.numpy().astype(np.float32), equal_nan=True)
    assert np.array_equal(m_auto.y.numpy(), m_off.y.numpy())
    assert np.array_equal(auto.predict(X[:5]), off.predict(X[:5]))


def test_official_recipe_types_strings_categorical_and_matched_does_not():
    frame = _frame()
    y = np.array([0, 1] * 30)
    official, _ = _make(tabldm.TabLDMv15Classifier, recipe_mode="official", low_cardinality="off")
    official.fit(frame, y)
    assert official.cat_indices_ == [1] and official.cat_columns_ == [1]
    matched, _ = _make(tabldm.TabLDMv15Classifier)
    matched.fit(frame, y)
    assert matched.cat_indices_ == [] and matched.cat_columns_ == []


def test_preprocess_off_keeps_the_old_contract_and_rejects_bad_values():
    X = np.random.RandomState(0).randn(50, 3).astype(np.float32)
    est, _ = _make(tabldm.TabLDMv15Classifier, preprocess="off", cat_indices=[1])
    est.fit(X, np.array([0, 1] * 25))
    assert est.cat_indices_ == [1]
    bad, _ = _make(tabldm.TabLDMv15Classifier, preprocess="maybe")
    with pytest.raises(ValueError, match="Unknown preprocess"):
        bad.fit(X, np.array([0, 1] * 25))
    mismatch, _ = _make(tabldm.TabLDMv15Classifier)
    with pytest.raises(ValueError, match="different lengths"):
        mismatch.fit(X, np.array([0, 1] * 20))


def test_view_builder_expands_ordinal_columns_without_typing_them_categorical():
    rng = np.random.RandomState(0)
    X = np.column_stack([rng.randn(100), rng.randint(0, 4, 100).astype(float)])
    builder = ViewBuilder(("v0", "v9"), [], [], 0, onehot_columns=[1]).fit(X)
    assert builder.transform("v0", X)[1] == []  # typed numerical in the original view
    table, cat = builder.transform("v9", X)
    assert table.shape == (100, 1 + 4) and len(cat) == 4  # the column became 4 dummies
    assert ViewBuilder(("v9",), [1], [1], 0).fit(X).expand_ == [1]  # default: the categorical ones
