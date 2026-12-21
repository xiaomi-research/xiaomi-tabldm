# Copyright (C) 2026 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression tests: multiclass multiview models are fitted in ``fit``, not in ``predict_proba``.

Uses stub view estimators so no checkpoint, GPU or torch model is needed.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402


class _FakeViewEstimator:
    def __init__(self, view, *, fail_fit=None, classes_override=None):
        self.view = view
        self.fail_fit = fail_fit
        self.classes_override = classes_override
        self.classes_ = None
        self.memory_report_ = {}
        self.model_path = "fake.ckpt"
        self.fit_calls = 0
        self.predict_calls = 0
        self.clear_calls = 0
        self.forbid_fit = False
        self.fit_shapes = []
        self.predict_shapes = []

    def fit(self, X, y):
        self.fit_calls += 1
        if self.forbid_fit:
            raise AssertionError("view estimator.fit was called during predict_proba")
        if self.fail_fit is not None:
            raise self.fail_fit
        self.fit_shapes.append((np.asarray(X).shape, np.asarray(y).shape))
        self.classes_ = np.unique(y) if self.classes_override is None else np.asarray(self.classes_override)
        self.memory_report_ = {"view": self.view, "rows": int(len(X)), "cols": int(np.asarray(X).shape[1])}
        self.model_ = object()
        return self

    def predict_proba(self, X):
        assert getattr(self, "model_", None) is not None, "predict before fit"
        self.predict_calls += 1
        X = np.asarray(X, dtype=np.float64)
        self.predict_shapes.append(X.shape)
        k = len(self.classes_)
        assert k == 3
        logits = np.stack([X[:, 0], -X[:, 0], np.zeros(len(X))], axis=1)[:, :k]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)

    def clear(self):
        self.clear_calls += 1
        if hasattr(self, "model_"):
            del self.model_


def _classifier(method="multiview"):
    return tabldm.TabLDMv2Classifier(
        model_path="fake.ckpt",
        device="cpu",
        preprocess="off",
        low_cardinality="off",
        enhance="multiclass",
        enhance_options={"multiclass": method, "views": ("v0", "v2", "v9")},
        random_state=0,
        verbose=False,
    )


def _data(n=60):
    rng = np.random.RandomState(0)
    X = rng.randn(n, 4)
    y = np.repeat([0, 1, 2], n // 3)[:n]
    return X, y


@pytest.mark.parametrize("method", ["multiview", "multiview_deadzone"])
def test_multiview_fits_all_views_in_fit_and_reuses_them_in_predict(monkeypatch, method):
    X, y = _data()
    est = _classifier(method)
    instances = []

    def fake_view_estimator(cat_columns):
        inst = _FakeViewEstimator(f"v{len(instances)}")
        instances.append(inst)
        return inst

    monkeypatch.setattr(est, "_view_estimator", fake_view_estimator)
    est.fit(X, y)

    # fit built and fitted one estimator per view, and stored them
    assert len(instances) == 3
    assert set(est._view_estimators_) == {"v0", "v2", "v9"}
    assert all(inst.fit_calls == 1 and inst.predict_calls == 0 and inst.clear_calls == 0 for inst in instances)
    assert est.view_memory_reports_.keys() == {"v0", "v2", "v9"}
    assert not hasattr(est, "_X_context_") and not hasattr(est, "_y_context_")

    # predict_proba must not create or fit any estimator
    for inst in instances:
        inst.forbid_fit = True
    Xq = X[:10]
    p1 = est.predict_proba(Xq)
    p2 = est.predict_proba(Xq)

    assert len(instances) == 3  # _view_estimator was not called again
    assert all(inst.fit_calls == 1 for inst in instances)
    assert all(inst.predict_calls == 2 for inst in instances)
    assert p1.shape == p2.shape == (10, 3)
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(p1, p2)  # deterministic repeated calls
    assert est.deploy_agg_.shape == (10, 3)
    if method == "multiview_deadzone":
        assert est.prior_match_info_["n_test"] == 10

    # clear drops all fitted view models
    est.clear()
    assert all(inst.clear_calls == 1 for inst in instances)
    assert est._view_estimators_ == {} and est._views_ is None


def test_refit_clears_previous_view_estimators(monkeypatch):
    X, y = _data()
    est = _classifier()
    created = []

    def fake_view_estimator(cat_columns):
        inst = _FakeViewEstimator(f"v{len(created)}")
        created.append(inst)
        return inst

    monkeypatch.setattr(est, "_view_estimator", fake_view_estimator)
    est.fit(X, y)
    first = list(created)
    created.clear()
    est.fit(X, y)
    assert all(inst.clear_calls == 1 for inst in first)
    assert len(created) == 3
    assert set(est._view_estimators_) == {"v0", "v2", "v9"}


def test_failed_view_fit_clears_earlier_views_and_marks_unfitted(monkeypatch):
    X, y = _data()
    est = _classifier()
    created = []

    def fake_view_estimator(cat_columns):
        fail = RuntimeError("boom") if len(created) == 1 else None
        inst = _FakeViewEstimator(f"v{len(created)}", fail_fit=fail)
        created.append(inst)
        return inst

    monkeypatch.setattr(est, "_view_estimator", fake_view_estimator)
    with pytest.raises(RuntimeError, match="boom"):
        est.fit(X, y)
    # the failed view is cleared by its own handler, the earlier fitted view by the outer cleanup
    assert len(created) == 2
    assert all(inst.clear_calls == 1 for inst in created)
    assert est._view_estimators_ == {}
    assert est._views_ is None
    # an estimator without view models refuses predict_proba instead of refitting
    with pytest.raises(RuntimeError, match="call fit first"):
        est._predict_proba_enhanced(X[:2])


def test_view_with_dropped_classes_fails_in_fit_and_cleans_up(monkeypatch):
    X, y = _data()
    est = _classifier()
    created = []

    def fake_view_estimator(cat_columns):
        override = [0, 1] if len(created) == 2 else None
        inst = _FakeViewEstimator(f"v{len(created)}", classes_override=override)
        created.append(inst)
        return inst

    monkeypatch.setattr(est, "_view_estimator", fake_view_estimator)
    with pytest.raises(RuntimeError, match="saw classes"):
        est.fit(X, y)
    assert all(inst.clear_calls == 1 for inst in created)
    assert est._view_estimators_ == {} and est._views_ is None
