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
"""Tests for the model-version registry and the v1.5 estimators.

Everything above the "needs sdm" marker runs on any supported Python without sdm or a GPU.
The end-to-end tests at the bottom need Python >= 3.11, ``sdm`` and a local v1.5
checkpoint (``TABLDM_V15_REG_CKPT`` / ``TABLDM_V15_CLS_CKPT``) and skip otherwise.
"""
from __future__ import annotations

import inspect
import os
import pathlib
import sys

import numpy as np
import pytest

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402

if not str(tabldm.__file__).startswith(str(_PKG_DIR)):
    pytest.skip(
        f"imported tabldm from {tabldm.__file__!s}, not from {_PKG_DIR!s}",
        allow_module_level=True,
    )

from tabldm.v1_5.model import config  # noqa: E402
from tabldm.version import DEFAULT_VERSION, VERSIONS, detect_version, get_estimator_class, resolve_version  # noqa: E402


# --- registry -------------------------------------------------------------

def test_default_version_is_v1():
    assert DEFAULT_VERSION == "v1"
    assert resolve_version(None).name == "v1"


@pytest.mark.parametrize("spelling", ["v1.5", "V1.5", "1.5", "v1_5", "v1-5", " v1.5 "])
def test_version_aliases(spelling):
    assert resolve_version(spelling).name == "v1.5"


def test_unknown_version_lists_available():
    with pytest.raises(ValueError, match="v1.5"):
        resolve_version("v9")


def test_v1_registry_matches_estimator_defaults():
    """The registry must not drift from the defaults the v1 estimators actually use."""
    v1 = VERSIONS["v1"]
    clf = inspect.signature(tabldm.TabLDMClassifier.__init__).parameters["checkpoint_version"].default
    reg = inspect.signature(tabldm.TabLDMRegressor.__init__).parameters["checkpoint_version"].default
    assert clf == v1.classifier_checkpoint
    assert reg == v1.regressor_checkpoint


def test_v15_is_local_only_and_needs_sdm():
    v15 = VERSIONS["v1.5"]
    assert v15.classifier_checkpoint is None and v15.regressor_checkpoint is None
    assert v15.requires_sdm


def test_get_estimator_class():
    assert get_estimator_class("classification") is tabldm.TabLDMClassifier
    assert get_estimator_class("regression", "v1") is tabldm.TabLDMRegressor
    assert get_estimator_class("classification", "v1.5") is tabldm.TabLDMv15Classifier
    assert get_estimator_class("regression", "1.5") is tabldm.TabLDMv15Regressor
    with pytest.raises(ValueError, match="task"):
        get_estimator_class("ranking")


def test_registry_packages_exist():
    import importlib

    for version in VERSIONS.values():
        assert importlib.import_module(version.package).__name__ == version.package


def test_legacy_module_paths_still_import():
    """Estimators pickled before the version subpackages recorded ``tabldm._sklearn`` paths."""
    import importlib

    legacy = importlib.import_module("tabldm._sklearn.classifier")
    assert legacy.TabLDMClassifier is tabldm.TabLDMClassifier
    assert importlib.import_module("tabldm._model.moe") is importlib.import_module("tabldm.v1._model.moe")


def _write_ckpt(path, config):
    import torch

    torch.save({"config": config, "state_dict": {}}, path)
    return str(path)


def test_detect_version_from_checkpoint(tmp_path):
    v1 = _write_ckpt(tmp_path / "v1.ckpt", {"embed_dim": 128, "col_num_blocks": 3})
    v15 = _write_ckpt(tmp_path / "v15.ckpt", {"icl_channels": 512, "num_icl_layers": 12})
    bare = _write_ckpt(tmp_path / "bare.ckpt", {})
    assert detect_version(v1).name == "v1"
    assert detect_version(v15).name == "v1.5"
    assert detect_version(bare).name == "v1"
    assert get_estimator_class("regression", model_path=v15) is tabldm.TabLDMv15Regressor
    assert get_estimator_class("regression", model_path=v1) is tabldm.TabLDMRegressor
    # An explicit version wins over the checkpoint.
    assert get_estimator_class("regression", "v1", model_path=v15) is tabldm.TabLDMRegressor


# --- v1.5 recipe resolution ----------------------------------------------

def test_recipe_presets_resolve():
    official = tabldm.TabLDMv15Regressor()._resolved()
    assert official == config.RECIPES["official"]
    matched = tabldm.TabLDMv15Regressor(recipe_mode="matched")._resolved()
    assert matched == config.RECIPES["matched"]


def test_explicit_arguments_override_the_recipe():
    resolved = tabldm.TabLDMv15Classifier(n_estimators=3, feature_cap=7, feat_shuffle_method="random")._resolved()
    assert (resolved["n_estimators"], resolved["feature_cap"], resolved["feat_shuffle_method"]) == (3, 7, "random")
    assert resolved["low_cardinality"] == "infer"  # untouched knobs keep the recipe value


def test_max_context_rows_sentinels():
    """-1 = from the recipe, 0 or None = the full context, N = cap at N."""
    assert tabldm.TabLDMv15Regressor(recipe_mode="matched")._resolved()["max_context_rows"] == 10_000
    assert tabldm.TabLDMv15Regressor(recipe_mode="matched", max_context_rows=0)._resolved()["max_context_rows"] is None
    assert tabldm.TabLDMv15Regressor(recipe_mode="matched", max_context_rows=None)._resolved()["max_context_rows"] is None
    assert tabldm.TabLDMv15Regressor(max_context_rows=500)._resolved()["max_context_rows"] == 500


def test_unknown_recipe_mode():
    with pytest.raises(ValueError, match="recipe_mode"):
        tabldm.TabLDMv15Regressor(recipe_mode="nope")._resolved()


def test_v15_estimators_are_sklearn_estimators():
    from sklearn.base import clone

    est = tabldm.TabLDMv15Classifier(model_path="x.ckpt", n_estimators=5, cat_indices=[1, 2])
    copy = clone(est)
    assert copy.get_params() == est.get_params()
    assert copy is not est


def test_fit_requires_model_path():
    with pytest.raises(ValueError, match="model_path"):
        tabldm.TabLDMv15Regressor().fit(np.zeros((4, 2)), np.zeros(4))


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="sdm is importable on this Python")
def test_missing_sdm_is_explained():
    try:
        import sdm  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("sdm is installed")
    with pytest.raises(ImportError, match="sdm"):
        tabldm.TabLDMv15Regressor(model_path="x.ckpt").fit(np.zeros((4, 2)), np.zeros(4))


# --- v1.5 checkpoint helpers ---------------------------------------------

@pytest.mark.parametrize(
    "spec, expected",
    [
        ("", set()),
        ("none", set()),
        ("all", set(range(12))),
        ("last_half", set(range(6, 12))),
        ("last_8", set(range(4, 12))),
        ("last8", set(range(4, 12))),
        ("last_3", {9, 10, 11}),
        ("every_4", {3, 7, 11}),
        ("1,3,-1", {1, 3, 11}),
    ],
)
def test_resolve_moe_layers(spec, expected):
    assert config.resolve_moe_layers(12, spec) == expected


def test_resolve_moe_layers_last_8_clamps_on_shallow_models():
    assert config.resolve_moe_layers(5, "last_8") == set(range(5))


@pytest.mark.parametrize("spec", ["last_0", "every_0", "99"])
def test_resolve_moe_layers_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        config.resolve_moe_layers(12, spec)


def test_convert_dense_state_remaps_only_moe_layers():
    state = {
        "icl_block.layers.0.mlp.1.weight": 1,
        "icl_block.layers.1.mlp.1.weight": 2,
        "icl_block.layers.1.mlp.3.bias": 3,
        "icl_block.layers.1.mlp.0.weight": 4,
        "row_embedding.x": 5,
    }
    out = config.convert_dense_state_for_moe(state, {1})
    assert out == {
        "icl_block.layers.0.mlp.1.weight": 1,
        "icl_block.layers.1.dense_linear1.weight": 2,
        "icl_block.layers.1.dense_linear2.bias": 3,
        "icl_block.layers.1.mlp.0.weight": 4,
        "row_embedding.x": 5,
    }


def test_checkpoint_is_moe():
    assert config.checkpoint_is_moe({"icl_block.layers.4.mlp.1.router.weight": 0})
    assert not config.checkpoint_is_moe({"icl_block.layers.4.mlp.1.weight": 0})


def test_encoder_config_defaults_are_inactive():
    assert config.encoder_config({}) == {}
    assert config.encoder_config({"dual_stream": False}) == {}


def test_encoder_config_active_and_validated():
    assert config.encoder_config({"dual_stream": True}) == {"dual_stream": True, "dual_stream_max_span": 32}
    with pytest.raises(ValueError):
        config.encoder_config({"dual_stream": "yes"})
    with pytest.raises(ValueError):
        config.encoder_config({"rowcol_attnres": True, "rowcol_attnres_history": 1})
    with pytest.raises(ValueError):
        config.encoder_config({"rowcol_attnres": True, "rowcol_attnres_scope": "x"})


# --- needs sdm: end to end ------------------------------------------------

_REG = os.environ.get("TABLDM_V15_REG_CKPT")
_CLS = os.environ.get("TABLDM_V15_CLS_CKPT")


def _need_sdm():
    from tabldm.v1_5._compat import ensure_sdm

    try:
        ensure_sdm()
    except ImportError as error:
        pytest.skip(str(error))


@pytest.mark.skipif(not _REG or not os.path.isfile(_REG or ""), reason="TABLDM_V15_REG_CKPT not set")
def test_v15_regression_end_to_end():
    _need_sdm()
    rng = np.random.default_rng(7)
    X = rng.standard_normal((80, 6)).astype(np.float32)
    y = X @ rng.standard_normal(6) + 0.1 * rng.standard_normal(80)
    reg = tabldm.TabLDMv15Regressor(model_path=_REG, n_estimators=2, device="cpu")
    pred = reg.fit(X[:60], y[:60]).predict(X[60:])
    assert pred.shape == (20,) and np.isfinite(pred).all()
    assert np.corrcoef(pred, y[60:])[0, 1] > 0.5
    reg.clear()


@pytest.mark.skipif(not _CLS or not os.path.isfile(_CLS or ""), reason="TABLDM_V15_CLS_CKPT not set")
def test_v15_classification_end_to_end():
    _need_sdm()
    rng = np.random.default_rng(42)
    X = rng.standard_normal((90, 6)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.standard_normal(90) > 0).astype(int)
    clf = tabldm.TabLDMv15Classifier(model_path=_CLS, n_estimators=2, device="cpu")
    proba = clf.fit(X[:70], y[:70]).predict_proba(X[70:])
    assert proba.shape == (20, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert set(clf.predict(X[70:])) <= {0, 1}
    clf.clear()
