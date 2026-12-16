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
"""Tests for the v1.5 inference-time enhancements.

Binary: ``conf_reuse`` (two rounds, pseudo-context injection, logit blend).
Regression: target-side identity/power round robin plus tail clipping.

No checkpoint, GPU or model code is needed: the estimator tests replace the model with a stub
that records what it was asked to do.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import torch

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402
from tabldm.v1_5._model.ensemble import EnsembleTable  # noqa: E402
from tabldm.v1_5._model.preprocess_common import (  # noqa: E402
    Choice,
    Identity,
    TailClip,
)
from tabldm.v1_5._model.preprocess_core import Recipe, RecipeExecution, _iter_modules  # noqa: E402
from tabldm.v1_5._model.preprocess_numeric import PowerTransform, Standardize  # noqa: E402
from tabldm.v1_5._model.recipe import default_recipe  # noqa: E402
from tabldm.v1_5._model.stype import Stype  # noqa: E402
from tabldm.v1_5._model.tensor_table import TableTensor  # noqa: E402
from tabldm.v1_5._sklearn import enhance  # noqa: E402


def _table(values) -> TableTensor:
    values = torch.as_tensor(np.asarray(values, dtype=np.float32))
    columns = [str(i) for i in range(values.shape[-1])]
    return TableTensor(columns={Stype.numerical.value: columns}, numerical=values)


def _find(module, cls) -> list:
    return [m for m in _iter_modules(module) if isinstance(m, cls)]


# ---- TailClip ----
def _tail_clip_table(shape):
    """Make a TableTensor with the given shape filled with out-of-bound values."""
    t = torch.full(shape, 10.0)  # all above upper=1.0
    return TableTensor(
        columns={Stype.numerical.value: [str(i) for i in range(shape[-1])]},
        numerical=t,
    )


def test_tail_clip_clamps_only_the_power_members():
    """The three required assertions from the diagnostic report:
    1. last_clipped_cells > 0
    2. odd (power) members are clamped to [lower, upper]
    3. even (identity) members are bit-for-bit unchanged
    Uses (1, E, N, Q) which is the shape that actually reaches _transform at inference time.
    """
    E, N, Q = 16, 10, 5
    clip = TailClip(-1.0, 1.0)
    t = _tail_clip_table((1, E, N, Q))
    before_even = [t.numerical[0, m].clone() for m in range(0, E, 2)]

    out = clip._transform(t)

    # 1. cells were changed
    assert clip.last_clipped_cells > 0
    # 2. odd (power) members are within bounds
    for m in range(1, E, 2):
        assert out.numerical[0, m].max().item() <= 1.0
        assert out.numerical[0, m].min().item() >= -1.0
    # 3. even (identity) members are bit-for-bit unchanged
    for i, m in enumerate(range(0, E, 2)):
        assert torch.equal(out.numerical[0, m], before_even[i]), f"identity member {m} was modified"


def test_tail_clip_also_works_on_e_n_q_shape():
    """(E, N, Q) without the leading group dim — backward-compatible."""
    E, N, Q = 4, 5, 3
    clip = TailClip(-1.0, 1.0)
    t = _tail_clip_table((E, N, Q))
    before_even = t.numerical[0].clone()

    out = clip._transform(t)

    assert clip.last_clipped_cells > 0
    assert out.numerical[1].max().item() <= 1.0
    assert torch.equal(out.numerical[0], before_even)


def test_tail_clip_noop_on_2d():
    """(N, Q) has no member axis — should not clip anything."""
    clip = TailClip(-1.0, 1.0)
    t = _tail_clip_table((5, 3))
    out = clip._transform(t)
    assert clip.last_clipped_cells == 0
    assert torch.equal(out.numerical, t.numerical)


def test_tail_clip_raises_when_no_member_selected():
    """An ensemble of size 1 has only member 0 (identity). Explicitly selecting member 1
    is a configuration error and must not silently no-op."""
    clip = TailClip(-1.0, 1.0, member_ids=(1,))  # explicit: only member 1
    t = _tail_clip_table((1, 1, 5, 3))  # size-1 ensemble
    with pytest.raises(RuntimeError, match="selected no members"):
        clip._transform(t)


def test_tail_clip_keeps_nan():
    """NaN values in the tensor must be preserved by clamp_."""
    E, N, Q = 2, 3, 2
    t = torch.tensor([[[[float("nan"), 5.0], [0.0, -5.0], [2.0, 2.0]],
                        [[float("nan"), 5.0], [0.0, -5.0], [2.0, 2.0]]]])
    table = TableTensor(
        columns={Stype.numerical.value: ["a", "b"]},
        numerical=t,
    )
    clip = TailClip(-1.0, 1.0)
    out = clip._transform(table)
    assert torch.isnan(out.numerical[0, 1, 0, 0])  # nan in power member preserved
    assert torch.isnan(out.numerical[0, 0, 0, 0])  # nan in identity member preserved


def test_tail_clip_end_to_end_through_recipe():
    """Full path: transform_output with 16 members → TailClip sees (1,16,N,Q) → clips."""
    from tabldm.v1_5._model.preprocess_common import TaskDispatch

    E, N, Q = 16, 10, 999
    recipe = default_recipe(target_power_round_robin=True, tail_clip=(-1.0, 1.0))
    for m in _iter_modules(recipe.output):
        if isinstance(m, TaskDispatch):
            m._task = "regression"

    clips = _find(recipe.output, TailClip)
    assert len(clips) == 1
    clip = clips[0]

    outputs = [
        TableTensor(
            columns={Stype.numerical.value: [str(i) for i in range(Q)]},
            numerical=torch.full((N, Q), 10.0),  # all out-of-bound
        )
        for _ in range(E)
    ]
    rec = RecipeExecution(recipe)
    _ = rec.transform_output(outputs)

    # Three required assertions from the report
    assert clip.last_clipped_cells > 0, "TailClip did not clip any cells end-to-end"


def test_tail_clip_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="lower <= upper"):
        TailClip(1.0, -1.0)


# ---- recipe ----
def test_default_recipe_is_unchanged():
    recipe = default_recipe()
    assert _find(recipe.target, Choice) == []
    assert _find(recipe.output, TailClip) == []


def test_target_power_round_robin_inserts_the_choice():
    recipe = default_recipe(target_power_round_robin=True)
    choices = _find(recipe.target, Choice)
    assert len(choices) == 1
    choice = choices[0]
    assert choice.method == "round_robin"
    # ``Choice`` adapts each option to an ensemble processor, so unwrap the adapter.
    assert isinstance(choice.options[0].processor, Identity)
    assert isinstance(choice.options[1].processor, PowerTransform)
    assert _find(recipe.output, TailClip) == []


def test_tail_clip_lands_before_the_reduction():
    recipe = default_recipe(target_power_round_robin=True, tail_clip=(-2.0, 3.0))
    clips = _find(recipe.output, TailClip)
    assert len(clips) == 1
    assert (clips[0].lower, clips[0].upper) == (-2.0, 3.0)
    # Inside the regression branch, and ahead of the output processors that consume it.
    regression = recipe.output.processors["regression"]
    order = [type(module).__name__ for module in _iter_modules(regression)]
    assert order.index("TailClip") < order.index("SortQuantiles")


def test_tail_clip_needs_the_round_robin():
    with pytest.raises(ValueError, match="target_power_round_robin"):
        default_recipe(tail_clip=(-1.0, 1.0))


# ---- conf_reuse options ----
def test_estimator_defaults_match_the_reference_arm():
    """The estimator exposes one switch and one options bag; the defaults live in EnhanceConfig."""
    params = tabldm.TabLDMv15Classifier(model_path="fake.ckpt").get_params()
    assert params["enhance"] == "binary,multiclass" and params["enhance_options"] is None
    config = enhance.EnhanceConfig.from_params(params["enhance"], params["enhance_options"])
    assert config.arms == frozenset({"binary", "multiclass"})
    assert config.conf_reuse == enhance.ConfReuseOptions()
    regressor = tabldm.TabLDMv15Regressor(model_path="fake.ckpt").get_params()
    assert regressor["enhance"] == "binary,multiclass" and regressor["enhance_options"] is None


@pytest.mark.parametrize(
    "options, message",
    [
        ({"low_threshold": 0.9}, "must not exceed high_threshold"),
        ({"blend": 1.5}, "must be in \\[0, 1\\]"),
        ({"nope": 1}, "Unknown conf_reuse option"),
        ({"blend": True}, "must be numeric, not boolean"),
        ({"gate": -1}, "finite and nonnegative"),
        ({"gate": 1.5}, "must be an integer count"),
    ],
)
def test_conf_reuse_options_are_validated(options, message):
    with pytest.raises(ValueError, match=message):
        enhance.ConfReuseOptions.from_dict(options)


# ---- the enhance selector ----
@pytest.mark.parametrize(
    "enhance_value, n_classes, method",
    [
        (True, 2, "conf_reuse"),
        ("all", 3, "multiview_deadzone"),
        ("binary", 2, "conf_reuse"),
        ("binary", 3, None),  # the selector does not cover the class count: plain model
        ("multiclass", 3, "multiview_deadzone"),
        ("multiclass", 2, None),
        (False, 2, None),
        ("off", 3, None),
        ("binary,multiclass", 2, "conf_reuse"),
        ("binary,multiclass", 3, "multiview_deadzone"),
        ("binary , regression", 3, None),  # a classifier-only + regressor-only setting
        (["binary", "regression"], 2, "conf_reuse"),
        (("multiclass", "regression"), 4, "multiview_deadzone"),
    ],
)
def test_classifier_arm_follows_the_selector(enhance_value, n_classes, method):
    arm = enhance.EnhanceConfig.from_params(enhance_value).for_classifier(n_classes)
    assert (None if arm is None else arm.method) == method


def test_regressor_arm_follows_the_selector():
    assert enhance.EnhanceConfig.from_params(True).for_regression().method == "target_power_tail"
    assert enhance.EnhanceConfig.from_params("regression").for_regression().tail_clip is True
    assert enhance.EnhanceConfig.from_params(False).for_regression() is None
    assert enhance.EnhanceConfig.from_params("binary,regression").for_regression().method == "target_power_tail"
    assert enhance.EnhanceConfig.from_params("binary,multiclass").for_regression() is None


def test_binary_and_regression_setting_covers_a_mixed_evaluation():
    """One shared setting can mix arms across tasks; the unselected arms stay plain."""
    config = enhance.EnhanceConfig.from_params("binary,regression")
    assert config.arms == frozenset({"binary", "regression"})
    # A two-class dataset takes the binary arm, a three-class one stays plain, regression runs.
    assert config.for_classifier(2).method == "conf_reuse"
    assert config.for_classifier(3) is None
    assert config.for_regression().method == "target_power_tail"


def test_an_arm_that_does_not_apply_is_inert():
    """One setting is shared across estimators: arms owned by the other task are skipped."""
    assert enhance.EnhanceConfig.from_params("regression").for_classifier(3) is None
    for arms in ("binary", "multiclass", "binary,multiclass"):
        assert enhance.EnhanceConfig.from_params(arms).for_regression() is None


@pytest.mark.parametrize(
    "value",
    ["bogus", None, 1, 0.5, "binary,bogus", "", "binary,off", "all,regression", ["binary", "nope"]],
)
def test_unknown_enhance_is_rejected(value):
    with pytest.raises(ValueError, match="enhance"):
        enhance.EnhanceConfig.from_params(value)


def test_all_and_off_cannot_be_combined():
    with pytest.raises(ValueError, match="mixes"):
        enhance.EnhanceConfig.from_params("all,binary")
    with pytest.raises(ValueError, match="mixes"):
        enhance.EnhanceConfig.from_params("off,regression")


def test_enhance_options_are_checked():
    with pytest.raises(ValueError, match="Unknown enhance option"):
        enhance.EnhanceConfig.from_params(True, {"nope": 1})
    # ``arms`` belongs to ``enhance`` alone, so the options bag cannot set it a second time.
    with pytest.raises(ValueError, match="Unknown enhance option"):
        enhance.EnhanceConfig.from_params(True, {"arms": ("binary",)})
    with pytest.raises(ValueError, match="Unknown enhance binary"):
        enhance.EnhanceConfig.from_params(True, {"binary": "nope"})
    with pytest.raises(ValueError, match="Unknown enhance regression"):
        enhance.EnhanceConfig.from_params(True, {"regression": "nope"})
    with pytest.raises(ValueError, match="tail_clip must be a boolean"):
        enhance.EnhanceConfig.from_params(True, {"tail_clip": "yes"})
    for views in ([], ("v0", "v0"), ("v0", "nope")):
        with pytest.raises(ValueError, match="enhance views"):
            enhance.EnhanceConfig.from_params(True, {"views": views})


def test_none_options_keep_the_defaults():
    config = enhance.EnhanceConfig.from_params(True, {"binary": None, "conf_reuse": None})
    assert config == enhance.EnhanceConfig(arms=frozenset(enhance.ENHANCE_ARMS))
    # The parameter default is the binary + multiclass arm set.
    assert enhance.EnhanceConfig.from_params() == enhance.EnhanceConfig()


def test_classifier_fit_applies_the_selector(monkeypatch):
    """``enhance="binary"`` on a three-class problem leaves the classifier plain."""
    est = tabldm.TabLDMv15Classifier(model_path="fake.ckpt", device="cpu", preprocess="off", enhance="binary")
    monkeypatch.setattr(est, "_fit_core", lambda X, y: setattr(est, "classes_", np.unique(y)))
    est.fit(np.zeros((9, 2)), np.array([0, 1, 2] * 3))
    assert est._enhance_ is None and est.enhance_config_.arms == frozenset({"binary"})


def test_view_estimators_do_not_re_enter_enhancement():
    est = tabldm.TabLDMv15Classifier(model_path="fake.ckpt", enhance_options={"conf_reuse": {"blend": 0.2}})
    view = est._view_estimator([0])
    assert view.enhance is False and view.enhance_options is None


def test_fit_does_not_mutate_the_options_dict():
    options = {"conf_reuse": {"blend": 0.2}}
    est = tabldm.TabLDMv15Classifier(model_path="fake.ckpt", enhance_options=options)
    est._enhance_config()
    assert options == {"conf_reuse": {"blend": 0.2}}


# ---- row selection ----
def _options(**kwargs):
    return enhance.ConfReuseOptions.from_dict(kwargs)


def test_select_rows_splits_by_confidence():
    confidence = np.array([0.95, 0.90, 0.70, 0.40, 0.30])
    high, low, reason = enhance.select_conf_reuse_rows(confidence, 1000, _options())
    assert reason is None
    assert high.tolist() == [0, 1]
    # Only rows below ``low_threshold`` are re-inferred; 0.60-0.85 is a dead zone that keeps the
    # first-round prediction.
    assert low.tolist() == [3, 4]
    assert 2 not in set(high) | set(low)


def test_select_rows_caps_the_injection_and_keeps_the_most_confident():
    confidence = np.array([0.99, 0.86, 0.90, 0.87, 0.88, 0.20, 0.10])
    high, low, reason = enhance.select_conf_reuse_rows(confidence, 1000, _options(max_inject=0.5))
    assert reason is None
    # 0.5 * 7 query rows -> 3 injected, the three most confident ones
    assert high.tolist() == [0, 2, 4]
    assert low.tolist() == [5, 6]


def test_select_rows_absolute_injection_limit():
    confidence = np.array([0.9, 0.9, 0.9, 0.9, 0.1])
    high, _, reason = enhance.select_conf_reuse_rows(confidence, 1000, _options(max_inject=2))
    assert reason is None and high.tolist() == [0, 1]


@pytest.mark.parametrize(
    "confidence, context_rows, options, reason",
    [
        (np.array([0.9, 0.2]), 10, {"min_samples": 50}, "insufficient_context"),
        (np.array([0.9]), 1000, {}, "insufficient_query_rows"),
        (np.array([0.9, 0.2]), 1000, {"blend": 0.0}, "zero_blend"),
        (np.array([0.99, 0.98]), 1000, {}, "no_low_confidence_queries"),
        (np.array([0.5, 0.4]), 1000, {}, "no_high_confidence_queries"),
    ],
)
def test_select_rows_reports_why_it_skips(confidence, context_rows, options, reason):
    _, _, got = enhance.select_conf_reuse_rows(confidence, context_rows, _options(**options))
    assert got == reason


# ---- frozen preprocessing ----
def test_frozen_recipe_transforms_without_refitting():
    standardize = Standardize(eps=1e-6)
    recipe = Recipe(features=standardize, target=standardize, output=Identity())
    train = EnsembleTable.from_table(_table([[0.0], [10.0]]), num_members=2)
    recipe.features.fit_transform_ensemble(train)
    mean, scale = standardize.mean.clone(), standardize.scale.clone()

    frozen = enhance.frozen_recipe(recipe)
    other = EnsembleTable.from_table(_table([[5.0], [15.0], [25.0]]), num_members=2)
    got = frozen.features.fit_transform_ensemble(other)
    assert torch.equal(standardize.mean, mean) and torch.equal(standardize.scale, scale)
    expected = recipe.features.transform_ensemble(other)
    assert torch.allclose(got[0].numerical, expected[0].numerical)
    # ``Recipe`` adapts processors to ensemble processors, so unwrap before checking the type.
    assert isinstance(frozen.output.processor, Identity)
    assert isinstance(frozen.features.processor, Standardize) is False  # the frozen wrapper


# ---- classifier wiring (fake model) ----
def _binary_classifier(**kwargs):
    est = tabldm.TabLDMv15Classifier(model_path="fake.ckpt", device="cpu", preprocess="off", **kwargs)
    est._enhance_ = enhance.EnhanceConfig.from_params(est.enhance, est.enhance_options).for_classifier(2)
    est.classes_ = est._model_classes_ = np.array([0, 1])
    est.memory_report_ = {}
    est.cat_columns_ = []
    est.col_index_ = None
    est._context_used_ = (np.zeros((100, 2)), np.zeros(100, dtype=np.int64))
    return est


def _logits(n_rows, num_members, rows):
    logits = np.zeros((n_rows, num_members, 2), dtype=np.float32)
    for row, (first, second) in enumerate(rows):
        logits[row, :, 0] = first
        logits[row, :, 1] = second
    return logits


class _FakeMemberModel:
    """Records the table it predicts on and returns fixed per-member logits ``[E, N, K]``."""

    def __init__(self, logits):
        from types import SimpleNamespace

        self.logits = np.asarray(logits, dtype=np.float32)
        self.seen = []
        self._cache = {
            "recipe_execution": SimpleNamespace(recipe=SimpleNamespace(output=Identity()))
        }

    def predict(self, x):
        self.seen.append(x)
        return TableTensor(
            columns={Stype.numerical.value: ["0", "1"]},
            numerical=torch.as_tensor(self.logits),
        )


def _auto_conf_reuse_classifier(frame, y, *, col_index=None, context_rows=100):
    """A conf_reuse classifier whose ``TabularPreprocessor`` is fitted (``preprocess="auto"``)."""
    est = tabldm.TabLDMv15Classifier(model_path="fake.ckpt", device="cpu", preprocess="auto")
    prepared, y_enc = est._prepare(frame, y)
    est.enhance_config_ = est._enhance_config()
    est._enhance_ = est.enhance_config_.for_classifier(2)
    est.classes_ = est._model_classes_ = np.array([0, 1])
    est.memory_report_ = {}
    est.col_index_ = None if col_index is None else [int(i) for i in col_index]
    cat_positions = set(est.prep_.cat_out_)
    if col_index is None:
        est.cat_columns_ = sorted(cat_positions)
        context = prepared
    else:
        est.cat_columns_ = [new for new, old in enumerate(col_index) if old in cat_positions]
        context = prepared[:, list(col_index)]
    repeats = context_rows // len(context) + 1
    est._context_used_ = (
        np.repeat(context, repeats, axis=0)[:context_rows].copy(),
        np.zeros(context_rows, dtype=np.int64),
    )
    return est, prepared


def test_conf_reuse_with_preprocess_auto_encodes_the_query_once():
    """Both rounds start from the raw query table, never from an already encoded one.

    A second pass over encoded data maps the category codes through the raw-value mapping again
    and turns every category cell into missing (``-1``), which silently feeds the model all-missing
    features while confidence stays high.
    """
    pandas = pytest.importorskip("pandas")

    frame = pandas.DataFrame({"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "a", "c"]})
    est, _ = _auto_conf_reuse_classifier(frame, np.array([0, 1, 0, 1]))
    query = pandas.DataFrame({"num": [10.0, 20.0, 30.0, 40.0], "cat": ["b", "c", "a", "b"]})
    raw = np.asarray(query)

    logits = _logits(4, 2, [(2.0, 0.0), (2.0, 0.0), (0.2, 0.0), (0.0, 0.2)])
    fake = _FakeMemberModel(np.transpose(logits, (1, 0, 2)))
    est.model_ = fake

    inputs = []
    original = est._transform_X

    def counted(X):
        inputs.append(np.array(np.asarray(X), copy=True))
        return original(X)

    est._transform_X = counted
    inject = {}

    def fake_round_two(high, low, pseudo, members):
        inject.update(high=high, low=low)
        return np.zeros((len(low), members, 2), dtype=np.float32)

    est._conf_reuse_round_two = fake_round_two

    est.predict_proba(query)

    # Every transform call starts from the raw table; none re-encodes encoded output.
    assert inputs, "conf_reuse should go through TabularPreprocessor"
    for seen in inputs:
        assert np.array_equal(seen, raw), f"预处理被喂入了已编码的数据: {seen}"

    categories = fake.seen[0].categorical.categories[0].cpu().tolist()
    assert -1 not in categories, f"类别列被二次编码成了缺失: {categories}"
    # The rows injected into round two are encoded exactly like the stored context.
    probabilities = enhance.softmax_logits(logits)
    confidence = probabilities.max(axis=-1).mean(axis=-1)
    high, _, _ = enhance.select_conf_reuse_rows(
        confidence, len(est._context_used_[1]), est._enhance_.conf_reuse
    )
    expected_codes = est.prep_.transform(query)[:, est.cat_columns_]
    assert np.array_equal(inject["high"][:, est.cat_columns_], expected_codes[high])


def test_conf_reuse_second_round_rows_follow_the_column_selection():
    """``X[high]`` / ``X[low]`` must carry the same column selection as the stored context.

    Otherwise the second round concatenates context rows with differently shaped query rows
    (``feature_cap`` / memory column reduction sets ``col_index_``).
    """
    pandas = pytest.importorskip("pandas")

    frame = pandas.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": ["a", "b", "a", "c"],
            "num2": [5.0, 6.0, 7.0, 8.0],
        }
    )
    est, _ = _auto_conf_reuse_classifier(frame, np.array([0, 1, 0, 1]), col_index=[0, 2])
    assert est.col_index_ == [0, 2]
    assert est._context_used_[0].shape[1] == 2

    query = pandas.DataFrame(
        {
            "num": [10.0, 20.0, 30.0, 40.0],
            "cat": ["b", "c", "a", "b"],
            "num2": [1.0, 2.0, 3.0, 4.0],
        }
    )
    logits = _logits(4, 2, [(2.0, 0.0), (2.0, 0.0), (0.2, 0.0), (0.0, 0.2)])
    est.model_ = _FakeMemberModel(np.transpose(logits, (1, 0, 2)))

    calls = {}

    def fake_round_two(high, low, pseudo, members):
        calls.update(high=high, low=low)
        return np.zeros((len(low), members, 2), dtype=np.float32)

    est._conf_reuse_round_two = fake_round_two
    est.predict_proba(query)

    assert calls["high"].shape[1] == 2
    assert calls["low"].shape[1] == 2
    # The augmented context the round builds must be concatenable with the stored context.
    np.concatenate([est._context_used_[0], calls["high"]], axis=0)


def test_conf_reuse_blends_the_second_round_into_the_low_rows():
    est = _binary_classifier(enhance_options={"conf_reuse": {"blend": 0.4}})
    X = np.random.RandomState(0).randn(4, 2)
    # (2, 0) is confident (0.88); (0.2, 0) is not (0.55 < low_threshold).
    logits = _logits(4, 2, [(2.0, 0.0), (2.0, 0.0), (0.2, 0.0), (0.0, 0.2)])
    est._predict_table = lambda X, members=False: logits
    second = _logits(2, 2, [(0.0, 2.0), (0.0, 2.0)])  # round two flips the low rows
    calls = {}

    def fake_round_two(X_high, X_low, pseudo_classes, num_members):
        calls.update(high=X_high, low=X_low, pseudo=pseudo_classes, members=num_members)
        return second

    est._conf_reuse_round_two = fake_round_two
    proba = est.predict_proba(X)

    assert est.conf_reuse_info_["status"] == "completed"
    assert est.conf_reuse_info_["injected_rows"] == 2 and est.conf_reuse_info_["reinferred_rows"] == 2
    assert calls["members"] == 2
    assert np.array_equal(calls["pseudo"], np.zeros((2, 2), dtype=np.int64))  # per-member argmax
    blended = 0.4 * second + 0.6 * logits[2:]
    expected = np.exp(blended.mean(axis=1))
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(proba[2:], expected, atol=1e-6)
    # The confident rows keep the first-round probabilities.
    first = np.exp(logits[:2].mean(axis=1))
    assert np.allclose(proba[:2], first / first.sum(axis=1, keepdims=True), atol=1e-6)


def test_conf_reuse_gate_returns_the_first_round():
    est = _binary_classifier(enhance_options={"conf_reuse": {"gate": 50}})
    X = np.random.RandomState(0).randn(2, 2)
    logits = _logits(2, 2, [(2.0, 0.0), (0.2, 0.0)])  # confident + ambiguous
    est._predict_table = lambda X, members=False: logits
    est._conf_reuse_round_two = pytest.fail
    proba = est.predict_proba(X)
    assert est.conf_reuse_info_["reason"] == "context_rows_gate"
    first = np.exp(logits.mean(axis=1))
    assert np.allclose(proba, first / first.sum(axis=1, keepdims=True), atol=1e-6)


def test_conf_reuse_with_a_single_member_is_a_plain_softmax():
    est = _binary_classifier()
    X = np.random.RandomState(0).randn(2, 2)
    logits = _logits(2, 1, [(2.0, 0.0), (0.0, 1.0)])
    est._predict_table = lambda X, members=False: logits
    est._conf_reuse_round_two = pytest.fail
    proba = est.predict_proba(X)
    assert est.conf_reuse_info_["reason"] == "single_member"
    expected = 1 / (1 + np.exp(-np.array([2.0, -1.0])))  # sigmoid of the class-0 margin
    assert np.allclose(proba[:, 0], expected, atol=1e-6)


def test_conf_reuse_fit_keeps_the_fitted_context(monkeypatch):
    est = tabldm.TabLDMv15Classifier(
        model_path="fake.ckpt", device="cpu", preprocess="off", enhance_options={"conf_reuse": {"blend": 0.25}}
    )
    context = (np.arange(20, dtype=np.float64).reshape(10, 2), np.array([0, 1] * 5))
    seen = {}

    def fake_fit_core(X, y):
        seen["record"] = est._record_context_
        est._context_used_ = context
        est.classes_ = est._model_classes_ = np.unique(y)
        est.memory_report_ = {}
        est.cat_columns_ = []
        est.col_index_ = None

    monkeypatch.setattr(est, "_fit_core", fake_fit_core)
    est.fit(np.zeros((10, 2)), np.array([0, 1] * 5))

    assert seen["record"] is True and est._record_context_ is False
    assert est._context_used_ is context
    assert est._enhance_.conf_reuse.blend == 0.25


# ---- second round plumbing ----
def test_conf_reuse_round_two_injects_pseudo_rows_with_frozen_preprocessing(monkeypatch):
    est = _binary_classifier()
    context_X = np.arange(20, dtype=np.float64).reshape(10, 2)
    context_y = np.array([0, 1] * 5)
    est._context_used_ = (context_X, context_y)

    class _Exec:
        # Only ``.features`` / ``.target`` are touched here; the stub model never runs the recipe.
        recipe = Recipe(features=Standardize(), target=Standardize(), output=Identity())

    class _Fitted:
        _cache = {"recipe_execution": _Exec()}

    est.model_ = _Fitted()
    seen = {}

    class _Model:
        def fit(self, x, y, recipe, num_estimators, estimator_batch_size, generator):
            seen.update(rows=int(x.shape[0]), members=num_estimators, targets=y, recipe=recipe)

        def predict(self, table):
            seen["query_rows"] = int(table.shape[0])
            return np.zeros((2, table.shape[0], 2), dtype=np.float32)  # [E, n, K]

        def clear(self):
            seen["cleared"] = True

    est._new_model = lambda device, resolved: _Model()
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(np.asarray(X, dtype=np.float32))
    est._output_values = lambda out: out

    X_high = np.ones((3, 2))
    X_low = np.zeros((4, 2))
    pseudo = np.array([[0, 0], [1, 1], [0, 1]])
    out = est._conf_reuse_round_two(X_high, X_low, pseudo, 2)

    assert out.shape == (4, 2, 2)
    assert seen["rows"] == 13  # 10 context rows + 3 injected
    assert seen["members"] == 2 and seen["query_rows"] == 4
    assert seen["cleared"] is True
    # One label column per member, member-major.
    assert len(seen["targets"]) == 2
    assert seen["targets"][0].shape[0] == 13
    assert seen["targets"].num_members_in_group(0) == 2
    # Frozen preprocessing: the feature/target pipelines only transform, the output is dropped.
    assert type(seen["recipe"].features).__name__ == "_Frozen"
    assert type(seen["recipe"].target).__name__ == "_Frozen"
    # ``Recipe`` wraps the plain output processor in an ensemble adapter.
    assert type(seen["recipe"].output.processor).__name__ == "Identity"


# ---- regressor wiring (stub model) ----
class _StubTabLDMModel:
    """Stands in for TabLDMModel: records the construction kwargs and the fit call."""

    last: "_StubTabLDMModel | None" = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.memory_config = {"cell_channels": 8, "num_icl_layers": 2, "icl_channels": 16, "num_icl_heads": 2}
        self.fits = []
        _StubTabLDMModel.last = self

    def fit(self, x, y, num_estimators, estimator_batch_size, generator, **kwargs):
        self.fits.append({"rows": x.shape[0], "members": num_estimators, **kwargs})

    def predict(self, table):  # pragma: no cover - not used by these tests
        raise AssertionError("predict is not expected")

    def clear(self):
        pass


def _regressor(monkeypatch, **kwargs):
    monkeypatch.setattr("tabldm.v1_5._model.wrapper.TabLDMModel", _StubTabLDMModel)
    est = tabldm.TabLDMv15Regressor(
        model_path="fake.ckpt", device="cpu", preprocess="off", memory_mode="off", **kwargs
    )
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(X, dtype=torch.float32)
    return est


def test_regression_enhancement_is_off_by_default(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch)
    est.fit(X, y)
    assert _StubTabLDMModel.last.kwargs["official_recipe_params"] == {}
    assert est.regression_enhancement_ is None


def test_regression_enhancement_runs_when_named(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(200, 3), rng.randn(200)
    est = _regressor(monkeypatch, enhance="regression")
    est.fit(X, y)

    official = _StubTabLDMModel.last.kwargs["official_recipe_params"]
    assert official["target_power_round_robin"] is True
    # The bounds are the quantiles of the context target as the model sees it (float32).
    expected = np.quantile(y.astype(np.float32), [0.001, 0.999]).tolist()
    assert official["tail_clip"] == tuple(expected)
    assert est.regression_enhancement_["tail_clip"] == official["tail_clip"]


def test_regression_enhancement_is_included_in_all(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch, enhance=True)  # "all" still names every arm
    est.fit(X, y)
    assert _StubTabLDMModel.last.kwargs["official_recipe_params"]["target_power_round_robin"] is True


def test_regression_enhancement_can_be_turned_off(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch, enhance=False)
    est.fit(X, y)
    assert _StubTabLDMModel.last.kwargs["official_recipe_params"] == {}
    assert est.regression_enhancement_ is None


def test_regression_enhancement_can_follow_the_selector(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch, enhance="regression")
    est.fit(X, y)
    assert _StubTabLDMModel.last.kwargs["official_recipe_params"]["target_power_round_robin"] is True


def test_tail_clip_can_be_left_out(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch, enhance="regression", enhance_options={"tail_clip": False})
    est.fit(X, y)
    official = _StubTabLDMModel.last.kwargs["official_recipe_params"]
    assert official == {"target_power_round_robin": True}
    assert est.regression_enhancement_["tail_clip"] is None


def test_regression_enhancement_rejects_the_matched_recipe(monkeypatch):
    rng = np.random.RandomState(0)
    X, y = rng.randn(50, 3), rng.randn(50)
    est = _regressor(monkeypatch, recipe_mode="matched", enhance="regression")
    with pytest.raises(ValueError, match="needs recipe_mode='official'"):
        est.fit(X, y)


def test_unknown_regression_method_is_rejected(monkeypatch):
    rng = np.random.RandomState(0)
    est = _regressor(monkeypatch, enhance_options={"regression": "tailclip"})
    with pytest.raises(ValueError, match="Unknown enhance regression"):
        est.fit(rng.randn(10, 3), rng.randn(10))


def test_regressor_skips_a_classifier_only_selector(monkeypatch):
    """A shared setting that names no regressor arm leaves the regressor plain, without raising."""
    rng = np.random.RandomState(0)
    est = _regressor(monkeypatch, enhance="binary")
    est.fit(rng.randn(10, 3), rng.randn(10))
    assert _StubTabLDMModel.last.kwargs["official_recipe_params"] == {}
    assert est.regression_enhancement_ is None


def test_predict_table_members_swaps_output_for_identity_and_restores_it():
    est = _binary_classifier()
    sentinel = object()

    class _R:
        output = sentinel

    class _Exec:
        recipe = _R()

    seen = {}

    class _Model:
        _cache = {"recipe_execution": _Exec()}

        def predict(self, table):
            seen["during"] = _Model._cache["recipe_execution"].recipe.output
            return torch.zeros(3, table.shape[0], 2)  # [E, n, K] raw member logits

    est.model_ = _Model()
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(np.asarray(X, dtype=np.float32))
    est._transform_X = lambda X: np.asarray(X)
    out = est._predict_table(np.zeros((4, 2)), members=True)
    assert out.shape == (4, 3, 2)  # [N, E, K]
    assert type(seen["during"]).__name__ == "Identity"
    assert _Model._cache["recipe_execution"].recipe.output is sentinel


def test_conf_reuse_round_two_runs_fit_inside_autocast():
    """The key/value cache is stored in the dtype the context runs under, so the second round's
    fit must be inside ``_autocast`` exactly like the main fit path; otherwise a bfloat16 query
    meets a float32 cache."""
    import contextlib

    est = _binary_classifier()
    est._context_used_ = (np.zeros((10, 2)), np.zeros(10, dtype=np.int64))

    class _Exec:
        recipe = Recipe(features=Standardize(), target=Standardize(), output=Identity())

    class _Fitted:
        _cache = {"recipe_execution": _Exec()}

    est.model_ = _Fitted()
    depth = {"inside": 0, "max": 0}
    calls = []

    @contextlib.contextmanager
    def fake_autocast(device):
        depth["inside"] += 1
        depth["max"] = max(depth["max"], depth["inside"])
        try:
            yield
        finally:
            depth["inside"] -= 1

    class _Model:
        def fit(self, **kwargs):
            calls.append(("fit", depth["inside"]))

        def predict(self, table):
            calls.append(("predict", depth["inside"]))
            return np.zeros((2, table.shape[0], 2), dtype=np.float32)

        def clear(self):
            pass

    est._autocast = fake_autocast
    est._new_model = lambda device, resolved: _Model()
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(np.asarray(X, dtype=np.float32))
    est._output_values = lambda out: out

    est._conf_reuse_round_two(np.ones((3, 2)), np.zeros((4, 2)), np.zeros((3, 2), dtype=np.int64), 2)

    assert [name for name, _ in calls] == ["fit", "predict"]
    assert all(depth_ > 0 for _, depth_ in calls), f"ran outside autocast: {calls}"
