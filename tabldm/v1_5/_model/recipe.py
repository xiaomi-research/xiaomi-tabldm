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

"""Preprocessing recipes: the default (official) recipe and the training-matched recipe."""


from __future__ import annotations


import torch

from tabldm.v1_5._model.preprocess_categorical import AddCategoryCounts, AlignCategories, ShuffleCategories
from tabldm.v1_5._model.preprocess_common import AverageEstimators, Choice, Identity, SelectColumns, Sequential, ShuffleColumns, Softmax, SortQuantiles, StypeDispatch, TailClip, TaskDispatch, ToNumerical
from tabldm.v1_5._model.preprocess_core import Recipe
from tabldm.v1_5._model.preprocess_numeric import Cast, Clip, ClipSigma, DropConstantColumns, FlipSign, PowerTransform, RankGaussian, RobustScale, Standardize


def default_recipe(*, target_power_round_robin: bool = False, tail_clip=None) -> Recipe:
    """The official recipe.

    Args:
        target_power_round_robin: Insert ``Choice(Identity(), PowerTransform(), "round_robin")``
            into the regression target pipeline between ``Standardize`` and ``FlipSign``, so the
            members split into an identity half and a power-transformed half (lambda is fitted on
            the context target only). Classification is unaffected: its target is categorical.
        tail_clip: ``(lower, upper)`` in the target's own scale. When given, the regression
            outputs of the power members (the odd ensemble positions the round robin fills) are
            clamped into that interval after the target transforms are inverted and before
            ``SortQuantiles`` / ``AverageEstimators``. ``None`` clips nothing.
    """
    if tail_clip is not None and not target_power_round_robin:
        raise ValueError("tail_clip needs target_power_round_robin: only the power members are clipped.")

    def numerical_processor() -> Sequential:
        return Sequential(
            # In single precision, a few huge outliers collapse the
            # standardized values of all other rows onto one value.
            Cast(torch.float64),
            DropConstantColumns(),
            Standardize(eps=1e-6),
            Clip(-100.0, 100.0),
            Choice(
                Identity(),
                PowerTransform(),
                [
                    RobustScale(),
                    Clip(-3.0, 3.0, method="saturate"),
                ],
                RankGaussian(max_knots=8192),
                method="round_robin",
            ),
            ClipSigma(threshold=4.0, method="log"),
        )

    def target_numerical() -> list:
        processors: list = [Standardize()]
        if target_power_round_robin:
            # Same insert as the E22 reference: identity members keep the upstream pipeline bit
            # for bit, the power half fits its lambda on the context target only, and the round
            # robin draws no random numbers, so ``FlipSign`` sees the same generator state.
            processors.append(Choice(Identity(), PowerTransform(standardize=True), method="round_robin"))
        processors.append(FlipSign())
        return processors

    return Recipe(
        features=[
            StypeDispatch(
                numerical=[
                    numerical_processor(),
                    FlipSign(),
                ],
                categorical=[
                    AlignCategories(sort_by="value"),
                    AddCategoryCounts(min_cardinality=50),
                    ToNumerical(),
                    numerical_processor(),
                ],
            ),
            ShuffleColumns(method="latin"),
            SelectColumns(500, method="first"),
            Cast(torch.float32),
        ],
        target=[
            StypeDispatch(
                categorical=[
                    AlignCategories(sort_by="value"),
                    ShuffleCategories(method="shift"),
                ],
                numerical=target_numerical(),
            ),
        ],
        output=TaskDispatch(
            classification=[
                AverageEstimators(),
                Softmax(),
            ],
            regression=[
                *( [TailClip(*tail_clip)] if tail_clip is not None else [] ),
                SortQuantiles(),
                AverageEstimators(trim_fraction=0.2),
            ],
        ),
    )


def training_matched_recipe(
    *,
    outlier_threshold: float = 4.0,
    feat_shuffle_method: str | None = "random",  # "random" | "latin" | "none"
    flip_sign: bool = False,
    target_flip_sign: bool = False,
    max_columns: int = 100,
) -> Recipe:
    """Build the recipe matching the GraphSCM training distribution.

    Args:
        outlier_threshold: z-score clip threshold (GraphSCM uses 4.0).
        feat_shuffle_method: column permutation for the estimator ensemble;
            "random" matches GraphSCM's per-dataset ``feat_perm``, "latin"
            (official) keeps estimator column sets disjoint, "none" disables.
        flip_sign: random feature sign flip (official augmentation; off by
            default since GraphSCM does not use it).
        target_flip_sign: same for the regression target.
        max_columns: hard cap on features — MUST equal the training
            ``--max_features`` (stage1-3 scripts use 100).
    """
    numerical = Sequential(
        Cast(torch.float64),
        DropConstantColumns(),
        Standardize(eps=1e-6),
        Clip(-100.0, 100.0),
        ClipSigma(threshold=outlier_threshold, method="log"),
    )
    if flip_sign:
        numerical = Sequential(numerical, FlipSign())

    features = [StypeDispatch(numerical=numerical)]
    if feat_shuffle_method in ("random", "latin"):
        features.append(ShuffleColumns(method=feat_shuffle_method))
    features.append(SelectColumns(max_columns, method="first"))
    features.append(Cast(torch.float32))

    target_numerical = Sequential(Standardize())
    if target_flip_sign:
        target_numerical = Sequential(target_numerical, FlipSign())

    return Recipe(
        features=features,
        target=[
            StypeDispatch(
                categorical=[
                    AlignCategories(sort_by="value"),
                    ShuffleCategories(method="shift"),
                ],
                numerical=target_numerical,
            )
        ],
        output=TaskDispatch(
            classification=[
                AverageEstimators(),
                Softmax(),
            ],
            regression=[
                SortQuantiles(),
                AverageEstimators(trim_fraction=0.2),
            ],
        ),
    )
