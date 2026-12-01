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
"""GraphSCM-matched preprocessing recipe for Kumo inference.

Mirrors the GraphSCM prior pipeline (the GraphSCM prior pipeline) so that inference-time preprocessing matches what
the model saw during training:

  GraphSCM (training)                      matched recipe (inference)
  ---------------------------------------  ----------------------------------------
  outlier_removing(threshold=4)            ClipSigma(threshold=4)   (two-stage
                                           z-score clip; sdm soft-log variant)
  standard_scaling(clip_value=100)         Standardize(eps=1e-6) + Clip(-100, 100)
                                           (nanmean/nanstd z-score, then clip)
  feat_perm (fixed per-dataset column      ShuffleColumns("random")
    order)                                  (per-estimator random order)
  F.pad(0.0) to max_features               (not needed: TableTensor carries
                                           its own column count)
  categorical ordinal codes -> numerical   all-False categorical_mask
  clf: random label permutation            ShuffleCategories("shift")
  reg: outlier_removing + standard_scaling Standardize() on the target

Diffs vs the official ``default_recipe()`` (see sdm/.../kumo/tabular/recipe.py)
and why:

* ``Choice(Identity, PowerTransform, [RobustScale, ClipSoft(3)],
  RankGaussian)`` is REMOVED — GraphSCM training data never applies those
  transforms; introducing unseen distributions at inference hurts.
* ``FlipSign`` is OFF by default (opt-in) — GraphSCM does not randomize signs.
* ``SelectColumns`` cap defaults to 100 = our training ``--max_features``
  (official uses 500 because the official model saw 500-column tables).
* No categorical branch — v1 trains the numerical path only; TALENT's ordinal
  category codes enter the numerical path, matching training.

The target and output sections are identical to the official recipe.
"""

from __future__ import annotations

import torch

import tabldm.v1_5._vendor.sdm.processing as sp


def training_matched_recipe(
    *,
    outlier_threshold: float = 4.0,
    feat_shuffle_method: str | None = "random",  # "random" | "latin" | "none"
    flip_sign: bool = False,
    target_flip_sign: bool = False,
    max_columns: int = 100,
) -> sp.Recipe:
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
    numerical = sp.Sequential(
        sp.Cast(torch.float64),
        sp.DropConstantColumns(),
        sp.Standardize(eps=1e-6),
        sp.Clip(-100.0, 100.0),
        sp.ClipSigma(threshold=outlier_threshold, method="log"),
    )
    if flip_sign:
        numerical = sp.Sequential(numerical, sp.FlipSign())

    features = [sp.StypeDispatch(numerical=numerical)]
    if feat_shuffle_method in ("random", "latin"):
        features.append(sp.ShuffleColumns(method=feat_shuffle_method))
    features.append(sp.SelectColumns(max_columns, method="first"))
    features.append(sp.Cast(torch.float32))

    target_numerical = sp.Sequential(sp.Standardize())
    if target_flip_sign:
        target_numerical = sp.Sequential(target_numerical, sp.FlipSign())

    return sp.Recipe(
        features=features,
        target=[
            sp.StypeDispatch(
                categorical=[
                    sp.AlignCategories(sort_by="value"),
                    sp.ShuffleCategories(method="shift"),
                ],
                numerical=target_numerical,
            )
        ],
        output=sp.TaskDispatch(
            classification=[
                sp.AverageEstimators(),
                sp.Softmax(),
            ],
            regression=[
                sp.SortQuantiles(),
                sp.AverageEstimators(trim_fraction=0.2),
            ],
        ),
    )
