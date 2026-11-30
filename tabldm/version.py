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
"""Model version registry and checkpoint-based version detection.

Each released model line is one :class:`ModelVersion`, implemented in its own subpackage
(``tabldm.v1``, ``tabldm.v1_5``). :func:`get_estimator_class` is the only router: it picks the
subpackage from an explicit ``model_version`` or, failing that, from the config stored in the
checkpoint. ``v1`` is the default, so code written before versions existed keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

DEFAULT_VERSION = "v1"

#: Config keys that only a v1.5 (Kumo backbone) checkpoint carries. v1 configs use
#: ``embed_dim`` / ``col_num_blocks`` / ``row_num_cls`` instead.
_V1_5_CONFIG_KEYS = ("icl_channels", "num_icl_layers")


@dataclass(frozen=True)
class ModelVersion:
    """One model line.

    Attributes
    ----------
    name : canonical name, e.g. ``"v1.5"``.
    package : the subpackage that implements it, e.g. ``"tabldm.v1_5"``.
    description : one line for docs and error messages.
    classifier_checkpoint, regressor_checkpoint : file name inside the Hugging Face
        repository, or None while the weights are only distributed as local files.
    requires_sdm : whether the version needs NVIDIA's ``sdm`` package (Python >= 3.11).
    """

    name: str
    package: str
    description: str
    classifier_checkpoint: Optional[str]
    regressor_checkpoint: Optional[str]
    requires_sdm: bool = False


VERSIONS: dict[str, ModelVersion] = {
    "v1": ModelVersion(
        name="v1",
        package="tabldm.v1",
        description="Xiaomi-TabLDM: dual-stream AttnRes encoder with sparse MoE.",
        classifier_checkpoint="checkpoints/clf_default.ckpt",
        regressor_checkpoint="checkpoints/reg_default.ckpt",
    ),
    "v1.5": ModelVersion(
        name="v1.5",
        package="tabldm.v1_5",
        description="Kumo large backbone with a sparse MoE feed-forward on the last ICL blocks.",
        classifier_checkpoint=None,
        regressor_checkpoint=None,
        requires_sdm=True,
    ),
}


def resolve_version(version: Optional[str]) -> ModelVersion:
    """Look up a version, accepting ``None``, ``"V1.5"``, ``"1.5"``, ``"v1_5"`` and ``"v1-5"``."""
    if version is None:
        return VERSIONS[DEFAULT_VERSION]
    key = str(version).strip().lower().replace("_", ".").replace("-", ".")
    if not key.startswith("v"):
        key = "v" + key
    if key not in VERSIONS:
        raise ValueError(f"Unknown model_version {version!r}. Available: {sorted(VERSIONS)}.")
    return VERSIONS[key]


def detect_version(model_path) -> ModelVersion:
    """Read a checkpoint's recorded config and return the version that can load it.

    Only the ``config`` dict is used to decide; the weights are loaded by ``torch.load`` as part
    of reading the file, so this costs as much as loading the checkpoint once. A checkpoint
    without a ``config`` is treated as v1, the line that existed before versions.
    """
    import torch

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if isinstance(config, dict) and any(key in config for key in _V1_5_CONFIG_KEYS):
        return VERSIONS["v1.5"]
    return VERSIONS["v1"]


def get_estimator_class(task: str, model_version: Optional[str] = None, model_path=None):
    """Return the estimator class for ``task`` (``"classification"`` or ``"regression"``).

    The version is ``model_version`` if given, else detected from the checkpoint at
    ``model_path`` if given, else the default ``"v1"``. Subpackages are imported here, not at
    package import, so ``import tabldm`` never needs ``sdm``.
    """
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}.")
    if model_version is None and model_path is not None:
        version = detect_version(model_path)
    else:
        version = resolve_version(model_version)
    if version.name == "v1":
        from .v1 import TabLDMClassifier, TabLDMRegressor

        return TabLDMClassifier if task == "classification" else TabLDMRegressor
    from .v1_5 import TabLDMv15Classifier, TabLDMv15Regressor

    return TabLDMv15Classifier if task == "classification" else TabLDMv15Regressor
