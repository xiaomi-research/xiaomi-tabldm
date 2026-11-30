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
"""Xiaomi TabLDM — inference-only build.

This package contains only the default-mode inference path for the TabLDM
tabular foundation model: load a checkpoint and run ``fit`` / ``predict`` /
``predict_proba``. Training, prior-data generation, fine-tuning, forecasting,
unsupervised, and SHAP extras are intentionally excluded.

Public estimators are imported eagerly so that ``from tabldm import
TabLDMClassifier`` works out of the box.

Model versions, one subpackage each: ``tabldm.v1`` (``TabLDMClassifier`` / ``TabLDMRegressor``,
the default) and ``tabldm.v1_5`` (``TabLDMv15Classifier`` / ``TabLDMv15Regressor``, which needs
the optional ``sdm`` package at ``fit`` time only). ``get_estimator_class(task, model_version,
model_path)`` picks one by name or from a checkpoint; see ``tabldm.version``.
"""

import importlib
import sys

from .v1 import InferenceConfig, TabLDMClassifier, TabLDMRegressor
from .v1_5 import TabLDMv15Classifier, TabLDMv15Regressor
from .version import DEFAULT_VERSION, VERSIONS, detect_version, get_estimator_class
from .__about__ import __version__

# Before the version subpackages existed, v1 lived at ``tabldm._model`` and ``tabldm._sklearn``.
# Estimators pickled by ``save()`` record those module paths, so keep them importable.
for _legacy, _current in (("_model", "v1._model"), ("_sklearn", "v1._sklearn")):
    _pkg = importlib.import_module(f"{__name__}.{_current}")
    sys.modules[f"{__name__}.{_legacy}"] = _pkg
    for _name in list(sys.modules):
        if _name.startswith(_pkg.__name__ + "."):
            sys.modules[f"{__name__}.{_legacy}" + _name[len(_pkg.__name__):]] = sys.modules[_name]

__all__ = [
    "TabLDMClassifier",
    "TabLDMRegressor",
    "TabLDMv15Classifier",
    "TabLDMv15Regressor",
    "InferenceConfig",
    "get_estimator_class",
    "detect_version",
    "VERSIONS",
    "DEFAULT_VERSION",
]
