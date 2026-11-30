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
"""Model line v1.5: Kumo backbone with a sparse-MoE feed-forward.

Importing this package does not import ``sdm``; ``fit`` does (see :mod:`._compat`).
The model layer lives in :mod:`tabldm.v1_5.model`, the estimators in :mod:`.estimators`.
"""

from .estimators import TabLDMv15Classifier, TabLDMv15Regressor

__all__ = ["TabLDMv15Classifier", "TabLDMv15Regressor"]
