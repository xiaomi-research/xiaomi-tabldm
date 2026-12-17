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

"""Private. Access the estimators via ``from tabldm import TabLDMv2Classifier``.

``estimators`` holds the scikit-learn wrappers, ``encoding`` the dtype inference and
encoding of the input frame, ``enhance`` the inference-time enhancement views,
``cat_random`` the per-member random categorical codes and ``memory`` the out-of-memory
guards.
"""

from .estimators import TabLDMv2Classifier, TabLDMv2Regressor

__all__ = [
    "TabLDMv2Classifier",
    "TabLDMv2Regressor",
]
