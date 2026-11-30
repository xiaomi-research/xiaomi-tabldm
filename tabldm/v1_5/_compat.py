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
"""Locate and check the optional ``sdm`` dependency of the v1.5 model line.

v1.5 subclasses NVIDIA's ``sdm`` (structured-data-models, Apache-2.0) Kumo modules, which
are not bundled with this package. ``sdm`` needs Python 3.11 or newer (it uses
``enum.StrEnum``). If it is a source checkout rather than an installed package, point
``TABLDM_SDM_ROOT`` at the directory that contains the ``sdm`` folder.
"""

from __future__ import annotations

import importlib
import os
import sys

_HINT = (
    "The v1.5 model line needs NVIDIA's `sdm` (structured-data-models) package, which is not "
    "bundled with Xiaomi-TabLDM. Install it, or set TABLDM_SDM_ROOT to the directory that "
    "contains the `sdm` folder. sdm requires Python >= 3.11."
)


def ensure_sdm() -> None:
    """Import ``sdm`` or raise an ``ImportError`` that says what to do."""
    root = os.environ.get("TABLDM_SDM_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        importlib.import_module("sdm")
    except ImportError as error:
        if sys.version_info < (3, 11):
            raise ImportError(
                f"{_HINT} This interpreter is Python {sys.version_info.major}.{sys.version_info.minor}."
            ) from error
        raise ImportError(f"{_HINT} ({error})") from error
