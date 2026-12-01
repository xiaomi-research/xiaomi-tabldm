# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tabldm.v1_5._vendor.sdm import EnsembleTable
from tabldm.v1_5._vendor.sdm.processing import EnsembleProcessor


class TargetAwareEnsembleProcessor(EnsembleProcessor):
    r"""Base processor with access to unprocessed targets."""

    def __init__(self) -> None:
        super().__init__()
        self._target: EnsembleTable | None = None
