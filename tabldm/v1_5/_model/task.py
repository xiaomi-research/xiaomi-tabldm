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

from __future__ import annotations

from typing import TypeAlias

from tabldm.v1_5._model._utils import StrEnum
from tabldm.v1_5._model.stype import Stype, StypeLike


class Task(StrEnum):
    r"""The prediction task type.

    A task type describes the kind of target a model predicts.
    Possible values are:

    Attributes:
        classification: Binary, multi-class, or multi-label classification.
        regression: Continuous numerical prediction.
    """

    classification = "classification"
    regression = "regression"

    @classmethod
    def from_stype(cls, stype: StypeLike) -> Task:
        r"""The prediction task associated with a target semantic type.

        Args:
            stype: The target semantic type.
        """
        if stype == Stype.categorical:
            return cls.classification
        if stype == Stype.numerical:
            return cls.regression
        raise ValueError(
            f"Cannot map semantic type {str(stype)!r} to prediction task"
        )

    @property
    def stype(self) -> Stype:
        r"""The semantic type associated with a prediction task."""
        if self == Task.classification:
            return Stype.categorical
        assert self == Task.regression
        return Stype.numerical

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}.{self.name}"


TaskLike: TypeAlias = Task | str
