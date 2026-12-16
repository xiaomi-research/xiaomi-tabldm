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

from collections.abc import Callable

from tabldm.v1_5._model.preprocess_core import Processor
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.tensor_table import TableTensor


class Callable(Processor):
    """Adapt a stateless callable to the :class:`Processor` interface."""

    handles_stypes = tuple(Stype)
    requires_fit = False

    def __init__(self, function: Callable[[TableTensor], TableTensor]) -> None:
        super().__init__()
        self.function = function

    def _transform(self, table: TableTensor) -> TableTensor:
        return self.function(table)

    def __repr__(self, *, indent: int = 0) -> str:
        name = getattr(
            self.function,
            "__name__",
            self.function.__class__.__name__,
        )
        return f"{' ' * indent}{self.__class__.__name__}({name})"
