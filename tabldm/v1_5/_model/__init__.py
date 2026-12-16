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

"""v1.5 model layer.

Everything lives in this one flat package (no sub-directories):

* TabLDM's modules: :mod:`.config`, :mod:`.encoder`, :mod:`.moe`, :mod:`.recipe` and
  :mod:`.wrapper`.
* The network and its building blocks: :mod:`.tabular_model`, :mod:`.icl_model`,
  :mod:`.layers`, :mod:`.attention`, :mod:`.cell_embedding`, :mod:`.kernels` and
  :mod:`.kernels_triton`.
* The data layer: ``tensor_*`` (tensor containers), ``preprocess_*`` (column processors),
  :mod:`.relational`, :mod:`.ensemble`, :mod:`.cache`, :mod:`.stype` and :mod:`.task`.

Parts of these modules are derived from third-party Apache-2.0 / BSD code; see ``NOTICE`` in this
directory.

The names below re-export the public API, so the estimators can write
``from tabldm.v1_5._model import Stype, TableTensor``. They are resolved on first access
(:pep:`562`): importing a submodule such as :mod:`.kernels` does not pull the tensor
containers, and with them ``pyarrow``, into memory.
"""

from importlib import import_module

_LAZY: dict[str, str] = {
    "NaT": "_utils",
    "Stype": "stype",
    "StypeLike": "stype",
    "infer_stypes": "stype",
    "Task": "task",
    "TaskLike": "task",
    "VarLenTensor": "tensor_var_len",
    "StringTensor": "tensor_string",
    "NullableTensor": "tensor_nullable",
    "CategoricalTensor": "tensor_categorical",
    "ColumnarTensor": "tensor_columnar",
    "TableTensor": "tensor_table",
    "EnsembleData": "ensemble",
    "EnsembleTensor": "ensemble",
    "EnsembleTable": "ensemble",
    "TableLike": "ensemble",
    "Relationship": "relational",
    "RelationalData": "relational",
    "TaskLink": "relational",
    "RelatedTables": "relational",
    "Recipe": "preprocess_core",
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
