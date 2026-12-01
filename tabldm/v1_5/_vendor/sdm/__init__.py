# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vendored subset of NVIDIA ``sdm`` (structured-data-models) used by TabLDM v1.5.

Modifications by Xiaomi: package renamed to ``tabldm.v1_5._vendor.sdm`` and trimmed to
the modules required by the Kumo tabular model line (see ``NOTICE`` in this directory).
"""

from tabldm.v1_5._vendor.sdm._constants import NaT
from tabldm.v1_5._vendor.sdm.stype import Stype, StypeLike, infer_stypes
from tabldm.v1_5._vendor.sdm.task import Task, TaskLike
from tabldm.v1_5._vendor.sdm.tensor import (
    VarLenTensor,
    StringTensor,
    NullableTensor,
    CategoricalTensor,
    ColumnarTensor,
    TableTensor,
)
from tabldm.v1_5._vendor.sdm.ensemble import EnsembleData, EnsembleTensor, EnsembleTable, TableLike
from tabldm.v1_5._vendor.sdm.relational import (
    Relationship,
    RelationalData,
    TaskLink,
    RelatedTables,
)
from tabldm.v1_5._vendor.sdm.processing import Recipe
import tabldm.v1_5._vendor.sdm.models as models

__version__ = "vendored"

__all__ = [
    "NaT",
    "Stype",
    "StypeLike",
    "Task",
    "TaskLike",
    "infer_stypes",
    "VarLenTensor",
    "StringTensor",
    "NullableTensor",
    "CategoricalTensor",
    "ColumnarTensor",
    "TableTensor",
    "EnsembleData",
    "EnsembleTensor",
    "EnsembleTable",
    "TableLike",
    "Relationship",
    "RelationalData",
    "TaskLink",
    "RelatedTables",
    "Recipe",
    "models",
    "__version__",
]
