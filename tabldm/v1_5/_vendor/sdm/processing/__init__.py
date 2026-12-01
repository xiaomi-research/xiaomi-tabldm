# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Processors for structured data tables."""

from tabldm.v1_5._vendor.sdm.processing.base import Processor, InvertibleMixin
from tabldm.v1_5._vendor.sdm.processing.ensemble import (
    EnsembleProcessor,
    EnsembleInvertibleMixin,
)
from tabldm.v1_5._vendor.sdm.processing.target import TargetAwareEnsembleProcessor
from tabldm.v1_5._vendor.sdm.processing.series import SeriesEnsembleProcessor
from tabldm.v1_5._vendor.sdm.processing.common import (
    Identity,
    Callable,
    Sequential,
    DropStypes,
    StypeDispatch,
    TaskDispatch,
    TableDispatch,
    EnsembleProcessorAdapter,
    Choice,
    ToNumerical,
    ShuffleColumns,
    SelectColumns,
)
from tabldm.v1_5._vendor.sdm.processing.numerical import (
    Cast,
    Clip,
    ClipQuantiles,
    ClipSigma,
    ImputeMean,
    ImputeConstant,
    PowerTransform,
    QuantileTransform,
    RankGaussian,
    Standardize,
    RobustScale,
    MinMaxScale,
    FlipSign,
    Asinh,
    DropConstantColumns,
    PCA,
    RandomProjection,
    Detrend,
    Interpolate,
)
from tabldm.v1_5._vendor.sdm.processing.categorical import (
    AlignCategories,
    ShuffleCategories,
    ImputeMode,
    ToOneHot,
    AddCategoryCounts,
)
from tabldm.v1_5._vendor.sdm.processing.datetime import AddCalendarFields
from tabldm.v1_5._vendor.sdm.processing.output import (
    AverageEstimators,
    Softmax,
    SortQuantiles,
    ClipNonnegative,
)
from tabldm.v1_5._vendor.sdm.processing.recipe import Recipe

__all__ = [
    "Processor",
    "InvertibleMixin",
    "EnsembleProcessor",
    "EnsembleInvertibleMixin",
    "TargetAwareEnsembleProcessor",
    "SeriesEnsembleProcessor",
    "EnsembleProcessorAdapter",
    "Identity",
    "Callable",
    "Sequential",
    "DropStypes",
    "StypeDispatch",
    "TaskDispatch",
    "TableDispatch",
    "Choice",
    "ToNumerical",
    "ShuffleColumns",
    "SelectColumns",
    "Cast",
    "Clip",
    "ClipQuantiles",
    "ClipSigma",
    "ImputeMean",
    "ImputeConstant",
    "PowerTransform",
    "QuantileTransform",
    "RankGaussian",
    "Standardize",
    "RobustScale",
    "MinMaxScale",
    "FlipSign",
    "Asinh",
    "DropConstantColumns",
    "PCA",
    "RandomProjection",
    "Detrend",
    "Interpolate",
    "AlignCategories",
    "ShuffleCategories",
    "ImputeMode",
    "ToOneHot",
    "AddCategoryCounts",
    "AddCalendarFields",
    "AverageEstimators",
    "Softmax",
    "SortQuantiles",
    "ClipNonnegative",
    "Recipe",
]
