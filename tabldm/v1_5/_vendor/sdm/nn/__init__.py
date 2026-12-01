# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neural network modules for structured data models."""

from tabldm.v1_5._vendor.sdm.nn.rope import RotaryEmbedding
from tabldm.v1_5._vendor.sdm.nn.sinusoidal import SinusoidalEmbedding
from tabldm.v1_5._vendor.sdm.nn.mlp import ResidualMLP
from tabldm.v1_5._vendor.sdm.nn.glu import SwiGLU
from tabldm.v1_5._vendor.sdm.nn.softplus import SoftplusScale
from tabldm.v1_5._vendor.sdm.nn.rms_norm import RMSNorm
from tabldm.v1_5._vendor.sdm.nn.revin import RevIN
from tabldm.v1_5._vendor.sdm.nn.scaling import QueryScaling, QASSMax, LogScale, GatedLogScale
from tabldm.v1_5._vendor.sdm.nn.attention import SDPA, Attention, TransformerBlock
from tabldm.v1_5._vendor.sdm.nn.set_transformer import InducedTransformerBlock


__all__ = [
    "RotaryEmbedding",
    "SinusoidalEmbedding",
    "ResidualMLP",
    "SwiGLU",
    "SoftplusScale",
    "RMSNorm",
    "RevIN",
    "QueryScaling",
    "QASSMax",
    "LogScale",
    "GatedLogScale",
    "SDPA",
    "Attention",
    "TransformerBlock",
    "InducedTransformerBlock",
]
