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

"""Triton implementations of the kernels in :mod:`.kernels` (Linux + triton only)."""


import sys
import torch
import triton
import triton.language as tl
from typing import Any, cast
from torch import Tensor


# ---- triton ----

if sys.platform != "linux":
    raise ImportError("Triton kernels are only available on Linux")


# ---- rms_norm_cast ----

@triton.jit
def _load_input(
    x_ptr,
    cos_ptr,
    sin_ptr,
    row,
    c,
    mask,
    channels: tl.constexpr,
    seq_len,
    num_heads,
) -> tl.tensor:
    offsets = row[:, None] * channels
    value = tl.load(x_ptr + offsets + c, mask=mask, other=0).to(tl.float32)
    if cos_ptr is not None:
        first = c < channels // 2
        partner = tl.where(first, c + channels // 2, c - channels // 2)
        other = tl.load(x_ptr + offsets + partner, mask=mask, other=0).to(
            tl.float32
        )
        table = (row // num_heads % seq_len)[:, None] * (channels // 2)
        table += c % (channels // 2)
        cos = tl.load(cos_ptr + table, mask=mask, other=0).to(tl.float32)
        sin = tl.load(sin_ptr + table, mask=mask, other=0).to(tl.float32)
        # Eager RoPE rounds both products and their sum in the input dtype.
        dtype = x_ptr.dtype.element_ty
        a = (value * cos).to(dtype).to(tl.float32)
        b = (other * sin).to(dtype).to(tl.float32)
        value = tl.where(first, a - b, a + b).to(dtype).to(tl.float32)
    return value


@triton.jit(do_not_specialize=["rows", "seq_len", "num_heads"])
def _rms_norm_cast_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rows,
    seq_len,
    num_heads,
    channels: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    offsets = row[:, None] * channels
    mask = row[:, None] < rows
    groups = tl.arange(0, channels // 4)[None, :]
    total = tl.full((block_rows, channels // 4), 0, tl.float32)
    for i in tl.static_range(4):
        v = _load_input(  # ty: ignore[invalid-argument-type]
            x_ptr,
            cos_ptr,
            sin_ptr,
            row,
            groups * 4 + i,
            mask,
            channels,
            seq_len,
            num_heads,
        )
        total = tl.fma(v, v, total)
    if channels == 32:
        # Preserve CUDA's shuffle order when Triton packs adjacent groups.
        for shift in tl.static_range(2, -1, -1):
            indices = tl.broadcast_to(groups ^ (1 << shift), (block_rows, 8))
            total += tl.gather(total, indices, axis=1)
        total = tl.where(groups == 0, total, 0)
    variance = tl.sum(total, 1)  # ty: ignore[invalid-argument-type]
    c = tl.arange(0, channels)[None, :]
    value = _load_input(  # ty: ignore[invalid-argument-type]
        x_ptr,
        cos_ptr,
        sin_ptr,
        row,
        c,
        mask,
        channels,
        seq_len,
        num_heads,
    )
    value *= tl.rsqrt(variance[:, None] / channels + eps)
    if weight_ptr is not None:
        value *= tl.load(weight_ptr + c).to(tl.float32)
    tl.store(out_ptr + offsets + c, value, mask=mask)


def rms_norm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    rope: tuple[Tensor, Tensor] | None,
    dtype: torch.dtype,
) -> Tensor:
    x = x.contiguous()
    if weight is not None:
        weight = weight.contiguous()
    cos, sin = (
        (None, None)
        if rope is None
        else (table.contiguous() for table in rope)
    )
    channels = x.size(-1)
    rows = x.numel() // channels
    block_rows = 8
    grid = ((rows + block_rows - 1) // block_rows,)
    out = torch.empty_like(x, dtype=dtype)
    with torch.cuda.device(x.device):
        cast(Any, _rms_norm_cast_kernel)[grid](
            x,
            weight,
            cos,
            sin,
            out,
            rows,
            x.size(-3) if rope is not None else 1,
            x.size(-2) if rope is not None else 1,
            channels,
            eps,
            block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


# ---- segment_multi_reduce ----

_NUM_STATISTICS = 5


@triton.jit
def _segment_multi_reduce_kernel(
    src_ptr,
    index_ptr,
    edge_attr_ptr,
    edge_type_ptr,
    offsets_ptr,
    output_ptr,
    num_channels: tl.constexpr,
    num_statistics: tl.constexpr,
    block_channels: tl.constexpr,
    has_edge_type: tl.constexpr,
) -> None:
    segment = tl.program_id(0)
    channels = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    channel_mask = channels < num_channels
    start = tl.load(offsets_ptr + segment)
    end = tl.load(offsets_ptr + segment + 1)

    total = tl.zeros((block_channels,), tl.float32)  # ty: ignore[invalid-argument-type]
    square_total = tl.zeros((block_channels,), tl.float32)  # ty: ignore[invalid-argument-type]
    minimum = tl.full((block_channels,), float("inf"), tl.float32)
    maximum = tl.full((block_channels,), -float("inf"), tl.float32)
    has_nan = tl.zeros((block_channels,), tl.int1)  # ty: ignore[invalid-argument-type]

    edge = start
    while edge < end:
        row = tl.load(index_ptr + edge)
        value = tl.load(
            src_ptr + row.to(tl.int64) * num_channels + channels,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        if has_edge_type:
            edge_attr_row = tl.load(edge_type_ptr + edge)
        else:
            edge_attr_row = edge
        value += tl.load(
            edge_attr_ptr
            + edge_attr_row.to(tl.int64) * num_channels
            + channels,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        total += value
        square_total += value * value
        minimum = tl.minimum(minimum, value)
        maximum = tl.maximum(maximum, value)
        has_nan |= value != value
        edge += 1

    count = end - start
    divisor = tl.maximum(count, 1)
    mean = total / divisor
    variance = square_total / divisor - mean * mean
    clamped_variance = tl.where(variance < 1e-5, 1e-5, variance)
    std = tl.where(
        variance <= 1e-5,
        0.0,
        tl.sqrt(clamped_variance),
    )
    minimum_is_inf = (minimum == float("inf")) | (minimum == -float("inf"))
    maximum_is_inf = (maximum == float("inf")) | (maximum == -float("inf"))
    minimum = tl.where(minimum_is_inf, 0.0, minimum)
    maximum = tl.where(maximum_is_inf, 0.0, maximum)
    minimum = tl.where(has_nan, float("nan"), minimum)
    maximum = tl.where(has_nan, float("nan"), maximum)

    output_offsets = (
        segment.to(tl.int64) * num_statistics * num_channels + channels
    )
    tl.store(output_ptr + output_offsets, total, mask=channel_mask)
    tl.store(
        output_ptr + output_offsets + num_channels,
        mean,
        mask=channel_mask,
    )
    tl.store(
        output_ptr + output_offsets + 2 * num_channels,
        std,
        mask=channel_mask,
    )
    tl.store(
        output_ptr + output_offsets + 3 * num_channels,
        minimum,
        mask=channel_mask,
    )
    tl.store(
        output_ptr + output_offsets + 4 * num_channels,
        maximum,
        mask=channel_mask,
    )


def segment_multi_reduce(
    src: Tensor,
    index: Tensor,
    edge_attr: Tensor,
    offsets: Tensor,
    edge_type: Tensor | None = None,
) -> Tensor:
    src = src.contiguous()
    index = index.contiguous()
    edge_attr = edge_attr.contiguous()
    offsets = offsets.contiguous()
    if edge_type is not None:
        edge_type = edge_type.contiguous()
    if edge_type is None and edge_attr.shape != (
        index.numel(),
        src.size(1),
    ):
        raise ValueError(
            "edge_attr must have shape (index.numel(), src.size(1))"
        )
    if edge_type is not None and (
        edge_attr.dim() != 2
        or edge_attr.size(1) != src.size(1)
        or edge_type.numel() != index.numel()
    ):
        raise ValueError(
            "edge_type must match index and edge_attr must have "
            "src.size(1) columns"
        )

    shape = (offsets.numel() - 1, _NUM_STATISTICS, src.size(1))
    output = src.new_empty(shape)
    if shape[0] == 0 or shape[2] == 0:
        return output

    block_channels = min(
        triton.next_power_of_2(shape[2]),  # ty: ignore[invalid-argument-type]
        512,
    )
    if block_channels >= 256:
        num_warps = 8
    elif block_channels >= 128:
        num_warps = 4
    else:
        num_warps = 1
    grid = (
        shape[0],
        triton.cdiv(  # ty: ignore[invalid-argument-type]
            shape[2], block_channels
        ),
    )
    with torch.cuda.device(src.device):
        cast(Any, _segment_multi_reduce_kernel)[grid](
            src,
            index,
            edge_attr,
            edge_type if edge_type is not None else index,
            offsets,
            output,
            num_channels=shape[2],
            num_statistics=shape[1],
            block_channels=block_channels,
            num_warps=num_warps,
            has_edge_type=edge_type is not None,
        )
    return output
