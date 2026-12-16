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

"""Attention / normalization / segment-reduce kernels with portable fallbacks."""


import torch
import torch.nn.functional as F
from collections.abc import Callable
from typing import TypeAlias, Any
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true


from tabldm.v1_5._model._utils import _split_tensor


# ---- segment_multi_reduce ----

_SegmentMultiReduce: TypeAlias = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor | None],
    Tensor,
]

_triton_segment_multi_reduce: _SegmentMultiReduce | None = None
try:
    from tabldm.v1_5._model.kernels_triton import (
        segment_multi_reduce as _triton_segment_multi_reduce_impl,
    )
except ImportError:
    pass
else:
    _triton_segment_multi_reduce = _triton_segment_multi_reduce_impl


def _eager_segment_multi_reduce(
    src: Tensor,
    index: Tensor,
    edge_attr: Tensor,
    offsets: Tensor,
    edge_type: Tensor | None = None,
) -> Tensor:
    if edge_type is not None:
        edge_attr = edge_attr[edge_type]
    values = src[index]
    if src.dtype in {torch.float16, torch.bfloat16}:
        values = values.float() + edge_attr.float()
    else:
        values = values + edge_attr
    total = torch.segment_reduce(
        values,
        offsets=offsets,
        reduce="sum",
        unsafe=True,
        initial=0,
    )
    mean = total / offsets.diff().clamp(min=1).unsqueeze(1)
    variance = (
        torch.segment_reduce(
            values.square(),
            offsets=offsets,
            reduce="mean",
            unsafe=True,
            initial=0,
        )
        - mean.square()
    )
    std = torch.where(
        variance <= 1e-5,
        0.0,
        variance.clamp(min=1e-5).sqrt(),
    )
    minimum = torch.segment_reduce(
        values,
        offsets=offsets,
        reduce="min",
        unsafe=True,
    )
    maximum = torch.segment_reduce(
        values,
        offsets=offsets,
        reduce="max",
        unsafe=True,
    )
    minimum = torch.where(minimum.isinf(), 0.0, minimum)
    maximum = torch.where(maximum.isinf(), 0.0, maximum)
    return torch.stack(
        (
            total,
            mean,
            std,
            minimum,
            maximum,
        ),
        dim=1,
    ).to(src.dtype)


def segment_multi_reduce(
    src: Tensor,
    index: Tensor,
    edge_attr: Tensor,
    offsets: Tensor,
    edge_type: Tensor | None = None,
) -> Tensor:
    edge_attr_matches = (
        edge_attr.shape == (index.numel(), src.size(1))
        if edge_type is None
        else (
            edge_attr.dim() == 2
            and edge_attr.size(1) == src.size(1)
            and edge_type.numel() == index.numel()
        )
    )
    if (
        _triton_segment_multi_reduce is not None
        and not (
            (src.requires_grad or edge_attr.requires_grad)
            and torch.is_grad_enabled()
        )
        and src.is_cuda
        and src.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and edge_attr.dtype == src.dtype
        and (
            edge_type is None
            or (
                edge_type.device == src.device
                and edge_type.dtype in {torch.int32, torch.int64}
            )
        )
        and index.device == src.device
        and edge_attr.device == src.device
        and offsets.device == src.device
        and index.dtype in {torch.int32, torch.int64}
        and offsets.dtype in {torch.int32, torch.int64}
        and edge_attr_matches
    ):
        return _triton_segment_multi_reduce(
            src,
            index,
            edge_attr,
            offsets,
            edge_type,
        )
    return _eager_segment_multi_reduce(
        src,
        index,
        edge_attr,
        offsets,
        edge_type,
    )


# ---- rms_norm_cast ----

_RMSNormCast: TypeAlias = Callable[
    [Tensor, Tensor | None, float, tuple[Tensor, Tensor] | None, torch.dtype],
    Tensor,
]

_triton_rms_norm_cast: _RMSNormCast | None = None
try:
    from tabldm.v1_5._model.kernels_triton import rms_norm_cast as _triton_rms_norm_cast_impl
except ImportError:
    pass
else:
    _triton_rms_norm_cast = _triton_rms_norm_cast_impl


def rms_norm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    rope: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Apply RMSNorm over the last dimension and cast to the autocast dtype.

    The output uses the autocast dtype of the input device while autocast is
    enabled, and the input dtype otherwise.

    Args:
        x: Input tensor with shape ``[..., C]``, where ``C`` is the number
            of channels.
        weight: Scale tensor with shape ``[C]``, or ``None`` for no scaling.
        eps: Constant added to the mean square before normalization.
        rope: Optional cosine and sine tables with shape ``[S, C // 2]``
            for split-half rotary embeddings. The input then has shape
            ``[..., S, H, C]``, where ``S`` is the sequence length and ``H``
            is the number of heads. Rotation rounds in the input dtype.
    """
    out_dtype = (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    if (
        _triton_rms_norm_cast is not None
        and x.is_cuda
        and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and x.size(-1) in {32, 64, 128, 256, 512}
        and (
            weight is None
            or (
                weight.dtype in {torch.float16, torch.bfloat16, torch.float32}
                and weight.device == x.device
                and weight.shape == x.shape[-1:]
            )
        )
        and (
            rope is None
            or (
                x.dim() >= 3
                and all(
                    table.shape == (x.size(-3), x.size(-1) // 2)
                    and table.dtype == x.dtype
                    and table.device == x.device
                    for table in rope
                )
            )
        )
        and x.numel() > 0
        and not (
            (
                x.requires_grad
                or (weight is not None and weight.requires_grad)
                or (
                    rope is not None
                    and any(table.requires_grad for table in rope)
                )
            )
            and torch.is_grad_enabled()
        )
    ):
        return _triton_rms_norm_cast(x, weight, eps, rope, out_dtype)
    if rope is not None:
        cos, sin = (table.unsqueeze(-2) for table in rope)
        x1, x2 = x.chunk(2, dim=-1)
        x = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return F.rms_norm(x, (x.size(-1),), weight, eps).to(out_dtype)


# ---- flash_attention ----

_flash_attn_varlen_func: Callable[..., Tensor] | None = None


def load_flash_attention() -> None:
    """Import FlashAttention-3 once, outside any compiled region.

    ``torch.compile`` then traces the already bound function, whose
    FlashAttention-3 3.0 kernels are registered ``torch.library`` operators
    with fake implementations, instead of an import statement.
    """
    global _flash_attn_varlen_func
    from flash_attn_interface import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
        flash_attn_varlen_func,
    )

    _flash_attn_varlen_func = flash_attn_varlen_func


def flash_attention(
    query: Tensor,  # [B, Q, Hq, D]
    key: Tensor,  # [B, K, Hkv, D]
    value: Tensor,  # [B, K, Hkv, D]
    *,
    lengths: Tensor | None,
    scale: float | None,
) -> Tensor:
    if _flash_attn_varlen_func is None:
        load_flash_attention()
    flash_attn_varlen_func = _flash_attn_varlen_func
    assert flash_attn_varlen_func is not None

    # Match SDPA's autocast policy after FP32 query/key normalization.
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)

    # FA3's backward preprocessing uses CUDA grid.z for the batch axis.
    outputs = []
    for start in range(0, query.size(0), 65_535):
        q = query[start : start + 65_535]
        k = key[start : start + 65_535]
        v = value[start : start + 65_535]
        used = (
            None
            if lengths is None
            else lengths[start : start + 65_535].contiguous()
        )
        if used is not None:
            # Masking zeroes the gradients of padded keys and values.
            valid = torch.arange(k.size(1), device=k.device) < used[:, None]
            k = k.masked_fill(~valid[..., None, None], 0)
            v = v.masked_fill(~valid[..., None, None], 0)
        cu = torch.arange(q.size(0) + 1, dtype=torch.int32, device=q.device)
        out = flash_attn_varlen_func(
            q=q.flatten(0, 1).contiguous(),
            k=k.flatten(0, 1).contiguous(),
            v=v.flatten(0, 1).contiguous(),
            cu_seqlens_q=cu * q.size(1),
            cu_seqlens_k=cu * k.size(1),
            seqused_k=used,
            max_seqlen_q=q.size(1),
            max_seqlen_k=k.size(1),
            softmax_scale=scale,
        )
        out = out[0] if isinstance(out, tuple) else out
        outputs.append(out.view(*q.shape[:-1], value.size(-1)))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _sdpa(
    query: Tensor,  # [B, Hq, Q, C]
    key: Tensor,  # [B, Hkv, KV, C]
    value: Tensor,  # [B, Hkv, KV, C]
    attn_mask: Tensor | None,  # [B, Hq, Q, KV]
    dropout_p: float,
    enable_gqa: bool,
    is_causal: bool,
    scale: float | None,
) -> Tensor:  # [B, Q, Hq, C]
    # CUDA attention kernels accept at most 65,535 batch entries per call.
    queries = _split_tensor(query, 65_535, dim=0)
    masks = (
        (None,) * len(queries)
        if attn_mask is None
        else _split_tensor(attn_mask, 65_535, dim=0)
    )
    outs = []
    for chunk_query, chunk_key, chunk_value, chunk_mask in zip(
        queries,
        _split_tensor(key, 65_535, dim=0),
        _split_tensor(value, 65_535, dim=0),
        masks,
        strict=True,
    ):
        out = F.scaled_dot_product_attention(
            query=chunk_query,
            key=chunk_key,
            value=chunk_value,
            attn_mask=chunk_mask,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )
        outs.append(out.transpose(-3, -2))
    return outs[0] if len(outs) == 1 else torch.cat(outs)


@torch.library.custom_op("tabldm::sdpa", mutates_args=())
def _sdpa_operator(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None,
    dropout_p: float,
    enable_gqa: bool,
    is_causal: bool,
    scale: float | None,
) -> Tensor:
    """Run `_sdpa` as one operator that `torch.compile` does not trace.

    Tracing its loop would recompile whenever the number of slices changes.
    """
    # Compiled code expects a contiguous output, as the fake below declares.
    return _sdpa(
        query, key, value, attn_mask, dropout_p, enable_gqa, is_causal, scale
    ).contiguous()


@_sdpa_operator.register_fake
def _sdpa_operator_fake(
    query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
) -> Tensor:
    return query.new_empty(
        (query.size(0), query.size(2), query.size(1), value.size(-1))
    )


def sdpa(
    query: Tensor,  # [B, Hq, Q, C]
    key: Tensor,  # [B, Hkv, KV, C]
    value: Tensor,  # [B, Hkv, KV, C]
    attn_mask: Tensor | None,  # [B, Hq, Q, KV]
    dropout_p: float,
    enable_gqa: bool,
    is_causal: bool,
    scale: float | None,
) -> Tensor:  # [B, Q, Hq, C]
    # The operator avoids a recompile when the number of slices changes.
    # It has no gradients, and a batch known to need no slicing skips it.
    kernel = _sdpa
    if not torch.is_grad_enabled() and not statically_known_true(
        query.size(0) <= 65_535
    ):
        kernel = _sdpa_operator
        device_type = query.device.type
        if torch.is_autocast_enabled(device_type):
            # Compiled code skips autocast inside the operator, so convert the
            # inputs here. Autocast never converts float64 or boolean tensors.
            dtype = torch.get_autocast_dtype(device_type)
            kept = (torch.float64, torch.bool)
            query, key, value = (
                x if x.dtype in kept else x.to(dtype)
                for x in (query, key, value)
            )
            if attn_mask is not None and attn_mask.dtype not in kept:
                attn_mask = attn_mask.to(dtype)
    return kernel(
        query, key, value, attn_mask, dropout_p, enable_gqa, is_causal, scale
    )
