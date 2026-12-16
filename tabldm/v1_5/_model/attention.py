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

"""Attention backend dispatcher, attention modules, transformer block and set transformer."""


from __future__ import annotations


import abc
import math
import torch
import torch.nn.functional as F
from typing import cast, Any, Literal, overload
from torch import Tensor
from torch.nn import Linear, Parameter


from tabldm.v1_5._model._utils import chunk_memory_limit
from tabldm.v1_5._model.cache import QuantizedTensor, KVCacheDType, KVCacheEntry
from tabldm.v1_5._model.kernels import flash_attention, sdpa
from tabldm.v1_5._model.layers import QueryScaling


class AttentionBackend(abc.ABC):
    r"""Base class for attention kernels of an attention layer."""

    @abc.abstractmethod
    def supports(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        r"""Returns whether this backend can compute the attention call.

        Args:
            query: Queries with shape ``[B, Q, Hq, C]``.
            key: Keys with shape ``[B, KV, Hkv, C]``.
            value: Values with shape ``[B, KV, Hkv, Cv]``.
            attn_mask: Boolean or additive attention mask broadcastable to
                ``[B, Hq, Q, KV]``. ``None`` if ``seqused_key_value`` is given.
            seqused_key_value: Valid key/value lengths with shape ``[B]``.
            is_causal: Whether to apply an upper-left causal mask.
            dropout_p: Attention dropout probability.
            scale: Attention score multiplier. ``None`` uses
                ``1 / sqrt(C)``.
        """

    @abc.abstractmethod
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> Tensor:
        r"""Returns the attention output with shape ``[B, Q, Hq, Cv]``."""


class TorchAttentionBackend(AttentionBackend):
    r"""Attention backend using PyTorch's scaled dot-product attention."""

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return isinstance(key, Tensor) and isinstance(value, Tensor)

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, Cv]
        *,
        attn_mask: Tensor | None,  # [B, Hq, Q, KV]
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> Tensor:  # [B, Q, Hq, Cv]
        key, value = cast(Tensor, key), cast(Tensor, value)
        if seqused_key_value is not None:
            key_index = torch.arange(key.size(-3), device=key.device)
            attn_mask = key_index < seqused_key_value[:, None]  # [B, KV]
            attn_mask = attn_mask[:, None, None, :].expand(
                -1, -1, query.size(-3), -1
            )  # [B, 1, Q, KV]

        enable_gqa = False
        if query.size(-2) != key.size(-2):
            enable_gqa = True

        return sdpa(
            query=query.transpose(-3, -2),  # [B, Hq, Q, C]
            key=key.transpose(-3, -2),  # [B, Hkv, KV, C]
            value=value.transpose(-3, -2),  # [B, Hkv, KV, Cv]
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )


class FlashAttention3Backend(AttentionBackend):
    r"""Attention backend using FlashAttention-3 on Hopper GPUs.

    It requires FP16/BF16 inputs and declines general masks, causal
    attention, and attention dropout.
    """

    def supports(  # noqa: D102
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> bool:
        return (
            isinstance(key, Tensor)
            and isinstance(value, Tensor)
            and attn_mask is None
            and not is_causal
            and dropout_p == 0.0
        )

    def forward(  # noqa: D102
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
    ) -> Tensor:  # [B, Q, Hq, C]
        return flash_attention(
            query=query,
            key=cast(Tensor, key),
            value=cast(Tensor, value),
            lengths=seqused_key_value,
            scale=scale,
        )


# ---- attention ----

class SDPA(torch.nn.Module):
    r"""Scaled Dot-Product Attention (SDPA).

    This module wraps :func:`torch.nn.functional.scaled_dot_product_attention`
    and extends it by arbitrary batch dimensions, optional inference-time
    batch chunking, query-scaling, and padding support for key/value pairs.

    Args:
        num_query_heads: The number of query attention heads.
        num_key_value_heads: The number of key/value attention heads.
            Setting this below ``num_query_heads`` enables grouped-query
            attention (GQA); setting it to ``1`` enables multi-query attention
            (MQA). Must divide ``num_query_heads``. Defaults to
            ``num_query_heads`` (standard multi-head attention).
        query_scaling: Query scaling module to scale projected query heads
            before scaled dot-product attention, *e.g.*, :class:`QASSMax`.
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses the default value of ``1 / sqrt(channels)``.
        dropout: Attention dropout probability.
        backend: ``"torch"`` (default) or ``"fa3"`` for FlashAttention-3 on
            Hopper with FP16/BF16 inputs.
    """

    def __init__(
        self,
        num_query_heads: int,
        num_key_value_heads: int | None = None,
        query_scaling: QueryScaling | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        backend: Literal["torch", "fa3"] = "torch",
    ) -> None:
        super().__init__()
        if num_key_value_heads is None:
            num_key_value_heads = num_query_heads
        if num_query_heads % num_key_value_heads != 0:
            raise ValueError(
                f"`num_query_heads` ({num_query_heads}) must be divisible by "
                f"`num_key_value_heads` ({num_key_value_heads})"
            )

        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.query_scaling = query_scaling
        self.scale = scale
        self.dropout = dropout

        self.backend: AttentionBackend
        if backend == "torch":
            self.backend = TorchAttentionBackend()
        elif backend == "fa3":
            self.backend = FlashAttention3Backend()
        else:
            raise AssertionError(f"Unknown attention backend {backend!r}.")

    def forward(
        self,
        query: Tensor,  # [..., Q, Hq, C]
        key: Tensor,  # [..., KV, Hkv, C]
        value: Tensor,  # [..., KV, Hkv, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        *,
        is_causal: bool = False,
    ) -> Tensor:  # [..., Q, Hq, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, Hq, C]``.
                ``Q`` is the query sequence length, ``Hq`` is the number of
                query attention heads (``num_query_heads``), and ``C`` is the
                channels per head.
            key: The key tensor with shape ``[..., KV, Hkv, C]``.
                ``KV`` is the key/value sequence length and ``Hkv`` is the
                number of key/value heads (``num_key_value_heads``).
            value: The value tensor with shape ``[..., KV, Hkv, C]``.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            is_causal: Apply an upper-left causal attention mask.

        Returns:
            Tensor with shape ``[..., Q, Hq, C]``.
        """
        if query.numel() == 0:
            return query

        if attn_mask is not None and seqused_key_value is not None:
            raise ValueError(
                "Cannot pass both `attn_mask` and `seqused_key_value`"
            )

        if (
            seqused_key_value is not None
            and seqused_key_value.dtype != torch.int32
        ):
            raise ValueError("`seqused_key_value` must have dtype torch.int32")

        batch_shapes = [query.size()[:-3], key.size()[:-3], value.size()[:-3]]
        if seqused_key_value is not None:
            batch_shapes.append(seqused_key_value.size())
        if attn_mask is not None:
            batch_shapes.append(attn_mask.size()[:-3])
        batch_shape = torch.broadcast_shapes(*batch_shapes)

        if self.query_scaling is not None:
            if attn_mask is not None and attn_mask.dtype != torch.bool:
                raise ValueError(
                    "Query scaling requires boolean attention mask"
                )
            if attn_mask is not None and attn_mask.size(-3) != 1:
                raise ValueError(
                    "Per-head `attn_mask` is not supported with query scaling"
                )
            if seqused_key_value is not None:
                key_len = seqused_key_value.unsqueeze(-1)
            elif attn_mask is not None and attn_mask.size(-1) > 1:
                key_len = attn_mask.sum(dim=-1).squeeze(-2)
            else:
                key_len = key.size(-3)
            query = self.query_scaling(query, key_len=key_len)

        # Broadcast and flatten batch dimensions => [B, S, H, C].
        query_size = query.size()[-3:]
        key_size = key.size()[-3:]
        value_size = value.size()[-3:]

        # FlashAttention rejects empty batches before PyTorch 2.10.
        if key_size[0] == 0 or 0 in batch_shape:
            out = query.new_zeros(
                batch_shape + query_size[:-1] + value_size[-1:]
            )
            if torch.is_grad_enabled():
                # Summing an empty slice gives zero and keeps backward working.
                for tensor in (query, key, value, attn_mask):
                    if tensor is not None and tensor.requires_grad:
                        out = out + tensor[..., :0, :, :].sum()
            return out

        if (  # Softmax over a single key is one, so skip SDPA:
            key_size[0] == 1
            and (attn_mask is None or attn_mask.dtype == torch.bool)
            and seqused_key_value is None
            and not torch.is_grad_enabled()
            and (not self.training or self.dropout == 0.0)
        ):
            out = value
            if query_size[-2] != value_size[-2]:
                out = out.repeat_interleave(
                    query_size[-2] // value_size[-2],
                    dim=-2,
                )
            out = out.expand(batch_shape + query_size[:-1] + value_size[-1:])
            if attn_mask is not None:
                out = out.masked_fill(~attn_mask.transpose(-3, -2), 0.0)
            return out

        query = query.expand(batch_shape + query_size).reshape(-1, *query_size)
        key = key.expand(batch_shape + key_size).reshape(-1, *key_size)
        value = value.expand(batch_shape + value_size).reshape(-1, *value_size)

        if attn_mask is not None:
            attn_mask = attn_mask.expand(batch_shape + attn_mask.size()[-3:])
            attn_mask = attn_mask.reshape(-1, *attn_mask.size()[-3:])
        if seqused_key_value is not None:
            seqused_key_value = seqused_key_value.expand(batch_shape).reshape(
                -1
            )

        kwargs: dict[str, Any] = {
            "attn_mask": attn_mask,  # [B, Hq, Q, KV]
            "seqused_key_value": seqused_key_value,  # [B]
            "is_causal": is_causal,
            "dropout_p": self.dropout if self.training else 0.0,
            "scale": self.scale,
        }
        backend = self.backend
        if not backend.supports(query, key, value, **kwargs):
            raise RuntimeError(
                f"{type(backend).__name__} does not support this SDPA call."
            )

        out = backend.forward(query, key, value, **kwargs)
        return out.view(batch_shape + out.size()[-3:])  # [..., Q, Hq, C]


class Attention(torch.nn.Module):
    r"""Multi-head attention layer with grouped-query attention support.

    This module owns the query, key, value, and output projections.
    It performs self-attention when ``key_value`` is omitted and
    cross-attention when ``key_value`` is given.

    Args:
        channels: The number of input and output channels.
        num_query_heads: The number of query attention heads.
            ``channels`` must be divisible by ``num_query_heads``.
        num_key_value_heads: The number of key/value attention heads.
            Setting this below ``num_query_heads`` enables grouped-query
            attention (GQA); setting it to ``1`` enables multi-query attention
            (MQA). Must divide ``num_query_heads``. Defaults to
            ``num_query_heads`` (standard multi-head attention).
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention.
        query_scaling: Query scaling module to scale projected query heads
            before scaled dot-product attention, *e.g.*, :class:`QASSMax`.
        gate: Multiplicative output gate computed from unprojected queries.
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses ``1 / sqrt(channels_per_head)``.
        dropout: Attention dropout probability.
        bias: If set to ``False``, the module will not learn an additive bias.
    """

    def __init__(
        self,
        channels: int,
        num_query_heads: int,
        num_key_value_heads: int | None = None,
        query_transform: torch.nn.Module | None = None,
        key_transform: torch.nn.Module | None = None,
        query_scaling: QueryScaling | None = None,
        gate: torch.nn.Module | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_key_value_heads is None:
            num_key_value_heads = num_query_heads
        if channels % num_query_heads != 0:
            raise ValueError(
                f"`channels` ({channels}) must be divisible by "
                f"`num_query_heads` ({num_query_heads})"
            )

        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = channels // num_query_heads
        # Query projection spans all channels; key/value span fewer heads.
        self.q_dim = num_query_heads * self.head_dim  # == channels
        self.kv_dim = num_key_value_heads * self.head_dim

        self.qkv_lin = Linear(
            channels, self.q_dim + 2 * self.kv_dim, bias=bias, **factory_kwargs
        )
        self.query_transform = query_transform
        self.key_transform = key_transform
        self.sdpa = SDPA(
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            query_scaling=query_scaling,
            scale=scale,
            dropout=dropout,
        )
        self.gate = gate
        self.out_lin = Linear(channels, channels, bias=bias, **factory_kwargs)

        torch.nn.init.zeros_(self.out_lin.weight)
        if self.out_lin.bias is not None:
            torch.nn.init.zeros_(self.out_lin.bias)

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True],
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: The key/value tensor with shape ``[..., KV, C]`` or
                precomputed key/value projections as a
                ``KVCacheEntry``.
                ``KV`` is the key/value sequence length.
                If omitted, ``query`` is used for self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                ``Hq`` is the number of query heads.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Key positions with shape ``[..., KV]`` passed to
                ``key_transform``.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the computed key and value
                projections alongside the attention output.
            kv_cache_dtype: The storage dtype of the returned key and value
                projections. Attention uses the stored values, as when
                replaying them.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``.
            Otherwise, a tuple of the output tensor and a
            ``KVCacheEntry``.
        """
        gate = self.gate(query) if self.gate is not None else None

        if key_value is None and key_pos is None:
            key_pos = query_pos

        if isinstance(key_value, KVCacheEntry):
            query = F.linear(
                query,
                weight=self.qkv_lin.weight[: self.q_dim],
                bias=self.qkv_lin.bias[: self.q_dim]
                if self.qkv_lin.bias is not None
                else None,
            )
            # TODO: Attention backend should decide whether to dequantize.
            key, value = key_value.dequantize(query.dtype)
            if key.dtype != query.dtype or value.dtype != query.dtype:
                raise ValueError(
                    f"Key/value projections were cached under dtypes "
                    f"'{key.dtype}'/'{value.dtype}' but "
                    f"the query has dtype '{query.dtype}'"
                )
        elif key_value is None:
            query, key, value = self.qkv_lin(query).split(
                [self.q_dim, self.kv_dim, self.kv_dim], dim=-1
            )
        else:
            sections = [self.q_dim, 2 * self.kv_dim]
            q_weight, kv_weight = self.qkv_lin.weight.split(sections, dim=0)
            q_bias = kv_bias = None
            if self.qkv_lin.bias is not None:
                q_bias, kv_bias = self.qkv_lin.bias.split(sections, dim=0)
            query = F.linear(query, q_weight, q_bias)
            key, value = F.linear(key_value, kv_weight, kv_bias).chunk(2, -1)

        # [..., S, C] -> [..., S, H, C // H], with separate query/kv heads.
        query = query.unflatten(-1, [self.num_query_heads, self.head_dim])
        if not isinstance(key_value, KVCacheEntry):
            key = key.unflatten(-1, [self.num_key_value_heads, self.head_dim])
            value = value.unflatten(
                -1, [self.num_key_value_heads, self.head_dim]
            )

        if self.query_transform is not None:
            if query_pos is None:
                query = self.query_transform(query)
            else:
                query = self.query_transform(query, pos=query_pos)

        if (
            not isinstance(key_value, KVCacheEntry)
            and self.key_transform is not None
        ):
            if key_pos is None:
                key = self.key_transform(key)
            else:
                key = self.key_transform(key, pos=key_pos)

        entry: KVCacheEntry | None = None
        if return_key_value:
            # CUDA autocast runs RMSNorm in fp32, so cast explicitly before
            # caching: https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/autocast_mode.h#L875
            entry = KVCacheEntry(key=key.to(value.dtype), value=value)
            if kv_cache_dtype is not None:
                entry = KVCacheEntry(
                    key=kv_cache_dtype.quantize(entry.key),
                    value=kv_cache_dtype.quantize(entry.value),
                )
            entry = entry._apply_tensor(lambda tensor: tensor.contiguous())
            # TODO: Attention backend should decide whether to dequantize.
            key, value = entry.dequantize(value.dtype)

        out = self.sdpa(
            query=query,  # [..., Q, Hq, C // Hq]
            key=key,  # [..., KV, Hkv, C // Hq]
            value=value,  # [..., KV, Hkv, C // Hq]
            seqused_key_value=seqused_key_value,  # [...]
            attn_mask=attn_mask,  # [..., Hq, Q, KV]
            is_causal=is_causal,
        )  # [..., Q, Hq, C // Hq]

        out = out.flatten(-2, -1)  # [..., Q, C]
        if gate is not None:
            out = out * gate
        out = self.out_lin(out)  # [..., Q, C]
        if entry is not None:
            return out, entry
        return out


class TransformerBlock(torch.nn.Module):
    r"""Transformer block with normalization and feedforward residual modules.

    Args:
        channels: The number of input and output channels.
        num_query_heads: The number of query attention heads.
        mlp: Feedforward module applied after the attention residual.
        num_key_value_heads: The number of key/value attention heads.
            Defaults to ``num_query_heads`` (standard multi-head attention).
        query_norm: Normalization applied to query inputs before attention.
        key_value_norm: Normalization applied to key/value inputs before
            attention.
        post_attn_norm: Normalization applied to the attention output before
            its residual addition.
        query_transform: Transformation applied to projected query heads before
            scaled dot-product attention.
        key_transform: Transformation applied to projected key heads before
            scaled dot-product attention.
        query_scaling: Query scaling module to scale projected query heads
            before scaled dot-product attention, *e.g.*, :class:`QASSMax`.
        gate: Multiplicative output gate computed from unprojected queries.
        scale: Scaling factor passed to
            :func:`torch.nn.functional.scaled_dot_product_attention`.
            ``None`` uses ``1 / sqrt(channels_per_head)``.
        dropout: Attention dropout probability.
        bias: If set to ``False``, the module will not learn an additive bias.
    """

    def __init__(
        self,
        channels: int,
        num_query_heads: int,
        mlp: torch.nn.Module | None,
        num_key_value_heads: int | None = None,
        query_norm: torch.nn.Module | None = None,
        key_value_norm: torch.nn.Module | None = None,
        post_attn_norm: torch.nn.Module | None = None,
        query_transform: torch.nn.Module | None = None,
        key_transform: torch.nn.Module | None = None,
        query_scaling: QueryScaling | None = None,
        gate: torch.nn.Module | None = None,
        scale: float | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.mlp = mlp
        self.query_norm = query_norm
        self.key_value_norm = key_value_norm
        self.post_attn_norm = post_attn_norm

        self.attn = Attention(
            channels=channels,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            query_transform=query_transform,
            key_transform=key_transform,
            query_scaling=query_scaling,
            gate=gate,
            scale=scale,
            dropout=dropout,
            bias=bias,
            **factory_kwargs,
        )

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True],
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: The key/value tensor with shape ``[..., KV, C]`` or
                precomputed key/value projections as a
                ``KVCacheEntry``.
                ``KV`` is the key/value sequence length.
                If omitted, ``query`` is used for self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Attention mask with shape ``[..., Hq, Q, KV]``.
                ``Hq`` is the number of query heads.
                For boolean masks, entries set to ``True`` participate in
                attention. Floating-point masks act as additive bias.
            query_pos: Query positions with shape ``[..., Q]`` passed to
                ``query_transform``.
            key_pos: Key positions with shape ``[..., KV]`` passed to
                ``key_transform``.
            is_causal: Apply an upper-left causal attention mask.
            return_key_value: Whether to return the computed key and value
                projections alongside the block output.
            kv_cache_dtype: The storage dtype of the returned key and value
                projections. Attention uses the stored values, as when
                replaying them.
            batch_size_limit: Maximum number of batch elements processed at
                once. Only an integer limit applies in compiled code, which
                would otherwise recompile when the number of chunks changes.
            out: The output tensor.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``.
            Otherwise, a tuple of the output tensor and a
            ``KVCacheEntry``.
        """
        if isinstance(key_value, KVCacheEntry):
            key_pos = None

        if out is not None and torch.is_grad_enabled():
            raise RuntimeError(
                "'out' is only supported when gradients are disabled"
            )
        if return_key_value and isinstance(key_value, KVCacheEntry):
            raise ValueError(
                "'return_key_value=True' is not supported when 'key_value' is "
                "already cached"
            )

        if torch.is_grad_enabled() or (
            not isinstance(batch_size_limit, int)
            and torch.compiler.is_dynamo_compiling()
        ):
            return self._forward(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_pos=query_pos,
                key_pos=key_pos,
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=out,
            )

        if batch_size_limit == "auto":
            key_value_length: int | None = None
            if isinstance(key_value, Tensor):
                key_value_length = key_value.size(-2)
            elif isinstance(key_value, KVCacheEntry):
                key_value_length = key_value.key.size(-3)

            batch_size_limit = self.auto_batch_size_limit(
                device=query.device,
                element_size=torch.get_autocast_dtype(
                    query.device.type
                ).itemsize
                if torch.is_autocast_enabled(query.device.type)
                else query.element_size(),
                query_length=query.size(-2),
                key_value_length=key_value_length,
            )

        batch_size_limit = min(batch_size_limit or 65_535, 65_535)

        batch_shape = _batch_shape(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_pos=query_pos,
            key_pos=key_pos,
        )
        batch_size = math.prod(batch_shape)

        disable_chunking = False
        if batch_size <= batch_size_limit or query.size(-2) == 0:
            disable_chunking = True
        if return_key_value:
            assert not isinstance(key_value, KVCacheEntry)
            if batch_shape != (
                query.size()[:-2]
                if key_value is None
                else key_value.size()[:-2]
            ):
                disable_chunking = True

        if disable_chunking:
            return self._forward(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_pos=query_pos,
                key_pos=key_pos,
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=out,
            )

        flat_out: Tensor | None = None
        flat_kv: KVCacheEntry | None = None

        if out is not None and (out.dim() <= 3 or out.is_contiguous()):
            flat_out = out.view(batch_size, *query.size()[-2:])

        for start in range(0, batch_size, batch_size_limit):
            end = min(start + batch_size_limit, batch_size)

            result = self._forward(
                query=_chunk(query, batch_shape, 2, start, end),
                key_value=_chunk(key_value, batch_shape, 2, start, end),
                seqused_key_value=_chunk(
                    seqused_key_value,
                    batch_shape,
                    trailing_dims=0,
                    start=start,
                    end=end,
                ),
                attn_mask=_chunk(attn_mask, batch_shape, 3, start, end),
                query_pos=_chunk(query_pos, batch_shape, 1, start, end),
                key_pos=_chunk(key_pos, batch_shape, 1, start, end),
                is_causal=is_causal,
                return_key_value=return_key_value,
                kv_cache_dtype=kv_cache_dtype,
                out=flat_out[start:end] if flat_out is not None else None,
            )

            if isinstance(result, tuple):
                chunk, chunk_kv = result

                if flat_kv is None:
                    flat_kv = chunk_kv._apply_tensor(
                        lambda t: t.new_empty(batch_size, *t.size()[-3:])
                    )
                for flat, kv in zip(
                    flat_kv._tensors(), chunk_kv._tensors(), strict=True
                ):
                    flat[start:end] = kv

                del chunk_kv

            else:
                chunk = result

            if flat_out is None and out is not None:
                flat_index = torch.arange(start, end, device=out.device)
                batch_indices: list[Tensor] = []
                for size in reversed(batch_shape):
                    batch_indices.append(flat_index % size)
                    flat_index = flat_index // size
                out[tuple(reversed(batch_indices))] = chunk.to(out.dtype)
            elif flat_out is None:
                flat_out = chunk.new_empty((batch_size, *query.size()[-2:]))
                flat_out[start:end] = chunk

            del chunk, result

        if out is None:
            assert flat_out is not None
            out = flat_out.view(*batch_shape, *query.size()[-2:])

        if not return_key_value:
            return out

        assert flat_kv is not None
        return out, flat_kv._apply_tensor(
            lambda t: t.view(*batch_shape, *t.size()[-3:])
        )

    def _forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_pos: Tensor | None = None,
        key_pos: Tensor | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]

        if key_value is None and key_pos is None:
            key_pos = query_pos

        if self.key_value_norm is None:
            pass
        elif key_value is None and self.key_value_norm is not self.query_norm:
            key_value = self.key_value_norm(query)
        elif isinstance(key_value, Tensor):
            key_value = self.key_value_norm(key_value)

        result = self.attn(
            query=query if self.query_norm is None else self.query_norm(query),
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_pos=query_pos,
            key_pos=key_pos,
            is_causal=is_causal,
            return_key_value=return_key_value,
            kv_cache_dtype=kv_cache_dtype,
        )
        del key_value

        if return_key_value:
            attn_out, kv = result
        else:
            attn_out = result

        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)

        if out is not None and torch.compiler.is_compiling():
            tmp = (attn_out + query).to(out.dtype)
            if self.mlp is not None:
                tmp += self.mlp(tmp)
            out.copy_(tmp)
        else:
            tmp = torch.add(attn_out, query, out=out)
            if self.mlp is not None:
                tmp = torch.add(tmp, self.mlp(tmp), out=out)
            out = tmp

        return (out, kv) if return_key_value else out

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        return 0

    def auto_batch_size_limit(
        self,
        device: torch.device,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        if device.type != "cuda":
            return 65_535
        bytes_per_example = self.peak_bytes_per_example(
            element_size=element_size,
            query_length=query_length,
            key_value_length=key_value_length,
        )
        limit = chunk_memory_limit(device) // max(bytes_per_example, 1)
        return min(max(limit, 1), 65_535)


def _batch_shape(
    query: Tensor,
    key_value: Tensor | KVCacheEntry | None,
    seqused_key_value: Tensor | None,
    attn_mask: Tensor | None,
    query_pos: Tensor | None,
    key_pos: Tensor | None,
) -> torch.Size:
    shapes = [query.size()[:-2]]
    if isinstance(key_value, Tensor):
        shapes.append(key_value.size()[:-2])
    elif isinstance(key_value, KVCacheEntry):
        shapes += [key_value.key.size()[:-3], key_value.value.size()[:-3]]
    if seqused_key_value is not None:
        shapes.append(seqused_key_value.size())
    if attn_mask is not None:
        shapes.append(attn_mask.size()[:-3])
    for pos in (query_pos, key_pos):
        if pos is not None:
            shapes.append(pos.size()[:-1])
    return torch.broadcast_shapes(*shapes)


@overload
def _chunk(
    tensor: Tensor,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> Tensor: ...


@overload
def _chunk(
    tensor: KVCacheEntry,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> KVCacheEntry: ...


@overload
def _chunk(
    tensor: None,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> None: ...


def _chunk(
    tensor: Tensor | KVCacheEntry | None,
    batch_shape: torch.Size,
    trailing_dims: int,
    start: int,
    end: int,
) -> Tensor | KVCacheEntry | None:

    if tensor is None:
        return None

    if isinstance(tensor, KVCacheEntry):
        return tensor._apply_tensor(
            lambda t: _chunk(t, batch_shape, 3, start, end)
        )

    trailing_shape = tensor.size()[-trailing_dims:] if trailing_dims else ()
    tensor = tensor.expand(batch_shape + trailing_shape)
    if len(batch_shape) == 1:
        return tensor[start:end]

    flat_index = torch.arange(start, end, device=tensor.device)
    batch_indices: list[Tensor] = []
    for size in reversed(batch_shape):
        batch_indices.append(flat_index % size)
        flat_index = flat_index // size
    return tensor[tuple(reversed(batch_indices))]


# ---- set_transformer ----

class InducedTransformerBlock(torch.nn.Module):
    r"""Transformer block using learned inducing points.

    Introduced in the `"Set Transformer: A Framework for Attention-based
    Permutation-Invariant Neural Networks"
    <https://arxiv.org/abs/1810.00825>`_ paper, the block routes attention
    through a small set of :math:`M` learned inducing points, reducing the cost
    of attending a query of size :math:`Q` to a key/value context of size
    :math:`K` from :math:`O(Q \cdot K)` to :math:`O((Q + K) \cdot M)`:

    .. math::

        H = \mathrm{InducingBlock}_1(I, \mathrm{key\_value}), \quad
        \mathrm{out} = \mathrm{OutputBlock}_2(\mathrm{query}, H),

    where :math:`I` are the learned inducing points and :math:`H` are the
    inducing points after attending to the key/value elements. Passing
    ``key_value=None`` recovers the induced self-attention block (ISAB).

    Args:
        channels: The number of input and output channels.
        num_inducing_points: The number of learned inducing points :math:`M`.
        inducing_block: The :class:`TransformerBlock` that updates the learned
            inducing points from key/value context.
        output_block: The :class:`TransformerBlock` that updates the input
            queries from the induced context.
    """

    def __init__(
        self,
        channels: int,
        num_inducing_points: int,
        inducing_block: TransformerBlock,
        output_block: TransformerBlock,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.inducing_block = inducing_block
        self.output_block = output_block

        self.inducing_points = Parameter(
            torch.empty(num_inducing_points, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.inducing_points, std=0.02)

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        return_key_value: Literal[False] = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        return_key_value: Literal[True],
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        *,
        return_key_value: bool,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., KV]
        *,
        return_key_value: bool = False,
        kv_cache_dtype: KVCacheDType | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        r"""The forward pass.

        Args:
            query: The query tensor with shape ``[..., Q, C]``.
                ``Q`` is the query sequence length, ``C`` is the number of
                channels.
            key_value: The key/value tensor with shape ``[..., KV, C]`` or
                precomputed key/value projections as a
                ``KVCacheEntry``.
                ``KV`` is the key/value sequence length.
                If omitted, ``query`` is used for induced self-attention.
            seqused_key_value: Valid key/value lengths with shape ``[...]`` and
                :external+torch:ref:`torch.int32 <dtype-doc>` dtype.
            attn_mask: Boolean attention mask with shape ``[..., KV]``.
                Entries set to ``True`` participate in attention.
            return_key_value: Whether to return the computed key and value
                projections for the final attention site alongside the output.
            kv_cache_dtype: The storage dtype of the returned key and value
                projections. Attention uses the stored values, as when
                replaying them.
            batch_size_limit: Maximum number of batch elements processed at
                once.
            out: The output tensor.

        Returns:
            Tensor with shape ``[..., Q, C]`` when ``return_key_value`` is
            ``False``. Otherwise, a tuple of the output tensor and a
            ``KVCacheEntry``.
        """
        if not isinstance(key_value, KVCacheEntry):
            if key_value is None:
                key_value = query
            if attn_mask is not None:
                attn_mask = attn_mask[..., None, None, :]  # [..., 1, 1, KV]
            key_value = self.inducing_block(
                query=self.inducing_points,  # [M, C]
                key_value=key_value,  # [..., KV, C]
                seqused_key_value=seqused_key_value,  # [...]
                attn_mask=attn_mask,  # [..., 1, 1, KV]
                batch_size_limit=batch_size_limit,
            )  # [..., M, C]
        return self.output_block(
            query=query,  # [..., Q, C]
            key_value=key_value,  # [..., M, C]
            return_key_value=return_key_value,
            kv_cache_dtype=kv_cache_dtype,
            batch_size_limit=batch_size_limit,
            out=out,
        )  # [..., Q, C]
