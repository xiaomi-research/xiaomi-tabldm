# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Embedding, Linear, ModuleList, Sequential

from tabldm.v1_5._vendor.sdm.cache import Cache, KVCacheEntry
from tabldm.v1_5._vendor.sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from tabldm.v1_5._vendor.sdm.nn import LogScale, RMSNorm


class ICLBlock(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        num_key_value_heads_for_query: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.kv_heads = num_key_value_heads_for_query

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.layers = ModuleList(
            KumoTabularTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=LogScale(
                    num_heads=num_heads,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.norm = RMSNorm(channels, **factory_kwargs)
        self.head = Sequential(
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, out_channels, **factory_kwargs),
        )

    def forward(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:  # [..., R or R_test, out_channels]
        R_train = y.size(-1)
        context_mask = None
        if train_size is not None:
            context_mask = torch.arange(x.size(-2), device=x.device)
            context_mask = context_mask < train_size[..., None]

        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)  # [..., R_train, D]
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1))  # [..., R_train, D]

            if context_mask is not None:
                y_emb = y_emb.masked_fill(
                    ~context_mask[..., :R_train, None], 0
                )
            x[..., :R_train, :] += y_emb.to(x.dtype)
            del y_emb

        for i, layer in enumerate(self.layers):
            cache_key = f"icl_block.layer{i}"
            last_layer = i == len(self.layers) - 1

            if self.kv_heads is None or cache is not None:
                result = layer(
                    query=x[..., R_train:, :]
                    if last_layer and train_size is None
                    else x,
                    key_value=(
                        cast(KVCacheEntry, cache[cache_key])
                        if cache is not None and cache.is_replaying
                        else x[..., :R_train, :]
                    ),
                    seqused_key_value=train_size,
                    return_key_value=cache is not None and cache.is_recording,
                    kv_cache_dtype=None
                    if cache is None
                    else cache.kv_cache_dtype,
                    out=None
                    if torch.is_grad_enabled() or train_size is not None
                    else x[..., R_train:, :]
                    if last_layer
                    else x,
                )

                if cache is not None and cache.is_recording:
                    x, entry = result
                    kv_heads = self.kv_heads
                    if kv_heads is not None and kv_heads < entry.key.size(-2):
                        entry = entry._apply_tensor(
                            lambda t: _clone(t[..., :kv_heads, :])  # noqa: B023
                        )
                    # The rows of the table (-2) are the dimension -3 of
                    # keys and values of shape `[..., R, H, C]`.
                    cache._record(cache_key, entry, dims={-2: -3})
                    del entry
                else:
                    x = result
                del result
                continue

            x_context, entry = layer(
                query=x
                if train_size is not None
                else x[..., :0, :]
                if last_layer
                else x[..., :R_train, :],
                key_value=x[..., :R_train, :],
                seqused_key_value=train_size,
                return_key_value=True,
                out=None
                if torch.is_grad_enabled() or train_size is not None
                else x[..., :0, :]
                if last_layer
                else x[..., :R_train, :],
            )
            key_value = KVCacheEntry(
                key=entry.key[..., : self.kv_heads, :].contiguous(),
                value=entry.value[..., : self.kv_heads, :].contiguous(),
            )
            del entry
            x_query = layer(
                query=x if train_size is not None else x[..., R_train:, :],
                key_value=key_value,
                seqused_key_value=train_size,
                out=None
                if torch.is_grad_enabled() or train_size is not None
                else x[..., R_train:, :],
            )
            if context_mask is not None:
                x = torch.where(context_mask[..., None], x_context, x_query)
            elif last_layer:
                x = x_query
            elif torch.is_grad_enabled():
                x = torch.cat([x_context, x_query], -2)

        return self.head(self.norm(x))


def _clone(tensor: Tensor) -> Tensor:
    return tensor.clone(memory_format=torch.contiguous_format)


# Keep the guard for PyTorch 2.7; 2.8+ can use the decorator directly.
if hasattr(torch.compiler, "nested_compile_region"):
    # Compile cache copies separately to free each layer's full K/V tensors.
    _clone = torch.compiler.nested_compile_region(_clone)
