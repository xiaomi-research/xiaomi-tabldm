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

"""The v1.5 tabular network: transformer block, cell / row embeddings, ICL block,
the inference model and batch-size estimators."""


from __future__ import annotations


import math
import torch
from collections.abc import Iterable
from contextlib import ContextDecorator
from typing import Any, cast, Literal, ClassVar
from torch import Tensor
from torch.nn import (
    GELU,
    Linear,
    Sequential,
    Embedding,
    ModuleList,
    Parameter,
    Identity,
    ModuleDict,
)


from tabldm.v1_5._model.attention import TransformerBlock, InducedTransformerBlock
from tabldm.v1_5._model.cache import Cache, KVCacheEntry
from tabldm.v1_5._model.cell_embedding import CellEmbedding as _BaseCellEmbedding
from tabldm.v1_5._model.icl_model import ECOC, ICLModel
from tabldm.v1_5._model.layers import (
    QueryScaling,
    RMSNorm,
    RotaryEmbedding,
    GatedLogScale,
    LogScale,
)
from tabldm.v1_5._model.preprocess_core import Recipe
from tabldm.v1_5._model.recipe import default_recipe
from tabldm.v1_5._model.relational import RelatedTables
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.task import Task, TaskLike
from tabldm.v1_5._model.tensor_table import TableTensor


# ---- block ----


class _RoPERMSNorm(Sequential):
    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        rope, norm = self
        return norm(input, rope=rope)


class TabularBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        rope: RotaryEmbedding | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        query_transforms: list[torch.nn.Module] = []
        key_transforms: list[torch.nn.Module] = []
        if rope is not None:
            query_transforms.append(rope)
            key_transforms.append(rope)
        query_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )
        key_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )

        mlp = Sequential(
            RMSNorm(channels, **factory_kwargs),
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).bias)

        transform = Sequential if rope is None else _RoPERMSNorm
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=transform(*query_transforms),
            key_transform=transform(*key_transforms),
            query_scaling=query_scaling,
            **factory_kwargs,
        )

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        return 8 * length * element_size * self.attn.q_dim


class CellEmbedding(_BaseCellEmbedding):
    def __init__(
        self,
        channels: int,
        group_size: int,
        num_frequencies: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            device=device,
            dtype=dtype,
        )
        self.nan_lin = Linear(
            group_size,
            channels,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def forward(  # type: ignore
        self,
        x: Tensor,  # [..., R, C]
        categorical_mask: Tensor,  # [..., C]
        *,
        train_size: int | Tensor | None = None,
        num_columns: Tensor | None = None,  # [...]
        cache: Cache | None = None,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
    ) -> Tensor:  # [..., R, C, D]
        missing = x.isnan()

        if cache is not None and cache.is_replaying:
            impute_mean = cast(Tensor, cache["cell_impute_mean"])
        else:
            assert train_size is not None
            if isinstance(train_size, Tensor):
                context = torch.arange(x.size(-2), device=x.device)
                context = context < train_size[..., None]
                observed = x.masked_fill(~context[..., None], torch.nan)
            else:
                observed = x[..., :train_size, :]
            impute_mean = observed.nanmean(dim=-2, keepdim=True)
            impute_mean = impute_mean.masked_fill(impute_mean.isnan(), 0.0)

        if cache is not None and cache.is_recording:
            cache["cell_impute_mean"] = impute_mean

        x = torch.where(missing, impute_mean, x)

        return super().forward(
            x,
            categorical_mask,
            num_columns=num_columns,
            batch_size_limit=batch_size_limit,
            out=out,
            missing=missing,
        )

    def _forward(  # type: ignore
        self,
        x: Tensor,  # [..., R, C, G]
        freq: Tensor,  # [..., 1, C, G, F]
        weight: Tensor,  # [..., 1, C, G, D, 2F]
        bias: Tensor,  # [..., 1, C, D]
        *,
        missing: Tensor,  # [..., R, C, G]
        out: Tensor | None = None,
    ) -> Tensor:

        out = super()._forward(x, freq, weight, bias, out=out)
        out += self.nan_lin(missing.to(out.dtype))
        return out


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels

        self.cell_embedding = CellEmbedding(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            **factory_kwargs,
        )

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.readout_token = Parameter(
            torch.empty(num_readout_tokens, channels, **factory_kwargs)
        )
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        rope = RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
            theta=100_000,
            requires_grad=False,
            **factory_kwargs,
        )

        self.col_blocks = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=TabularBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=LogScale(
                        num_heads=num_heads,
                        **factory_kwargs,
                    ),
                    **factory_kwargs,
                ),
                output_block=TabularBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=None,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.row_blocks = ModuleList(
            TabularBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=GatedLogScale(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    hidden_channels=64,
                    **factory_kwargs,
                ),
                rope=rope,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
        num_columns: Tensor | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:  # [..., R, K * D]

        *B, R, C = x.size()
        R_train = y.size(-1)
        K = self.readout_token.size(-2)
        D = self.channels
        row_key_lengths = (
            None
            if num_columns is None
            else (K + num_columns).unsqueeze(-1).to(torch.int32)
        )

        buffer: Tensor | None = None
        if torch.is_grad_enabled() or train_size is not None:
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
            )  # [..., R, C, D]
        else:
            buffer = torch.empty(
                (*B, R, K + C, D),
                device=x.device,
                dtype=torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype,
            )
            buffer[..., :K, :] = self.readout_token.to(buffer.dtype)
            x = self.cell_embedding(
                x=x,
                categorical_mask=categorical_mask,
                train_size=R_train if train_size is None else train_size,
                num_columns=num_columns,
                cache=cache,
                batch_size_limit="auto",
                out=buffer[..., K:, :],
            )

        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y).unsqueeze(-2)  # [..., R_train, 1, D]
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1)).unsqueeze(-2)
            if train_size is not None:
                context = torch.arange(R_train, device=y.device)
                context = context < train_size[..., None]
                y_emb = y_emb.masked_fill(~context[..., None, None], 0)
            x[..., :R_train, :, :] += y_emb.to(x.dtype)

        if buffer is not None:
            x = x.transpose(-2, -3)  # [..., C, R, D]

        for i, (col_block, row_block) in enumerate(
            zip(self.col_blocks, self.row_blocks)
        ):
            if buffer is None:
                if i > 0:
                    readout_token, x = x.split([K, x.size(-2) - K], dim=-2)
                    readout_token = readout_token.clone()
                else:
                    readout_token = self.readout_token
                    readout_token = readout_token.view(*(1,) * len(B), 1, K, D)
                    readout_token = readout_token.expand(*B, R, K, D)
                x = x.transpose(-2, -3)  # [..., C, R, D]

            key = f"row_embedding.col_block{i}"
            result = col_block(
                query=x,
                key_value=cast(KVCacheEntry, cache[key])
                if cache is not None and cache.is_replaying
                else x[..., :R_train, :],
                seqused_key_value=None
                if train_size is None
                else train_size.unsqueeze(-1),
                return_key_value=cache is not None and cache.is_recording,
                kv_cache_dtype=None if cache is None else cache.kv_cache_dtype,
                batch_size_limit="auto",
                out=None if buffer is None else x,
            )

            if cache is not None and cache.is_recording:
                x, cache[key] = result
            else:
                x = result
            del result

            if buffer is None:
                x = torch.cat(
                    [readout_token.to(x.dtype), x.transpose(-2, -3)],
                    dim=-2,
                )
                x = row_block(
                    query=x[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else x,
                    key_value=x,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                )
            else:
                buffer = row_block(
                    query=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                    key_value=buffer,
                    seqused_key_value=row_key_lengths,
                    batch_size_limit="auto",
                    out=buffer[..., :K, :]
                    if i == len(self.row_blocks) - 1
                    else buffer,
                )

        return self.norm(buffer if buffer is not None else x).flatten(-2)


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
            TabularBlock(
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


# ---- model ----


MODEL_KWARGS: dict[str, dict[str, Any]] = {
    "small": {
        "cell_channels": 128,
        "num_embedding_layers": 4,
        "num_embedding_heads": 4,
        "num_inducing_points": 128,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 12,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": None,
    },
    "medium": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 24,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": 2,
    },
    "large": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 1024,
        "num_icl_layers": 24,
        "num_icl_heads": 16,
        "num_icl_key_value_heads_for_query": 2,
    },
}


_QUANTILE_COLUMNS = tuple(f"q{i:03d}" for i in range(1, 1000))


class TabularICLModel(ICLModel):
    r"""Tabular in-context-learning model (v1.5).

    The model processes a table in two stages. First, an interleaved
    row/column encoder transforms raw table cells into fixed-size row
    representations. Numerical and categorical cells use separate learned
    Fourier frequencies and projections, together with a learned missingness
    projection. Each encoder stage consists of:

    * **Column-wise:** Each feature group is processed across rows using
      induced set attention. Both context and query cells attend only to
      context-row keys and values.
    * **Row-wise:** Each row's feature groups and learnable readout tokens
      attend to one another, combining feature interactions into a fixed-size
      row representation.

    Second, a dataset-wise in-context learning transformer processes the row
    representations and predicts each query target from the labeled context
    rows. The ``"large"`` model widens this transformer to 1024 channels and
    16 attention heads. Its four 256-channel readout tokens concatenate
    directly to that width without a projection layer.

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
        size: The model size, one of ``"small"``, ``"medium"``, or
            ``"large"``. Defaults to ``"large"``.
        device: The device for model parameters. If ``None``, uses PyTorch's
            default device.
        pretrained: Must be ``False``: no pretrained weights are downloaded, the
            caller loads a checkpoint itself.
    """

    supported_feature_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical}
    )
    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.numerical, Stype.categorical}
    )
    supports_multi_target: ClassVar[bool] = False
    supports_context_only_columns: ClassVar[bool] = False
    supports_related_tables: ClassVar[bool] = False

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "large",
        device: torch.device | str | None = None,
        pretrained: bool = False,
    ) -> None:
        if pretrained:
            raise ValueError("pretrained weights are not bundled; load a checkpoint via model_path.")
        super().__init__(task=task)
        self.size = size

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for task in self.tasks:
            self.models[task] = _TabularNet(
                num_classes=10 if task == Task.classification else 0,
                num_quantiles=999 if task == Task.regression else 0,
                device=device,
                **MODEL_KWARGS[size],
            )

        self.eval()

    def default_recipe(self) -> Recipe:
        r"""
        .. warning::
            Each estimator uses at most 500 columns. For wide tables, some
            columns may remain unused across the ensemble.
            Use at least ``ceil(num_columns / 500)`` estimators to make full
            coverage possible.
        """  # noqa: D212
        return default_recipe()

    def _default_dynamic_dims(self) -> tuple[int, ...]:
        # Mark the rows (`-2`) of the query as dynamic, and with them the rows
        # of the context that `fit` saved.
        return (-2,)

    def _dynamic_compile_patches(self) -> list[ContextDecorator]:
        return [
            torch._dynamo.config.patch(
                # Keep the marks on buffers, such as those of `RankGaussian`.
                force_parameter_static_shapes=False,
                # Avoid a failure of PyTorch 2.14.1 on CUDA when the copies of
                # the cache to the device join the graph.
                inline_single_use_invoke_subgraph=False,
            ),
            # Do not order kernels for the sizes of the first fit, which would
            # cost time and memory after fits of other sizes.
            torch._inductor.config.patch(reorder_for_peak_memory=False),
        ]

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, 1]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, num_classes or 999]

        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None
            assert x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)

        classes: Tensor | None = None
        if y_context is not None and y_context.categorical.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            classes = y_context.categorical.categories[0]
        elif y_context is not None and y_context.numerical.size(-1) > 0:
            y = y_context.numerical.squeeze(-1)
        else:
            assert cache is not None
            classes = cast("Tensor | None", cache["classes"])
            y = x.new_empty(
                (*x.size()[:-2], 0),
                dtype=torch.int64 if classes is not None else x.dtype,
            )

        categorical_mask = categorical_mask.expand(*x.size()[:-2], -1)

        if classes is None:
            out = self.models[Task.regression](
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
            )
            return TableTensor(
                columns={Stype.numerical: _QUANTILE_COLUMNS},
                numerical=out,
            )

        out = self.ecoc(
            model=self.models[Task.classification],
            x=x,
            y=y,
            num_classes=len(classes),
            num_members=x.size(0) if x.dim() > 2 else 1,
            cache=cache,
            generator=generator,
            categorical_mask=categorical_mask,
        )
        if cache is not None and cache.is_replaying:
            columns = cast(tuple[str, ...], cache["class_columns"])
        else:
            columns = tuple(str(i) for i in classes.tolist())

        if cache is not None and cache.is_recording:
            cache["class_columns"] = columns

        return TableTensor(
            columns={"numerical": columns},
            numerical=out,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size!r})"


class _TabularNet(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        cell_channels: int = 128,
        num_embedding_layers: int = 4,
        num_embedding_heads: int = 4,
        num_inducing_points: int = 128,
        group_size: int = 3,
        num_frequencies: int = 32,
        num_readout_tokens: int = 4,
        icl_channels: int = 512,
        num_icl_layers: int = 12,
        num_icl_heads: int = 8,
        num_icl_key_value_heads_for_query: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=cell_channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            **factory_kwargs,
        )
        if cell_channels * num_readout_tokens != icl_channels:
            self.row_project = Linear(
                cell_channels * num_readout_tokens,
                icl_channels,
                **factory_kwargs,
            )
        else:
            self.row_project = Identity()
        self.icl_block = ICLBlock(
            num_classes=num_classes,
            out_channels=num_classes or num_quantiles,
            channels=icl_channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            num_key_value_heads_for_query=num_icl_key_value_heads_for_query,
            **factory_kwargs,
        )

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R_test, num_classes or num_quantiles]
        x = self.row_embedding(x, y, categorical_mask, cache=cache)
        x = self.row_project(x)
        return self.icl_block(x=x, y=y, cache=cache)

    def forward_train(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        num_columns: Tensor | None = None,  # [...]
        train_size: Tensor | None = None,  # [...], int32 lengths in padded y
    ) -> Tensor:  # [..., R or R_test, num_classes or num_quantiles]
        x = self.row_embedding(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            num_columns=num_columns,
            train_size=train_size,
        )
        x = self.row_project(x)
        return self.icl_block(x=x, y=y, train_size=train_size)


# ---- batching ----

def estimate_fit_batch_size(
    model: TabularICLModel,
    x: TableTensor,
    y: TableTensor,
    *,
    memory_budget: int,
    num_estimators: int = 1,
    dtype: torch.dtype = torch.float16,
) -> int:
    """Estimate how many ensemble members to fit together.

    For default-recipe inference. Uses half the budget; the estimate does
    not guarantee that it fits in memory.

    Args:
        model: Tabular model with the target task initialized.
        x: Unprocessed context features of shape ``[R, C]``.
        y: Context targets of shape ``[R, 1]``. Categorical metadata defines
            all classes; numerical targets select regression.
        memory_budget: Available bytes excluding weights and inputs.
        num_estimators: Total number of ensemble members.
        dtype: Neural execution or autocast dtype.

    Returns:
        At least one member, capped at ``num_estimators``. Pass this as
        ``estimator_batch_size`` to ``TabularICLModel.fit``.
    """
    num_rows, num_columns = x.shape[-2:]
    num_classes = (
        len(y.categorical.categories[0]) if y.categorical.size(-1) else 0
    )
    workspace, cache, member = _row_bytes(
        model=model,
        num_columns=num_columns,
        num_classes=num_classes,
        dtype=dtype,
    )
    capacity = (memory_budget // 2) // max(
        num_rows * (workspace + cache) + member, 1
    )
    return max(1, min(num_estimators, capacity))


def estimate_predict_batch_size(
    model: TabularICLModel,
    x: TableTensor,
    y: TableTensor,
    *,
    memory_budget: int,
    num_estimators: int = 1,
    estimator_batch_size: int = 1,
    dtype: torch.dtype = torch.float16,
) -> int:
    """Estimate how many query rows to predict together.

    For default-recipe inference. Uses half the budget; the estimate does
    not guarantee that it fits in memory.

    Args:
        model: Tabular model with the target task initialized.
        x: Unprocessed context features of shape ``[R, C]``.
        y: Context targets of shape ``[R, 1]``. Categorical metadata defines
            all classes; numerical targets select regression.
        memory_budget: Available bytes excluding weights, inputs, and context
            caches, including overlapping transfers.
        num_estimators: Total number of ensemble members used for fitting.
        estimator_batch_size: Ensemble members run together, as set during fit.
        dtype: Neural execution or autocast dtype.

    Returns:
        At least one query row per prediction call.
    """
    num_columns = x.size(-1)
    num_classes = (
        len(y.categorical.categories[0]) if y.categorical.size(-1) else 0
    )
    workspace, _, _ = _row_bytes(
        model=model,
        num_columns=num_columns,
        num_classes=num_classes,
        dtype=dtype,
    )
    # Preprocessing and output reduction retain all ensemble members.
    row_bytes = workspace * estimator_batch_size
    row_bytes += (
        num_estimators * 8 * (8 * num_columns + 4 * (num_classes or 999))
    )
    return max(1, (memory_budget // 2) // max(row_bytes, 1))


def _row_bytes(
    model: TabularICLModel,
    num_columns: int,
    num_classes: int,
    dtype: torch.dtype,
) -> tuple[int, int, int]:
    task = Task.classification if num_classes else Task.regression
    network = cast(_TabularNet, model.models[task])
    row = network.row_embedding
    icl = network.icl_block
    layer = cast(TabularBlock, icl.layers[0])
    tasks = 1
    if num_classes and num_classes > model.ecoc.max_classes:
        tasks = max(
            math.ceil(num_classes / (model.ecoc.max_classes - 1)),
            4 * math.ceil(math.log(num_classes, model.ecoc.max_classes)),
        )
    # The default recipe adds count columns and keeps at most 500 features.
    columns = min(2 * num_columns, 500)
    element_size = dtype.itemsize
    workspace = tasks * (
        element_size * 4 * (columns + row.readout_token.size(0)) * row.channels
        + layer.peak_bytes_per_example(
            element_size=element_size, query_length=1
        )
    )
    # Fit projects all heads before retaining the smaller query KV heads.
    cache = tasks * element_size * 2 * layer.attn.q_dim * len(icl.layers)
    # Fit records column-block caches per estimator, not per row.
    inducing = sum(
        cast(InducedTransformerBlock, block).inducing_points.size(0)
        for block in row.col_blocks
    )
    member = tasks * element_size * 2 * columns * inducing * row.channels
    return workspace, cache, member
