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
"""Kumo MoE: replace the MLP of selected ICLBlock layers with
``tabldm.v1._model.moe.SparseMoEFeedForward``, mirroring the AttnRes MoE staging pattern
(frozen dense linears -> initialize_moe_from_dense -> drop_dense_ffn).

KumoTabularTransformerBlock.mlp is::

    Sequential(RMSNorm(C), Linear(C, 2C), GELU(), Linear(2C, C))
        indices:   mlp.0        mlp.1      mlp.2     mlp.3

so the two Linears consumed by ``SparseMoEFeedForward.copy_from_dense`` are
``mlp.1`` (up-projection) and ``mlp.3`` (down-projection, zero-initialised by
the dense init). The MoE replacement keeps ``mlp.0`` (RMSNorm) under the same
state key. With ``moe_num_experts == 0`` (or ``moe_layers="none"``) the state
dict is KEY-IDENTICAL to the dense block, so dense
checkpoints and empty-MoE checkpoints are mutually loadable (strict).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tabldm.v1_5._vendor.sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from tabldm.v1_5._vendor.sdm.models.kumo.tabular.icl import ICLBlock
from tabldm.v1_5._vendor.sdm.models.kumo.tabular.model import _KumoTabular
from tabldm.v1_5._vendor.sdm.nn import LogScale

from tabldm.v1._model import moe as _sparse_moe
from tabldm.v1_5.model.config import MOE_KEYS, _DENSE_CTOR_KEYS, resolve_moe_layers
from tabldm.v1_5.model.encoder import install_encoder_extensions


class KumoTabularTransformerBlockMoE(KumoTabularTransformerBlock):
    """Dense Kumo block whose MLP FFN is (optionally) a SparseMoEFeedForward.

    State layout with ``moe_num_experts > 0`` (before ``drop_dense_ffn``)::

        mlp.0.*            RMSNorm (unchanged key vs dense)
        mlp.1.*            SparseMoEFeedForward (router / experts / shared)
        dense_linear1.*    frozen staging: the dense mlp.1 Linear
        dense_linear2.*    frozen staging: the dense mlp.3 Linear

    After ``drop_dense_ffn()`` the ``dense_linear*`` keys are gone. With
    ``moe_num_experts == 0`` no attribute is added and the state dict is
    key-identical to the dense block.

    The SparseMoEFeedForward is registered ONLY as ``mlp.1`` (via the
    Sequential), never under a second attribute — a duplicated registration
    would store every MoE weight twice in each state_dict.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling,
        rope=None,
        device=None,
        dtype=None,
        *,
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_num_shared_experts: int = 1,
        moe_router_z_loss_coef: float = 1e-3,
        moe_load_balance_loss_coef: float = 1e-2,
        moe_router_jitter: float = 0.0,
        moe_router_weight_mode: str = "normalized",
        moe_expert_init_noise: float = 0.0,
        moe_auxiliary_free: bool = False,
        moe_bias_lr: float = 0.3,
        moe_expert_init: str = "warmstart",
        moe_routed_linear2_scale: float = 0.05,
    ) -> None:
        super().__init__(
            channels=channels,
            num_heads=num_heads,
            query_scaling=query_scaling,
            rope=rope,
            device=device,
            dtype=dtype,
        )
        self.is_moe = False
        if moe_num_experts > 0:
            SparseMoEFeedForward = _sparse_moe.SparseMoEFeedForward
            moe_ffn = SparseMoEFeedForward(
                d_model=channels,  # = self.mlp[1].in_features
                hidden_dim=2 * channels,  # = self.mlp[1].out_features
                dropout=0.0,  # Kumo MLP has no dropout
                activation="gelu",  # Kumo MLP uses nn.GELU
                num_experts=moe_num_experts,
                top_k=moe_top_k,
                num_shared_experts=moe_num_shared_experts,
                router_z_loss_coef=moe_router_z_loss_coef,
                load_balance_loss_coef=moe_load_balance_loss_coef,
                router_jitter=moe_router_jitter,
                router_weight_mode=moe_router_weight_mode,
                expert_init_noise=moe_expert_init_noise,
                auxiliary_free=moe_auxiliary_free,
                bias_lr=moe_bias_lr,
                expert_init=moe_expert_init,
                routed_linear2_scale=moe_routed_linear2_scale,
            )
            # SparseMoEFeedForward's ctor takes no device argument; without this the router/experts are
            # built on CPU and the first CUDA forward crashes inside the
            # router matmul. CPU smoke tests cannot catch the mismatch.
            if device is not None:
                moe_ffn.to(device)
            # Staging: alias the dense Linears (same tensors, frozen) so that
            # (a) initialize_moe_from_dense can copy from them, and
            # (b) a dense state_dict can be remapped onto them (see
            #     convert_dense_state_for_moe). Aliases MUST be taken before
            # self.mlp is replaced — afterwards mlp[1] is the SparseMoE.
            self.dense_linear1 = self.mlp[1]
            self.dense_linear2 = self.mlp[3]
            self.dense_linear1.requires_grad_(False)
            self.dense_linear2.requires_grad_(False)
            # Replace the FFN slot; mlp.0 (RMSNorm) keeps its state key.
            self.mlp = nn.Sequential(self.mlp[0], moe_ffn)
            self.is_moe = True

    @torch.no_grad()
    def initialize_moe_from_dense(self) -> None:
        if self.is_moe:
            self.mlp[1].copy_from_dense(self.dense_linear1, self.dense_linear2)

    @torch.no_grad()
    def drop_dense_ffn(self) -> None:
        """Delete the frozen staging Linears (never used in forward once the
        SparseMoE occupies mlp.1). Idempotent; no-op for non-MoE blocks."""
        if self.is_moe:
            for name in ("dense_linear1", "dense_linear2"):
                if hasattr(self, name):
                    delattr(self, name)


class ICLBlockMoE(ICLBlock):
    """ICLBlock whose selected layers are KumoTabularTransformerBlockMoE."""

    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        num_key_value_heads_for_query: int | None = None,
        device=None,
        dtype=None,
        **moe_kwargs,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            out_channels=out_channels,
            channels=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            num_key_value_heads_for_query=num_key_value_heads_for_query,
            device=device,
            dtype=dtype,
        )
        if moe_kwargs.get("moe_num_experts", 0) > 0:
            moe_indices = resolve_moe_layers(num_layers, moe_kwargs.get("moe_layers", "none"))
            block_kwargs = {k: v for k, v in moe_kwargs.items() if k != "moe_layers"}
            for index in sorted(moe_indices):
                dense = self.layers[index]
                moe_block = KumoTabularTransformerBlockMoE(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=LogScale(num_heads=num_heads, device=device, dtype=dtype),
                    device=device,
                    dtype=dtype,
                    **block_kwargs,
                )
                # Fill attention + mlp.0 + staging from the dense block just
                # built by super(); the MoE internals keep their own init
                # (filled later by initialize_moe_from_dense, or random for
                # from-scratch runs). The dense mlp.1/mlp.3 keys are remapped
                # onto the staging aliases — loading them straight would size-
                # mismatch the SparseMoEFeedForward now occupying mlp.1.
                remapped = {}
                for key, value in dense.state_dict().items():
                    if key.startswith("mlp.1.") or key.startswith("mlp.3."):
                        staging = "dense_linear1" if key[4] == "1" else "dense_linear2"
                        remapped[f"{staging}.{key.split('.', 2)[2]}"] = value
                    else:
                        remapped[key] = value
                moe_block.load_state_dict(remapped, strict=False)
                self.layers[index] = moe_block


class _KumoTabularMoE(_KumoTabular):
    """_KumoTabular with an ICLBlockMoE.

    The forward signature is unchanged — ``(x, y, categorical_mask, *,
    cache)`` — MoE only replaces the FFN, so the KV cache record/replay of
    ICLBlock is untouched.
    """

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
        device=None,
        dtype=None,
        **moe_kwargs,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            num_quantiles=num_quantiles,
            cell_channels=cell_channels,
            num_embedding_layers=num_embedding_layers,
            num_embedding_heads=num_embedding_heads,
            num_inducing_points=num_inducing_points,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_readout_tokens=num_readout_tokens,
            icl_channels=icl_channels,
            num_icl_layers=num_icl_layers,
            num_icl_heads=num_icl_heads,
            num_icl_key_value_heads_for_query=num_icl_key_value_heads_for_query,
            device=device,
            dtype=dtype,
        )
        if moe_kwargs.get("moe_num_experts", 0) > 0:
            self.icl_block = ICLBlockMoE(
                num_classes=num_classes,
                out_channels=num_classes or num_quantiles,
                channels=icl_channels,
                num_layers=num_icl_layers,
                num_heads=num_icl_heads,
                num_key_value_heads_for_query=num_icl_key_value_heads_for_query,
                device=device,
                dtype=dtype,
                **moe_kwargs,
            )

    # ---- MoE plumbing (module scans; mirrors the collect_* helpers in tabldm.v1._model.moe) ----
    def moe_aux_loss(self) -> Tensor:
        return _sparse_moe.collect_moe_aux_loss(self)

    def moe_aux_stats(self) -> dict[str, float]:
        return _sparse_moe.collect_moe_aux_stats(self)

    def update_moe_bias(self) -> None:
        _sparse_moe.collect_moe_update_bias(self)

    @torch.no_grad()
    def initialize_moe_from_dense(self) -> None:
        for module in self.modules():
            if isinstance(module, KumoTabularTransformerBlockMoE):
                module.initialize_moe_from_dense()

    @torch.no_grad()
    def drop_dense_ffn(self) -> None:
        for module in self.modules():
            if isinstance(module, KumoTabularTransformerBlockMoE):
                module.drop_dense_ffn()


def build_kumo_model(config: dict, device=None) -> torch.nn.Module:
    """Rebuild _KumoTabular / _KumoTabularMoE from a checkpoint ``config`` dict.

    Unknown keys are ignored (e.g. ``moe_init_from_dense`` is load-time-only
    and never recorded in model_config).
    """
    dense = {k: config[k] for k in _DENSE_CTOR_KEYS if k in config}
    moe = {k: config[k] for k in MOE_KEYS if k in config}
    if moe.get("moe_num_experts", 0):
        model = _KumoTabularMoE(device=device, **dense, **moe)
        model.drop_dense_ffn()  # inference rebuild never carries staging weights
        return install_encoder_extensions(model, config)
    return install_encoder_extensions(_KumoTabular(device=device, **dense), config)
