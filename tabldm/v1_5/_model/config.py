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

"""Configuration and checkpoint helpers for v1.5 that do not need the network code.

Kept apart from the modules that build the network so they import, and can be tested, on any
supported Python. ``moe.py`` and ``encoder.py`` import from here."""


from __future__ import annotations


import re


MOE_KEYS = (
    "moe_num_experts",
    "moe_top_k",
    "moe_num_shared_experts",
    "moe_layers",
    "moe_router_z_loss_coef",
    "moe_load_balance_loss_coef",
    "moe_router_jitter",
    "moe_router_weight_mode",
    "moe_expert_init_noise",
    "moe_auxiliary_free",
    "moe_bias_lr",
    "moe_expert_init",
    "moe_routed_linear2_scale",
)

_DENSE_CTOR_KEYS = (
    "num_classes",
    "num_quantiles",
    "cell_channels",
    "num_embedding_layers",
    "num_embedding_heads",
    "num_inducing_points",
    "group_size",
    "num_frequencies",
    "num_readout_tokens",
    "icl_channels",
    "num_icl_layers",
    "num_icl_heads",
    "num_icl_key_value_heads_for_query",
)


def resolve_moe_layers(num_layers: int, moe_layers) -> set[int]:
    """Parse the ``--moe_layers`` spec.

    Same spelling as ``AttnResEncoderLightRMSNormMoE._resolve_moe_layers``
    (tabldm/_model/attnres_light_rmsnorm_moe.py). Semantics::

        "" / "none"         -> {}
        "all"               -> all layers
        "last_half"         -> range(num_layers // 2, num_layers)
        "last_8" / "last8"  -> last 8 layers
        "last_N"            -> last N layers (generalized)
        "every_N"           -> range(N - 1, num_layers, N)
        "1,3,-1"            -> explicit indices; negatives count from the end
    """
    if not moe_layers or moe_layers == "none":
        return set()
    if moe_layers == "all":
        return set(range(num_layers))
    if moe_layers == "last_half":
        return set(range(num_layers // 2, num_layers))
    if moe_layers in {"last_8", "last8"}:
        return set(range(max(num_layers - 8, 0), num_layers))
    if moe_layers.startswith("last_"):
        count = int(moe_layers.split("_", 1)[1])
        if count <= 0:
            raise ValueError("moe_layers count must be positive")
        return set(range(max(num_layers - count, 0), num_layers))
    if moe_layers.startswith("every_"):
        stride = int(moe_layers.split("_", 1)[1])
        if stride <= 0:
            raise ValueError("moe_layers stride must be positive")
        return set(range(stride - 1, num_layers, stride))
    indices = set()
    for item in moe_layers.split(","):
        item = item.strip()
        if not item:
            continue
        index = int(item)
        if index < 0:
            index = num_layers + index
        if index < 0 or index >= num_layers:
            raise ValueError(f"MoE layer index {item} out of range for {num_layers} blocks")
        indices.add(index)
    return indices


_DENSE_MLP_RE = re.compile(r"^icl_block\.layers\.(\d+)\.mlp\.(1|3)\.(weight|bias)$")


def convert_dense_state_for_moe(state: dict, moe_indices: set[int]) -> dict:
    """Remap a dense _TabularNet state_dict for loading into _TabularNetMoE.

    For layers in ``moe_indices``::

        icl_block.layers.{i}.mlp.1.{weight,bias} -> ...layers.{i}.dense_linear1.{...}
        icl_block.layers.{i}.mlp.3.{weight,bias} -> ...layers.{i}.dense_linear2.{...}

    Everything else (non-MoE layers' mlp.1/mlp.3, mlp.0 RMSNorm,
    row_embedding.*, icl_block.y_emb/y_lin/norm/head) passes through. Load the
    result with strict=False, then ``initialize_moe_from_dense()`` and
    ``drop_dense_ffn()``.
    """
    out = {}
    for key, value in state.items():
        match = _DENSE_MLP_RE.match(key)
        if match is not None and int(match.group(1)) in moe_indices:
            layer, linear, param = match.groups()
            name = "dense_linear1" if linear == "1" else "dense_linear2"
            out[f"icl_block.layers.{layer}.{name}.{param}"] = value
        else:
            out[key] = value
    return out


def checkpoint_is_moe(state: dict) -> bool:
    """A MoE checkpoint always contains the router of an mlp.1 MoE slot."""
    return any(".mlp.1.router." in key for key in state)


def checkpoint_is_aux_free(state: dict) -> bool:
    return any(
        key.endswith(".mlp.1.residual_format") and int(state[key].item()) >= 2
        for key in state
    )


ENCODER_DEFAULTS = {
    "dual_stream": False,
    "dual_stream_max_span": 32,
    "rowcol_attnres": False,
    "rowcol_attnres_history": 3,
    "rowcol_attnres_scope": "all",
}


def encoder_config(config: dict) -> dict:
    """Canonical active settings; old checkpoints and disabled options give {}."""
    cfg = {key: config.get(key, value) for key, value in ENCODER_DEFAULTS.items()}
    for key in ("dual_stream", "rowcol_attnres"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a boolean")
    active = {}
    if cfg["dual_stream"]:
        if cfg["dual_stream_max_span"] < 1:
            raise ValueError("dual_stream_max_span must be positive")
        active.update(dual_stream=True, dual_stream_max_span=cfg["dual_stream_max_span"])
    if cfg["rowcol_attnres"]:
        history = cfg["rowcol_attnres_history"]
        if history != 0 and history < 2:
            raise ValueError("rowcol_attnres_history must be 0 (all) or at least 2")
        if cfg["rowcol_attnres_scope"] not in ("all", "readout"):
            raise ValueError("rowcol_attnres_scope must be all or readout")
        active.update(rowcol_attnres=True, rowcol_attnres_history=history,
                      rowcol_attnres_scope=cfg["rowcol_attnres_scope"])
    return active


#: Inference recipes, as the knobs each pins. Explicit estimator arguments are applied on top.
#: ``n_estimators`` is the ensemble size, ``feature_cap`` truncates wide tables, and
#: ``max_context_rows=None`` keeps the whole training split as the in-context support set.
#:
#: ``official`` is the TALENT benchmark recipe: categorical columns (and numerical columns with 2 to 3
#: distinct train values) enter through the model's categorical cell path.
#: ``matched`` is the GraphSCM-matched recipe the checkpoints were trained under: every column
#: is fed as numerical, because the categorical cell path never saw GraphSCM tables.
RECIPES: dict[str, dict] = {
    "official": {
        "recipe_mode": "official",
        "n_estimators": 16,
        "feature_cap": 2000,
        "max_context_rows": None,
        "low_cardinality": "infer",
        "feat_shuffle_method": "latin",
    },
    "matched": {
        "recipe_mode": "matched",
        "n_estimators": 32,
        "feature_cap": 100,
        "max_context_rows": 100_000,
        "low_cardinality": "off",
        "feat_shuffle_method": "random",
    },
}


def inference_state(state: dict, *, classification: bool) -> dict:
    """Fold the native one-hot label projections into embeddings, without mutating ``state``.

    Training stores ``y_emb`` as ``Linear(K, D)`` (``weight`` ``[D, K]`` plus ``bias``); inference
    uses ``Embedding(K, D)`` (``weight`` ``[K, D]``), so ``weight.T + bias``.
    """
    state = dict(state)
    if classification:
        for prefix in ("row_embedding.y_emb", "icl_block.y_emb"):
            bias = state.pop(f"{prefix}.bias")
            state[f"{prefix}.weight"] = state[f"{prefix}.weight"].T.contiguous() + bias
    return state


def evaluation_weights(checkpoint: dict) -> tuple[dict | None, dict]:
    """``(config, state_dict)`` for the inference model from any supported checkpoint layout.

    * legacy trainer: ``{"config", "state_dict"}``, already in inference form;
    * native training: ``{"model", "official_training", "config", ...}``, with the one-hot label
      projections folded by :func:`inference_state`;
    * bare state dict with ``row_embedding.*`` keys (``config`` is ``None``).
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a v1.5 checkpoint dictionary")
    if "state_dict" in checkpoint:
        return dict(checkpoint.get("config") or {}), checkpoint["state_dict"]
    if "model" in checkpoint and "official_training" in checkpoint:
        config = dict(checkpoint.get("config") or {})
        if "num_classes" not in config:
            raise ValueError("Native v1.5 checkpoint is missing its model config")
        return config, inference_state(checkpoint["model"], classification=config["num_classes"] > 0)
    if any(key.startswith("row_embedding.") for key in checkpoint):
        return None, checkpoint
    raise ValueError(
        "Expected a v1.5 checkpoint: {'config', 'state_dict'}, a native training checkpoint "
        "{'model', 'official_training', 'config'}, or a bare state_dict"
    )
