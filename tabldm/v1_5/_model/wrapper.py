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

"""TabLDMModel: load a v1.5 checkpoint into the TabularICLModel inference harness,
with a selectable recipe."""


from __future__ import annotations


import torch


from tabldm.v1_5._model.config import checkpoint_is_moe, evaluation_weights
from tabldm.v1_5._model.moe import build_model
from tabldm.v1_5._model.tabular_model import TabularICLModel, default_recipe
from tabldm.v1_5._model.task import Task


class TabLDMModel(TabularICLModel):
    """TabularICLModel that loads a TabLDM training checkpoint.

    Args:
        task: "classification" | "regression".
        device: torch device or None (PyTorch default).
        model_path: path to a v1.5 trainer checkpoint ({"config", "state_dict"}).
            Required: v1.5 weights are not downloaded.
        recipe_mode: "official" (default_recipe) or "matched"
            (GraphSCM-matched, see tabldm.v1_5._model.recipe).
        recipe_params: kwargs for training_matched_recipe (matched mode only).
    """

    def __init__(
        self,
        task,
        device=None,
        model_path: str | None = None,
        recipe_mode: str = "matched",
        recipe_params: dict | None = None,
        official_recipe_params: dict | None = None,
    ) -> None:
        super().__init__(task=task, pretrained=False, device=device)
        if recipe_mode not in ("official", "matched"):
            raise ValueError(f"Unknown recipe_mode: {recipe_mode!r}")
        self.recipe_mode = recipe_mode
        self.recipe_params = dict(recipe_params or {})
        #: Keyword arguments for :func:`tabldm.v1_5._model.recipe.default_recipe` (official mode only).
        self.official_recipe_params = dict(official_recipe_params or {})

        task_key = Task(task)
        if not model_path:
            raise ValueError("model_path is required: v1.5 checkpoints are not downloaded.")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        config, state = evaluation_weights(checkpoint)
        config = dict(config or {})
        del checkpoint  # optimizer / scheduler state is not needed for inference
        if not config:
            raise ValueError(
                f"Checkpoint at {model_path} carries no model config; v1.5 inference needs the "
                "recorded architecture (a bare state_dict is not supported)."
            )
        if checkpoint_is_moe(state) != bool(config.get("moe_num_experts", 0)):
            raise ValueError(
                f"Checkpoint at {model_path} does not match its recorded "
                "config (MoE vs dense). Corrupted or mislabeled checkpoint."
            )
        #: The checkpoint's shape config, read by tabldm.v1_5._sklearn.memory to estimate memory.
        self.memory_config = dict(config)
        model = build_model(config, device=device)
        # build_model already dropped the MoE staging linears, and the
        # trainer saves after dropping, so a strict load must succeed.
        model.load_state_dict(state, strict=True)
        self.models[task_key] = model
        if device is not None:
            # load_state_dict copies values without moving modules, so a
            # submodule built on another device stays there and the first
            # CUDA forward fails deep inside the model (e.g. in a router
            # matmul). Fail here, with the offending parameter names.
            target = device if isinstance(device, torch.device) else torch.device(device)
            stray = [
                name
                for name, param in self.named_parameters()
                if param.device.type != target.type
            ]
            if stray:
                raise RuntimeError(
                    f"Model parameters not on {target}: {stray[:5]} "
                    f"({len(stray)} total)"
                )
        self.eval()

    def default_recipe(self):
        # Overrides the classmethod on TabularICLModel; ICLModel.fit/predict call
        # self.default_recipe() on the instance when recipe=None.
        if self.recipe_mode == "matched":
            from tabldm.v1_5._model.recipe import training_matched_recipe

            return training_matched_recipe(**self.recipe_params)
        return default_recipe(**self.official_recipe_params)
