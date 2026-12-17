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

"""TabLDMModel: load a v2 checkpoint into the TabularICLModel inference harness,
with a selectable recipe."""


from __future__ import annotations


from pathlib import Path
from typing import Optional

import torch

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import LocalEntryNotFoundError

from tabldm.v2._model.config import checkpoint_is_moe, evaluation_weights
from tabldm.v2._model.moe import build_model
from tabldm.v2._model.tabular_model import TabularICLModel, default_recipe
from tabldm.v2._model.task import Task

class TabLDMModel(TabularICLModel):
    """TabularICLModel that loads a TabLDM training checkpoint.

    Args:
        task: "classification" | "regression".
        device: torch device or None (PyTorch default).
        model_path: path to a v2 trainer checkpoint ({"config", "state_dict"}). When
            omitted, the checkpoint is loaded from the Hugging Face Hub cache, or downloaded
            to the cache if ``allow_auto_download`` is True.
        recipe_mode: "official" (default_recipe, the default) or "matched"
            (GraphSCM-matched, see tabldm.v2._model.recipe).
        recipe_params: kwargs for training_matched_recipe (matched mode only).
    """

    def __init__(
        self,
        task,
        device=None,
        model_path: Optional[str | Path] = None,
        allow_auto_download: bool = True,
        recipe_mode: str = "official",
        recipe_params: dict | None = None,
        official_recipe_params: dict | None = None,
    ) -> None:
        super().__init__(task=task, pretrained=False, device=device)
        if recipe_mode not in ("official", "matched"):
            raise ValueError(f"Unknown recipe_mode: {recipe_mode!r}")
        self.recipe_mode = recipe_mode
        self.recipe_params = dict(recipe_params or {})
        #: Keyword arguments for :func:`tabldm.v2._model.recipe.default_recipe` (official mode only).
        self.official_recipe_params = dict(official_recipe_params or {})
        task_key = Task(task)

        self.allow_auto_download = allow_auto_download
        repo_id = "occams/Xiaomi-TabLDM"
        filename = (
            "checkpoints/v2/clf_v2.ckpt"
            if task == "classification"
            else "checkpoints/v2/reg_v2.ckpt"
        )

        if model_path is None:
            try:
                model_path_ = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True))
            except LocalEntryNotFoundError:
                if not self.allow_auto_download:
                    raise ValueError(
                        f"Checkpoint '{filename}' not cached and automatic download is disabled.\n"
                        f"Set allow_auto_download=True to download the checkpoint from Hugging Face Hub ({repo_id})."
                    )
                print(f"Checkpoint '{filename}' not cached.\n Downloading from Hugging Face Hub ({repo_id}).\n")
                model_path_ = Path(hf_hub_download(repo_id=repo_id, filename=filename))
            checkpoint = torch.load(model_path_, map_location="cpu", weights_only=True)
        else:
            model_path_ = Path(model_path) if isinstance(model_path, str) else model_path
            if model_path_.exists():
                checkpoint = torch.load(model_path_, map_location="cpu", weights_only=True)
            else:
                if self.allow_auto_download:
                    print(
                        f"Checkpoint not found at '{model_path_}'.\n"
                        f"Downloading '{filename}' from Hugging Face Hub ({repo_id}) to this location.\n"
                    )
                    model_path_.parent.mkdir(parents=True, exist_ok=True)
                    cache_path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=model_path_.parent)
                    Path(cache_path).rename(model_path_)
                    checkpoint = torch.load(model_path_, map_location="cpu", weights_only=True)
                else:
                    raise ValueError(
                        f"Checkpoint not found at '{model_path_}' and automatic download is disabled.\n"
                        f"Either provide a valid checkpoint path, or set allow_auto_download=True to download "
                        f"'{filename}' from Hugging Face Hub ({repo_id})."
                    )
        self.model_path = model_path_

        config, state = evaluation_weights(checkpoint)
        config = dict(config or {})
        del checkpoint  # optimizer / scheduler state is not needed for inference
        if not config:
            raise ValueError(
                f"Checkpoint at {self.model_path} carries no model config; v2 inference needs the "
                "recorded architecture (a bare state_dict is not supported)."
            )
        if checkpoint_is_moe(state) != bool(config.get("moe_num_experts", 0)):
            raise ValueError(
                f"Checkpoint at {self.model_path} does not match its recorded "
                "config (MoE vs dense). Corrupted or mislabeled checkpoint."
            )
        #: The checkpoint's shape config, read by tabldm.v2._sklearn.memory to estimate memory.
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
            from tabldm.v2._model.recipe import training_matched_recipe

            return training_matched_recipe(**self.recipe_params)
        return default_recipe(**self.official_recipe_params)
