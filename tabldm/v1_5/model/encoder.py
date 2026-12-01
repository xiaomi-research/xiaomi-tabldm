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
"""Local, opt-in Kumo encoders. Existing attention modules and keys are reused.

Dual stream fuses shared Fourier embeddings before labels are added. Stage
AttnRes mixes same-position histories, separately for features and readouts;
it preserves the original residuals inside each column/row stage. This is a
gated adaptation, not MiTab's partial-block reset algorithm.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

from tabldm.v1_5._vendor.sdm._memory import split_size
from tabldm.v1_5._vendor.sdm.cache import Cache
from tabldm.v1_5._vendor.sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from tabldm.v1_5._vendor.sdm.models.kumo.tabular.row_embedding import RowEmbedding

from tabldm.v1_5.model.config import encoder_config


class DualStreamCellEmbedding(CellEmbedding):
    def __init__(self, base: CellEmbedding, max_span: int):
        # Transfer modules rather than constructing a second encoder. Original
        # parameter names and tensor identities (including optimizer references) survive.
        nn.Module.__init__(self)
        self.channels, self.group_size = base.channels, base.group_size
        self.num_frequencies = base.num_frequencies
        self.num_freq, self.cat_freq = base.num_freq, base.cat_freq
        self.num_lin, self.cat_lin, self.nan_lin = base.num_lin, base.cat_lin, base.nan_lin
        self.max_span = max_span
        self.dual_gate = nn.Parameter(base.num_freq.new_zeros(()))

    def global_shifts(self, columns: int) -> list[int]:
        # Include the anchor column. When there are fewer columns than slots,
        # fall back to the original grouping; distinct slots are impossible.
        if columns <= self.group_size:
            return [(2**i - 1) % columns for i in range(self.group_size)]
        span = min(self.max_span, columns - 1)
        shifts = [0]
        for i in range(1, self.group_size):
            rate = round(span ** (i / max(self.group_size - 1, 1)))
            rate %= columns
            while rate in shifts:
                rate = (rate + 1) % columns
            shifts.append(rate)
        return shifts

    def forward(self, x: Tensor, categorical_mask: Tensor, *,
                train_size: int | None = None, num_columns: Tensor | None = None,
                cache: Cache | None = None, batch_size_limit: int | Literal["auto"] | None = None,
                out: Tensor | None = None) -> Tensor:
        # The original path owns context-only imputation and its cache entry.
        local = super().forward(x, categorical_mask, train_size=train_size,
                                cache=cache, batch_size_limit=batch_size_limit, out=out)
        if cache is not None:
            mean = cache["cell_impute_mean"]
        else:
            mean = x[..., :train_size, :].nanmean(dim=-2, keepdim=True)
            mean = mean.masked_fill(mean.isnan(), 0)
        columns = x.size(-1)
        index = (torch.arange(columns, device=x.device)[:, None]
                 + torch.tensor(self.global_shifts(columns), device=x.device)) % columns
        categorical = categorical_mask[..., None, index]
        freq = torch.where(categorical.unsqueeze(-1), self.cat_freq.float(), self.num_freq.float())
        dtype = (torch.get_autocast_dtype(x.device.type)
                 if torch.is_autocast_enabled(x.device.type) and not torch.is_grad_enabled()
                 else self.num_lin.weight.dtype)
        weight = torch.where(categorical[..., None, None],
                             self.cat_lin.weight.to(dtype), self.num_lin.weight.to(dtype))
        bias = torch.where(categorical[..., None], self.cat_lin.bias, self.num_lin.bias).sum(-2).to(dtype)
        # Bound the extra Fourier workspace in inference. Keep the original
        # _forward kernel so semantic masks, BF16 rounding and missingness agree.
        batch = math.prod(x.shape[:-2])
        bytes_per_row = batch * columns * (4 * self.group_size * self.num_frequencies
                                          + 4 * self.channels) * 4
        chunk = split_size(x.size(-2), bytes_per_row, x.device)
        if isinstance(batch_size_limit, int):
            chunk = min(chunk, max(1, batch_size_limit // max(batch * columns, 1)))
        pieces = []
        for start in range(0, x.size(-2), chunk):
            raw = x[..., start:start + chunk, :]
            missing = raw.isnan()
            filled = torch.where(missing, mean, raw)
            global_embedding = self._forward(filled[..., index], freq, weight, bias,
                                             missing=missing[..., index])
            update = self.dual_gate.to(global_embedding.dtype) * global_embedding
            if torch.is_grad_enabled():
                pieces.append(local[..., start:start + chunk, :, :] + update)
            else:
                local[..., start:start + chunk, :, :].add_(update)
        if torch.is_grad_enabled():
            return torch.cat(pieces, dim=-3) if pieces else local
        return local


class DepthMixer(nn.Module):
    def __init__(self, channels: int, reference: Tensor):
        super().__init__()
        self.score = nn.Parameter(reference.new_zeros(channels))
        self.norm_weight = nn.Parameter(reference.new_ones(channels))
        self.gate = nn.Parameter(reference.new_zeros(()))
        self.last_entropy: Tensor | None = None
        self.last_current_weight: Tensor | None = None

    def forward(self, states: list[Tensor]) -> Tensor:
        current = states[-1]
        # Flatten token positions so inference can chunk the history workspace.
        flat = [state.reshape(-1, state.size(-1)) for state in states]
        tokens, channels = flat[-1].shape
        chunk = split_size(tokens, len(states) * channels * 16, current.device)
        outputs = []
        entropy = current.new_zeros((), dtype=torch.float32)
        current_weight = entropy.clone()
        for start in range(0, tokens, chunk):
            values = torch.stack([state[start:start + chunk] for state in flat]).float()
            normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
            scores = (normalized * self.norm_weight.float() * self.score.float()).sum(-1)
            weights = scores.softmax(dim=0)
            mixed = (weights.unsqueeze(-1) * values).sum(0).to(current.dtype)
            now = flat[-1][start:start + chunk]
            outputs.append(now + self.gate.to(now.dtype) * (mixed - now))
            if self.training:
                with torch.no_grad():
                    entropy += -(weights * weights.clamp_min(1e-20).log()).sum()
                    current_weight += weights[-1].sum()
        if self.training:
            self.last_entropy = entropy.detach() / max(tokens, 1)
            self.last_current_weight = current_weight.detach() / max(tokens, 1)
        return torch.cat(outputs).reshape_as(current) if outputs else current


class RowEmbeddingAttnRes(nn.Module):
    def __init__(self, base: RowEmbedding, history: int, scope: str):
        super().__init__()
        if len(base.row_blocks) < 2:
            raise ValueError("rowcol_attnres requires at least two column/row stages")
        self.channels = base.channels
        self.cell_embedding = base.cell_embedding
        self.y_emb, self.y_lin = base.y_emb, base.y_lin
        self.readout_token = base.readout_token
        self.col_blocks, self.row_blocks, self.norm = base.col_blocks, base.row_blocks, base.norm
        self.history_limit, self.scope = history, scope
        self.stage_mixers = nn.ModuleList([
            nn.ModuleDict({name: DepthMixer(self.channels, self.readout_token)
                           for name in (("readout", "features") if scope == "all" else ("readout",))})
            for _ in range(len(self.row_blocks) - 1)
        ])

    def forward(self, x: Tensor, y: Tensor, categorical_mask: Tensor, *,
                cache: Cache | None = None, num_columns: Tensor | None = None,
                train_size: Tensor | None = None) -> Tensor:
        # num_columns / train_size are the padded-batch arguments of newer sdm; v1.5 inference
        # never pads, so they are always None here.
        assert num_columns is None and train_size is None
        *batch, rows, columns = x.shape
        n_context = y.size(-1)
        k = self.readout_token.size(0)
        features = self.cell_embedding(x, categorical_mask, train_size=n_context,
                                       cache=cache, batch_size_limit="auto")
        if y.numel():
            label = self.y_emb(y) if self.y_emb is not None else self.y_lin(y.unsqueeze(-1))
            features[..., :n_context, :, :] += label.unsqueeze(-2).to(features.dtype)
        readout = self.readout_token.to(features.dtype).view(*(1,) * len(batch), 1, k, self.channels)
        readout = readout.expand(*batch, rows, k, self.channels)
        readout_history = [readout]
        feature_history = [features] if self.scope == "all" else []
        for i, (column_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks)):
            if i:
                mixers = self.stage_mixers[i - 1]
                readout = mixers["readout"](readout_history)
                if self.scope == "all":
                    features = mixers["features"](feature_history)
            query = features.transpose(-2, -3)
            cache_key = f"row_embedding.col_block{i}"
            record = cache is not None and cache.is_recording
            result = column_block(
                query=query,
                key_value=cache[cache_key] if cache is not None and cache.is_replaying
                else query[..., :n_context, :],
                return_key_value=record, batch_size_limit="auto",
            )
            if record:
                encoded, cache[cache_key] = result
            else:
                encoded = result
            state = torch.cat([readout, encoded.transpose(-2, -3)], dim=-2)
            last = i == len(self.row_blocks) - 1
            # The temporary stage input is not a history entry. It may be
            # reused in inference, but stored stage outputs must remain immutable.
            state = row_block(query=state[..., :k, :] if last else state,
                              key_value=state, batch_size_limit="auto",
                              out=None if torch.is_grad_enabled() else
                              state[..., :k, :] if last else state)
            if not last:
                readout, features = state.split([k, columns], dim=-2)
                # Separate storage lets readout-only history release old features.
                readout = readout.clone()
                readout_history.append(readout)
                if self.scope == "all":
                    feature_history.append(features)
                if self.history_limit:
                    readout_history = readout_history[-self.history_limit:]
                    feature_history = feature_history[-self.history_limit:]
        return self.norm(state).flatten(-2)


def install_encoder_extensions(model: nn.Module, config: dict) -> nn.Module:
    cfg = encoder_config(config)
    if cfg.get("dual_stream"):
        model.row_embedding.cell_embedding = DualStreamCellEmbedding(
            model.row_embedding.cell_embedding, cfg["dual_stream_max_span"])
    if cfg.get("rowcol_attnres"):
        model.row_embedding = RowEmbeddingAttnRes(model.row_embedding,
                                                cfg["rowcol_attnres_history"],
                                                cfg["rowcol_attnres_scope"])
    return model
