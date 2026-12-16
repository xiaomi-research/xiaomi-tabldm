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


"""Per-member random codes for the categorical columns (the ``cat_random`` option).

The model reads a categorical column through its integer codes, so the *order* of the categories
is part of what an ensemble member sees. This processor gives every member its own random
permutation of those codes: the decoded values are unchanged, only the code a member reads moves.
Paired with a random shuffle of the classification target (the estimator switches
``ShuffleCategories`` to ``method="random"``), each member sees a different labelling of the same
table, which is the augmentation used by the reference binary evaluation.

Column selection (one rule per mode):

* ``"auto"`` (default): the ``columns`` passed in, or, when none were, every column with 2 to 9
  observed values. Both categorical blocks and numerical columns holding category codes are
  eligible, because the model types low-cardinality numerical columns as categorical.
* ``"all_categorical"``: every categorical-stype column, plus the ``columns`` passed in,
  independent of cardinality.
* ``"by_idx"``: only the ``columns`` passed in; no column when none were.

``selected`` holds the original positions of the columns that survived the estimator's feature
cap, in table order, so ``columns`` (original positions) can be matched against the table the
recipe receives. ``None`` means nothing was dropped and position ``i`` is original column ``i``.

The permutation is drawn once per fit, from ``random_state``, member by member in order.
"""

from __future__ import annotations

import random

import torch

from tabldm.v1_5._model import CategoricalTensor, EnsembleTable, Stype, TableTensor
from tabldm.v1_5._model.preprocess_core import EnsembleProcessor

_MODES = ("auto", "all_categorical", "by_idx")


class _CategoryMapping(torch.nn.Module):
    """Maps the observed values of one column to shuffled codes (unknown values to code 0)."""

    def __init__(self, values: torch.Tensor, codes: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("values", values)
        self.register_buffer("codes", codes)

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        result = torch.full_like(values, torch.nan)
        observed = torch.isfinite(values)
        if self.values.numel() and observed.any():
            positions = torch.searchsorted(self.values, values[observed].contiguous())
            bounded = positions.clamp(max=self.values.numel() - 1)
            known = (positions < self.values.numel()) & (self.values[bounded] == values[observed])
            result[observed] = torch.where(known, self.codes[bounded], self.codes[0]).to(result.dtype)
        return result


class RandomCategoryCodes(EnsembleProcessor):
    """Give every ensemble member its own random codes for the selected columns.

    Args:
        columns: Original positions of the columns to randomize; ``None`` falls back to the
            mode's own rule. Positions index the estimator's input, before the feature cap.
        selected: Original positions of the columns still present after the feature cap, in
            table order; ``None`` means all columns were kept.
        mode: ``"auto"``, ``"all_categorical"`` or ``"by_idx"``; see the module docstring.
        min_levels: ``"auto"`` mode lower bound, exclusive.
        max_levels: ``"auto"`` mode upper bound, exclusive.
        random_state: Seed of the per-member permutations.
    """

    handles_stypes = (Stype.numerical, Stype.categorical)
    requires_fit = True

    def __init__(
        self,
        columns=None,
        selected=None,
        *,
        mode: str = "auto",
        min_levels: int = 2,
        max_levels: int = 10,
        random_state: int = 0,
    ) -> None:
        super().__init__()
        if mode not in _MODES:
            raise ValueError(f"Unknown mode {mode!r}. Use one of {_MODES}.")
        self.columns = None if columns is None else [int(c) for c in columns]
        self.selected = None if selected is None else [int(c) for c in selected]
        self.mode = mode
        self.min_levels = int(min_levels)
        self.max_levels = int(max_levels)
        self.random_state = int(random_state)
        self.member_mappings_ = torch.nn.ModuleList()
        self.member_columns_: list[list[tuple[Stype, int]]] = []

    @staticmethod
    def _column_values(table: TableTensor, stype: Stype, column: int) -> torch.Tensor:
        """The decoded values of one column, float64, NaN for missing."""
        if stype == Stype.numerical:
            return table.numerical[..., column].to(torch.float64)
        codes = table.categorical.code[..., column]
        values = torch.full(codes.shape, torch.nan, dtype=torch.float64, device=table.device)
        known = codes >= 0
        values[known] = table.categorical.categories[column][codes[known].long()].to(torch.float64)
        return values

    def _fit_ensemble(self, ensemble_table: EnsembleTable, *, generator=None) -> None:
        rng = random.Random(self.random_state)
        self.member_mappings_ = torch.nn.ModuleList()
        self.member_columns_ = []
        requested = None if self.columns is None else set(self.columns)
        by_idx = self.mode == "by_idx"
        all_categorical = self.mode == "all_categorical"
        width = int(ensemble_table[0].size(-1))
        selected = list(range(width)) if self.selected is None else self.selected
        for member in range(len(ensemble_table)):
            table = ensemble_table[member]
            selected_columns = []
            mappings = torch.nn.ModuleList()
            for local_index, original_index in enumerate(selected):
                cat_name = f"cat_{local_index}"
                num_name = f"num_{local_index}"
                if cat_name in table.columns[Stype.categorical]:
                    stype = Stype.categorical
                    block_index = list(table.columns[stype]).index(cat_name)
                elif num_name in table.columns[Stype.numerical]:
                    stype = Stype.numerical
                    block_index = list(table.columns[stype]).index(num_name)
                else:
                    continue
                values = self._column_values(table, stype, block_index)
                n_unique = torch.unique(values[torch.isfinite(values)]).numel()
                if by_idx:
                    use_column = requested is not None and int(original_index) in requested
                elif all_categorical:
                    use_column = stype == Stype.categorical or (
                        requested is not None and int(original_index) in requested
                    )
                elif requested is not None:
                    use_column = int(original_index) in requested
                else:
                    use_column = self.min_levels < n_unique < self.max_levels
                if not use_column:
                    continue
                vocabulary = torch.unique(values[torch.isfinite(values)], sorted=True)
                codes = list(range(vocabulary.numel()))
                rng.shuffle(codes)
                mappings.append(
                    _CategoryMapping(
                        vocabulary,
                        torch.tensor(codes, device=table.device, dtype=torch.int64),
                    )
                )
                selected_columns.append((stype, block_index))
            self.member_columns_.append(selected_columns)
            self.member_mappings_.append(mappings)

    def _transform_ensemble(self, ensemble_table: EnsembleTable) -> EnsembleTable:
        if len(ensemble_table) != len(self.member_mappings_):
            raise ValueError("cat-random requires the fitted number of ensemble members")
        tables = []
        for member, mappings in enumerate(self.member_mappings_):
            table = ensemble_table[member]
            numerical = table.numerical.clone()
            categorical = table.categorical
            codes = categorical.code.clone()
            categories = list(categorical.categories)
            for (stype, index), mapping in zip(self.member_columns_[member], mappings, strict=True):
                values = mapping.transform(self._column_values(table, stype, index))
                if stype == Stype.numerical:
                    numerical[..., index] = values.to(numerical.dtype)
                else:
                    codes[..., index] = values.nan_to_num(nan=-1).to(codes.dtype)
                    categories[index] = torch.arange(
                        mapping.values.numel(), device=table.device, dtype=torch.int64
                    )
            tables.append(
                table.replace_blocks(
                    numerical=numerical,
                    categorical=CategoricalTensor(codes, categories=categories),
                )
            )
        return EnsembleTable.from_tables(tables, member_table_ids=list(range(len(tables))))
