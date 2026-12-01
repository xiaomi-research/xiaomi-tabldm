# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator, Mapping
from typing import cast

import torch
from torch import Tensor

from tabldm.v1_5._vendor.sdm import Stype, TableTensor
from tabldm.v1_5._vendor.sdm.nn._buffer import BufferList
from tabldm.v1_5._vendor.sdm.processing import Processor
from tabldm.v1_5._vendor.sdm.processing.categorical._categorical import (
    _check_categorical_codes,
    _check_categories,
)
from tabldm.v1_5._vendor.sdm.tensor.categorical import _iter_categories


class AddCategoryCounts(Processor):
    """Add the log row count of each categorical value.

    Each eligible column receives one numerical column ``<column>__count``
    holding ``log1p`` of the number of fitted rows sharing the row's code.
    Negative codes (missing or unknown values) share one count.

    Transform inputs must use the fitted per-column category vocabularies.
    Use :class:`~sdm.processing.AlignCategories` before this processor when
    training and transform inputs were tensorized independently.

    Args:
        min_cardinality: A count column is added when its fitted vocabulary
            size exceeds this value. Missing values do not contribute to
            vocabulary size. Defaults to 0.
    """

    handles_stypes = (Stype.categorical,)
    requires_fit = True

    _log_counts: Tensor
    _num_categories: Tensor

    def __init__(self, min_cardinality: int = 0) -> None:
        super().__init__()
        self.min_cardinality = min_cardinality
        self._columns: tuple[str, ...] = ()
        self._categories: BufferList[Tensor] = BufferList()
        self.register_buffer("_log_counts", torch.empty(0))
        self.register_buffer(
            "_num_categories",
            torch.empty(0, dtype=torch.long),
        )

    def get_extra_state(self) -> tuple[str, ...]:
        r""":meta private:"""  # noqa: D415
        return self._columns

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._columns = cast(tuple[str, ...], state)

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        _check_categorical_codes(table)
        categorical = table.categorical
        self._columns = tuple(
            column
            for column, categories in zip(
                table.categorical_columns, _iter_categories(categorical)
            )
            if categories.numel() > self.min_cardinality
        )
        categorical = table.select_columns(self._columns).categorical
        codes = categorical.code  # [*batch, num_rows, num_columns]
        sizes = [
            categories.numel() for categories in _iter_categories(categorical)
        ]
        num_categories = codes.new_tensor(sizes, dtype=torch.long)
        # Negative codes accumulate in the slot behind their column's
        # vocabulary: [*batch, num_columns, max(sizes) + 1].
        slots = torch.where(codes >= 0, codes.long(), num_categories)
        slots = slots.transpose(-2, -1)
        counts = torch.zeros(
            (*codes.shape[:-2], len(sizes), max(sizes, default=0) + 1),
            dtype=torch.long,
            device=codes.device,
        )
        counts.scatter_add_(-1, slots, torch.ones_like(slots))

        dtype = table.numerical.dtype
        count_dtype = (
            torch.float32
            if dtype in {torch.float16, torch.bfloat16}
            else dtype
        )
        self._set_buffer(
            name="_log_counts",
            value=counts.to(count_dtype).log1p().to(dtype),
        )
        self._set_buffer("_num_categories", num_categories)
        self._categories = BufferList(_iter_categories(table.categorical))

    def _transform(self, table: TableTensor) -> TableTensor:
        _check_categories(table, self._categories)
        _check_categorical_codes(table)
        if not self._columns:
            return table
        codes = table.select_columns(self._columns).categorical.code
        slots = torch.where(codes >= 0, codes.long(), self._num_categories)
        counts = self._log_counts.gather(-1, slots.transpose(-2, -1))

        out_table = TableTensor(
            columns={
                Stype.numerical.value: tuple(
                    f"{column}__count" for column in self._columns
                ),
            },
            numerical=counts.transpose(-2, -1).to(table.numerical.dtype),
        )
        return cast(TableTensor, torch.cat([table, out_table], dim=-1))

    def _dynamic_dims(
        self,
    ) -> Iterator[tuple[Tensor, Mapping[int | None, int]]]:
        # [..., N, K + 1] log counts of N count columns with up to K
        # categories and one slot for missing values. The fitted data (`None`)
        # sets K, as it does the number of categories of each list.
        yield self._log_counts, {None: -1}
        for categories in self._categories:
            yield categories, {None: 0}

    def __repr__(self, *, indent: int = 0) -> str:
        if self.min_cardinality == 0:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}"
            f"(min_cardinality={self.min_cardinality!r})"
        )
