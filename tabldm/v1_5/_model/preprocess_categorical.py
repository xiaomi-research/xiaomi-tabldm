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

"""Categorical and datetime column processors."""


import os
import torch
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, cast
from torch import Tensor


from tabldm.v1_5._model._utils import NaT
from tabldm.v1_5._model.ensemble import EnsembleTable
from tabldm.v1_5._model.layers import BufferList
from tabldm.v1_5._model.preprocess_core import EnsembleProcessor, Processor
from tabldm.v1_5._model.relational import join_index
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.tensor_categorical import _iter_categories, CategoricalTensor
from tabldm.v1_5._model.tensor_columnar import ColumnarTensor
from tabldm.v1_5._model.tensor_string import StringTensor
from tabldm.v1_5._model.tensor_table import TableTensor
from tabldm.v1_5._model.tensor_var_len import _cat, _contiguous


def _check_categorical_codes(table: TableTensor) -> None:
    """Raise if a categorical code exceeds its column's category vocabulary.

    Negative codes encode missing values and are allowed.

    Args:
        table: The table whose categorical codes are validated.
    """
    if os.getenv("TABLDM_ENABLE_CATEGORY_CHECKS", "1") == "0":
        return
    columns = table.categorical_columns
    categorical = table.categorical
    for index, category in enumerate(_iter_categories(categorical)):
        codes = categorical.code[..., index]
        message = (
            f"Categorical column {columns[index]!r} contains a code "
            "outside its category vocabulary."
        )
        if torch.compiler.is_compiling():
            valid = (codes < category.numel()).all().to("cpu")
            torch._assert_async(valid, message)
        elif (codes >= category.numel()).any():
            raise ValueError(message)


def _check_categories(
    table: TableTensor,
    categories: BufferList[Tensor],
) -> None:
    """Raise if a category vocabulary differs from the fitted one.

    Args:
        table: The table whose category vocabularies are validated.
        categories: The fitted category vocabulary of every column.
    """
    if os.getenv("TABLDM_ENABLE_CATEGORY_CHECKS", "1") == "0":
        return
    columns = table.categorical_columns
    categorical = table.categorical
    if categorical.code.size(-1) != len(categories):
        raise ValueError(
            f"Expected {len(categories)} fitted categorical "
            f"columns (got {len(columns)})."
        )
    for index, (actual, expected) in enumerate(
        zip(_iter_categories(categorical), categories)
    ):
        # 'AlignCategories' outputs the fitted vocabulary objects themselves,
        # so skip the comparison, which compiled code cannot evaluate.
        if actual is expected:
            continue
        expected = expected.to(device=actual.device)
        if not actual.equal(expected):
            raise ValueError(
                "Expected the category vocabulary for categorical column "
                f"{columns[index]!r} to match the fitted values and order. "
                "Use 'AlignCategories' before this processor for "
                "independently tensorized inputs."
            )


# ---- align ----

_UNSIGNED_DTYPES = frozenset({torch.uint16, torch.uint32, torch.uint64})


class AlignCategories(EnsembleProcessor):
    """Align categorical columns to categories observed during fitting.

    A categorical column stores each value as an integer code indexing an
    ordered list of categories. Separately created tables can use different
    codes for the same value. Fitting learns the category list for each column,
    and transforming remaps another table to use it. Missing values and
    categories not retained during fitting receive code ``-1``.

    Args:
        sort_by: How to order fitted categories.
            ``"code"`` keeps observed categories in original order.
            ``"frequency"`` orders observed categories by descending frequency.
            ``"value"`` orders observed categories by ascending value.
        min_frequency: Minimum number of observations required to retain a
            category. Values of rarer categories receive code ``-1``.
            Must be positive.

    >>> import pandas as pd
    >>> from tabldm.v1_5._model import TableTensor
    >>> from tabldm.v1_5._model.preprocess_categorical import AlignCategories
    >>> table1 = TableTensor.from_pandas(
    ...     pd.DataFrame({"color": ["red", "blue", "red"]}),
    ...     stypes={"color": "categorical"},
    ... )
    >>> table2 = TableTensor.from_pandas(
    ...     pd.DataFrame({"color": ["blue", "green", None]}),
    ...     stypes={"color": "categorical"},
    ... )
    >>> table1.categorical.categories[0].tolist()
    ['red', 'blue']
    >>> table2.categorical.categories[0].tolist()
    ['blue', 'green']
    >>> table2.categorical.code[:, 0].tolist()
    [0, 1, -1]
    >>> processor = AlignCategories().fit(table1)
    >>> table2 = processor.transform(table2)
    >>> table2.categorical.categories[0].tolist()
    ['red', 'blue']
    >>> table2.categorical.code[:, 0].tolist()
    [1, -1, -1]

    Here, ``"blue"`` changes from code ``0`` to ``1``, while unseen
    ``"green"`` and the missing value use ``-1``.
    """

    handles_stypes = (Stype.categorical,)
    requires_fit = True

    def __init__(
        self,
        sort_by: Literal["code", "frequency", "value"] = "code",
        *,
        min_frequency: int = 1,
    ) -> None:
        super().__init__()
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")
        self.sort_by = sort_by
        self.min_frequency = min_frequency
        self._categories: BufferList[BufferList[Tensor]] = BufferList()

    def _fit_column(
        self,
        input_categories: Tensor,
        codes: Tensor,
        *,
        align_codes: bool,
    ) -> tuple[tuple[Tensor, ...], Tensor | None]:
        batch_size = codes.size(0)
        if input_categories.numel() == 0:
            aligned_codes = torch.full_like(codes, -1) if align_codes else None
            return (input_categories,) * batch_size, aligned_codes

        mask = codes >= 0
        indices = codes.clamp_min(0).long()
        # Count categories independently per batch: [B, N] -> [B, K].
        counts = codes.new_zeros((batch_size, input_categories.numel()))
        counts.scatter_add_(1, indices, mask.to(codes.dtype))

        if self.sort_by == "frequency":
            order = counts.argsort(dim=1, descending=True, stable=True)
            ordered_categories = input_categories
        elif self.sort_by == "value":
            if (
                input_categories.is_cuda
                and input_categories.dtype in _UNSIGNED_DTYPES
            ):
                key = input_categories.to(torch.int64)
                if input_categories.dtype == torch.uint64:
                    # Map unsigned integer order onto signed integer order.
                    key = key.bitwise_xor(torch.iinfo(torch.int64).min)
                perm = key.argsort()
                ordered_categories = input_categories.index_select(0, perm)
            else:
                ordered_categories, perm = input_categories.sort()
            order = perm.expand(batch_size, -1)
        else:
            assert self.sort_by == "code"
            order = torch.arange(
                input_categories.numel(),
                device=codes.device,
            ).expand(batch_size, -1)
            ordered_categories = input_categories

        observed = counts.gather(1, order) >= self.min_frequency
        # Only ragged vocabularies require per-batch materialization.
        fitted_categories = []
        for batch_index in range(batch_size):
            selected_indices = order[batch_index, observed[batch_index]]
            if (
                selected_indices.numel() == input_categories.numel()
                and self.sort_by != "frequency"
            ):
                fitted_categories.append(ordered_categories)
            elif (
                input_categories.dtype in _UNSIGNED_DTYPES
                and input_categories.is_cpu
            ):
                # PyTorch CPU index_select is not implemented for these dtypes.
                fitted_categories.append(input_categories[selected_indices])
            else:
                fitted_categories.append(
                    input_categories.index_select(0, selected_indices)
                )

        if not align_codes:
            return tuple(fitted_categories), None

        rank = observed.cumsum(dim=1, dtype=codes.dtype) - 1
        lookup = torch.full_like(counts, -1)
        lookup.scatter_(1, order, torch.where(observed, rank, -1))
        aligned_codes = torch.where(mask, lookup.gather(1, indices), -1)
        return tuple(fitted_categories), aligned_codes

    def _fit_columns(
        self,
        table: TableTensor,
        *,
        align_codes: bool,
    ) -> tuple[tuple[tuple[Tensor, ...], ...], Tensor | None]:
        codes = table.categorical.code
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        aligned_codes = torch.full_like(codes, -1) if align_codes else None

        # Accumulate ragged vocabularies in batch-major order: [batch][column].
        categories_by_batch: list[list[Tensor]] = [
            [] for _ in range(codes.size(0))
        ]
        for column_index, input_categories in enumerate(
            _iter_categories(table.categorical)
        ):
            fitted_categories, aligned_column_codes = self._fit_column(
                input_categories=input_categories,
                codes=codes[..., column_index],
                align_codes=align_codes,
            )
            if aligned_codes is not None:
                assert aligned_column_codes is not None
                aligned_codes[..., column_index] = aligned_column_codes
            for batch_categories, column_categories in zip(
                categories_by_batch,
                fitted_categories,
                strict=True,
            ):
                batch_categories.append(column_categories)

        fitted_categories = tuple(
            tuple(batch_categories) for batch_categories in categories_by_batch
        )
        return fitted_categories, aligned_codes

    def _fit_and_align(
        self,
        table: TableTensor,
    ) -> tuple[tuple[tuple[Tensor, ...], ...], tuple[TableTensor, ...]]:
        single_table = table.categorical.code.dim() == 2
        fitted_categories, aligned_codes = self._fit_columns(
            table,
            align_codes=True,
        )
        assert aligned_codes is not None
        aligned_tables = tuple(
            (table if single_table else table[batch_index]).replace_blocks(
                categorical=CategoricalTensor(
                    aligned_codes[batch_index],
                    categories=batch_categories,
                ),
            )
            for batch_index, batch_categories in enumerate(fitted_categories)
        )
        return fitted_categories, aligned_tables

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        fitted_categories, _ = self._fit_columns(
            table,
            align_codes=False,
        )
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        fitted_categories, aligned_tables = self._fit_and_align(table)
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )
        return aligned_tables[0]

    def _transform(self, table: TableTensor) -> TableTensor:
        return self._align_to_categories(
            table,
            cast(Sequence[Sequence[Tensor]], self._categories),
        )[0]

    def _dynamic_dims(
        self,
    ) -> Iterator[tuple[Tensor, Mapping[int | None, int]]]:
        # The fitted data (`None`) sets the number of categories, the only
        # dimension (0) of each list.
        for categories in self._categories:
            for category in categories:
                yield category, {None: 0}

    @staticmethod
    def _member_table_ids(
        ensemble_table: EnsembleTable,
    ) -> tuple[int, ...]:
        group_offsets = []
        offset = 0
        for group in ensemble_table._iter_groups():
            group_offsets.append(offset)
            offset += group.size(0)

        # TODO: Replace this private access with a public EnsembleTable
        # operation returning flattened tables and member table IDs.
        return tuple(
            group_offsets[group_index] + position
            for group_index, position in ensemble_table._locations
        )

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        fitted_categories = []
        for group in ensemble_table._iter_groups():
            group_categories, _ = self._fit_columns(
                group,
                align_codes=False,
            )
            fitted_categories.extend(group_categories)
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        fitted_categories = []
        aligned_tables = []
        for group in ensemble_table._iter_groups():
            group_categories, group_tables = self._fit_and_align(group)
            fitted_categories.extend(group_categories)
            aligned_tables.extend(group_tables)

        member_table_ids = self._member_table_ids(ensemble_table)
        output = ensemble_table.replace_tables(
            tables=aligned_tables,
            member_table_ids=member_table_ids,
        )
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )
        return output

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        table_ids = self._member_table_ids(ensemble_table)
        aligned_tables = []
        offset = 0
        for group in ensemble_table._iter_groups():
            end = offset + group.size(0)
            aligned_tables.extend(
                self._align_to_categories(
                    group,
                    tuple(
                        cast(Sequence[Tensor], self._categories[index])
                        for index in range(offset, end)
                    ),
                )
            )
            offset = end

        return ensemble_table.replace_tables(
            tables=aligned_tables,
            member_table_ids=table_ids,
        )

    @staticmethod
    def _string_category_lookups(
        input_categories: tuple[StringTensor, ...],
        fitted_categories: tuple[Tensor, ...],
        codes: Tensor,
    ) -> tuple[Tensor, ...]:
        if not input_categories:
            return ()
        # StringTensor does not handle this custom op. Pass its underlying
        # tensors and layout without copying the string data.
        inputs, input_layout = _flatten_strings(input_categories)
        fitted, fitted_layout = _flatten_strings(fitted_categories)
        lookup = _string_category_lookup(
            inputs=inputs,
            input_layout=input_layout,
            fitted=fitted,
            fitted_layout=fitted_layout,
            codes=codes,
        )
        return lookup.split(
            [category.numel() for category in input_categories]
        )

    @staticmethod
    def _category_lookup(
        input_categories: Tensor,
        fitted_categories: Tensor,
        codes: Tensor,
    ) -> Tensor:
        if fitted_categories.numel() == 0:
            return codes.new_full((input_categories.numel(),), -1)

        comparable_categories = input_categories
        sorted_categories = fitted_categories
        if (
            comparable_categories.dtype == torch.bool
            or comparable_categories.dtype in _UNSIGNED_DTYPES
        ):
            comparable_categories = comparable_categories.to(torch.int64)
            sorted_categories = sorted_categories.to(torch.int64)

        sorted_categories, perm = sorted_categories.sort()
        position = torch.searchsorted(
            sorted_categories,
            comparable_categories,
        )
        position = position.clamp(max=sorted_categories.numel() - 1)
        match = sorted_categories[position] == comparable_categories
        return torch.where(match, perm[position].to(codes.dtype), -1)

    def _align_to_categories(
        self,
        table: TableTensor,
        fitted_categories: Sequence[Sequence[Tensor]],
    ) -> tuple[TableTensor, ...]:
        codes = table.categorical.code
        single_table = codes.dim() == 2
        if single_table:
            codes = codes.unsqueeze(0)
        aligned_codes = torch.full_like(codes, -1)
        # Keyed by the fitted categories themselves, as `id()` would bind
        # compiled code to the tensors of a single fit.
        lookups_by_column: list[dict[Tensor, Tensor]] = [
            {} for _ in range(codes.size(-1))
        ]
        string_requests: list[tuple[int, StringTensor, Tensor]] = []
        for column_index, input_categories in enumerate(
            _iter_categories(table.categorical)
        ):
            if input_categories.numel() == 0:
                continue

            lookup_by_categories = lookups_by_column[column_index]
            pending_categories: set[Tensor] = set()
            for batch_categories in fitted_categories:
                column_categories = batch_categories[column_index]
                if (
                    column_categories in lookup_by_categories
                    or column_categories in pending_categories
                ):
                    continue
                if column_categories.numel() == 0:
                    lookup_by_categories[column_categories] = codes.new_full(
                        (input_categories.numel(),),
                        -1,
                    )
                    continue
                if isinstance(input_categories, StringTensor) != isinstance(
                    column_categories, StringTensor
                ):
                    raise NotImplementedError(
                        "Cannot align string categories with non-string "
                        "categories"
                    )
                if isinstance(input_categories, StringTensor):
                    pending_categories.add(column_categories)
                    string_requests.append(
                        (column_index, input_categories, column_categories)
                    )
                    continue
                lookup_by_categories[column_categories] = (
                    self._category_lookup(
                        input_categories,
                        column_categories,
                        codes,
                    )
                )

        string_lookups = self._string_category_lookups(
            input_categories=tuple(
                input_categories for _, input_categories, _ in string_requests
            ),
            fitted_categories=tuple(
                fitted_categories
                for _, _, fitted_categories in string_requests
            ),
            codes=codes,
        )
        for (column_index, _, column_categories), lookup in zip(
            string_requests,
            string_lookups,
            strict=True,
        ):
            lookups_by_column[column_index][column_categories] = lookup

        for column_index, input_categories in enumerate(
            _iter_categories(table.categorical)
        ):
            if input_categories.numel() == 0:
                continue
            lookup_by_categories = lookups_by_column[column_index]
            lookups = [
                lookup_by_categories[batch_categories[column_index]]
                for batch_categories in fitted_categories
            ]
            column_codes = codes[..., column_index]
            mask = column_codes >= 0
            lookup = torch.stack(lookups)
            indices = column_codes.clamp_min(0).long()
            aligned_codes[..., column_index] = torch.where(
                mask,
                lookup.gather(1, indices),
                -1,
            )

        return tuple(
            (table if single_table else table[batch_index]).replace_blocks(
                categorical=CategoricalTensor(
                    aligned_codes[batch_index],
                    categories=tuple(batch_categories),
                ),
            )
            for batch_index, batch_categories in enumerate(fitted_categories)
        )

    def __repr__(self, *, indent: int = 0) -> str:
        arguments = []
        if self.sort_by != "code":
            arguments.append(f"sort_by={self.sort_by!r}")
        if self.min_frequency != 1:
            arguments.append(f"min_frequency={self.min_frequency!r}")
        if not arguments:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}({', '.join(arguments)})"
        )


def _flatten_strings(
    categories: tuple[Tensor, ...],
) -> tuple[list[Tensor | None], list[int]]:
    """Pack vocabulary tensors and their (length, stride, offset) metadata."""
    tensors: list[Tensor | None] = []
    layout: list[int] = []
    for category in categories:
        category = cast(StringTensor, category)
        tensors.extend((category._data, category._offset, category._valid))
        layout.extend(
            (
                category.numel(),
                category.stride(0),
                category._logical_storage_offset,
            )
        )
    return tensors, layout


def _unflatten_strings(
    tensors: list[Tensor | None], layout: list[int]
) -> tuple[StringTensor, ...]:
    """Rebuild string views over the same tensors for the join."""
    return tuple(
        StringTensor(
            data=cast(Tensor, tensors[3 * i]),
            offset=cast(Tensor, tensors[3 * i + 1]),
            valid=tensors[3 * i + 2],
            size=(layout[3 * i],),
            stride=(layout[3 * i + 1],),
            storage_offset=layout[3 * i + 2],
        )
        for i in range(len(layout) // 3)
    )


def _concatenate_strings(categories: tuple[StringTensor, ...]) -> StringTensor:
    # Calling torch.cat here fails on StringTensor during compiled execution.
    # Call the base concatenation implementation directly.
    contiguous = tuple(
        category if category.is_contiguous() else _contiguous(category)
        for category in categories
    )
    return cast(StringTensor, _cat(contiguous))


@torch.library.custom_op("tabldm::string_category_lookup", mutates_args=())
def _string_category_lookup(
    inputs: list[Tensor | None],
    input_layout: list[int],
    fitted: list[Tensor | None],
    fitted_layout: list[int],
    codes: Tensor,
) -> Tensor:
    """Keep the backend join's dynamic row pairs inside a fixed-size lookup."""
    input_categories = _unflatten_strings(inputs, input_layout)
    fitted_categories = _unflatten_strings(fitted, fitted_layout)
    # Pair IDs for each input category: (total_input_categories,).
    left_pair = torch.cat(
        [
            codes.new_full((categories.numel(),), pair_index)
            for pair_index, categories in enumerate(input_categories)
        ]
    )
    # Pair IDs for each fitted category: (total_fitted_categories,).
    right_pair = torch.cat(
        [
            codes.new_full((categories.numel(),), pair_index)
            for pair_index, categories in enumerate(fitted_categories)
        ]
    )
    left_index, right_index = join_index(
        left_table=TableTensor(
            columns={"id": ("pair", "value")},
            id=ColumnarTensor(
                (left_pair, _concatenate_strings(input_categories)),
            ),
        ),
        right_table=TableTensor(
            columns={"id": ("pair", "value")},
            id=ColumnarTensor(
                (right_pair, _concatenate_strings(fitted_categories)),
            ),
        ),
        left_keys=["pair", "value"],
        right_keys=["pair", "value"],
        dtype=codes.dtype,
    )
    fitted_codes = torch.cat(
        [
            torch.arange(
                categories.numel(),
                dtype=codes.dtype,
                device=codes.device,
            )
            for categories in fitted_categories
        ]
    )
    # Fitted code for each input category: (total_input_categories,).
    lookup = codes.new_full(
        (sum(categories.numel() for categories in input_categories),),
        -1,
    )
    lookup[left_index] = fitted_codes[right_index]
    return lookup


@_string_category_lookup.register_fake
def _string_category_lookup_fake(
    inputs: list[Tensor | None],
    input_layout: list[int],
    fitted: list[Tensor | None],
    fitted_layout: list[int],
    codes: Tensor,
) -> Tensor:
    # E.g. inputs ["red", "blue", "unknown"], fitted ["blue", "red"]:
    # real lookup [1, 0, -1]; the fake result only describes its shape (3,).
    return codes.new_empty((sum(input_layout[::3]),))


class AddCategoryCounts(Processor):
    """Add the log row count of each categorical value.

    Each eligible column receives one numerical column ``<column>__count``
    holding ``log1p`` of the number of fitted rows sharing the row's code.
    Negative codes (missing or unknown values) share one count.

    Transform inputs must use the fitted per-column category vocabularies.
    Use ``AlignCategories`` before this processor when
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


class ShuffleCategories(EnsembleProcessor):
    """Permute the integer codes of categorical columns.

    One permutation per categorical column is drawn when the processor is
    fitted. Codes and their corresponding category vectors are permuted
    together so decoded values remain unchanged. Negative codes represent
    missing values and are preserved unchanged. Only categorical columns
    are supported; use ``StypeDispatch`` to apply this
    processor to the categorical block of a mixed table.

    Args:
        method: Permutation strategy. ``"random"`` remaps codes
            with an independent permutation. ``"shift"`` uses a cyclic
            offset, cycling through every offset in random order.
    """

    handles_stypes = (Stype.categorical,)
    requires_fit = True

    def __init__(
        self,
        method: Literal["shift", "random"] = "random",
    ) -> None:
        super().__init__()
        self.method = method
        self._permutations: BufferList[BufferList[Tensor]] = BufferList()
        self._permutation_ids: tuple[int, ...] = ()

    def get_extra_state(self) -> tuple[int, ...]:
        r""":meta private:"""  # noqa: D415
        return self._permutation_ids

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._permutation_ids = cast(tuple[int, ...], state)

    def _draw_permutations(
        self,
        table: TableTensor,
        *,
        unused_offsets: dict[tuple[str, int], Tensor],
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        device = table.categorical.device
        permutations: list[Tensor] = []
        for column_index, category in enumerate(table.categorical.categories):
            n_classes = category.numel()
            if n_classes <= 1:
                permutation = torch.arange(n_classes, device=device)
            elif self.method == "shift":
                column_name = table.categorical_columns[column_index]
                key = (column_name, n_classes)
                offsets = unused_offsets.get(key)
                if offsets is None or offsets.numel() == 0:
                    offsets = torch.randperm(
                        n_classes,
                        generator=generator,
                        device=device,
                    )
                offset = offsets[:1]
                unused_offsets[key] = offsets[1:]
                permutation = (
                    torch.arange(n_classes, device=device) - offset
                ) % n_classes
            else:
                assert self.method == "random"
                permutation = torch.randperm(
                    n_classes,
                    generator=generator,
                    device=device,
                )
            permutations.append(permutation)
        return permutations

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:

        permutations_by_id = []
        permutation_ids = []
        permutation_id_by_key: dict[tuple[tuple[int, ...], ...], int] = {}

        # (column name, n_classes) -> unused cyclic offsets for that column.
        unused_offsets: dict[tuple[str, int], Tensor] = {}
        for member_id in range(len(ensemble_table)):
            permutations = self._draw_permutations(
                ensemble_table[member_id],
                unused_offsets=unused_offsets,
                generator=generator,
            )
            key = tuple(
                tuple(permutation.tolist()) for permutation in permutations
            )
            permutation_id = permutation_id_by_key.get(key)
            if permutation_id is None:
                permutation_id = len(permutations_by_id)
                permutation_id_by_key[key] = permutation_id
                permutations_by_id.append(permutations)
            permutation_ids.append(permutation_id)

        self._permutations = BufferList(
            BufferList(permutations) for permutations in permutations_by_id
        )
        self._permutation_ids = tuple(permutation_ids)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if len(self._permutation_ids) != len(ensemble_table):
            raise RuntimeError(
                "ShuffleCategories must be fitted with the same number of "
                "ensemble members before transform."
            )

        member_ids_by_permutation: dict[int, list[int]] = {}
        for member_id, permutation_id in enumerate(self._permutation_ids):
            member_ids_by_permutation.setdefault(permutation_id, []).append(
                member_id
            )

        if len(member_ids_by_permutation) == len(ensemble_table):
            member_tables: list[TableTensor] = []
            for member_id, permutation_id in enumerate(self._permutation_ids):
                permutations = self._permutations[permutation_id]
                member_tables.append(
                    self._permute(
                        ensemble_table[member_id],
                        permutations,
                    )
                )
            return EnsembleTable.from_tables(
                tables=member_tables,
                member_table_ids=range(len(ensemble_table)),
            )

        outputs: dict[int, EnsembleTable] = {}
        for permutation_id, member_ids in member_ids_by_permutation.items():
            selected = ensemble_table[member_ids]
            permutations = self._permutations[permutation_id]
            outputs[permutation_id] = selected.replace_groups(
                [
                    self._permute(group, permutations)
                    for group in selected._iter_groups()
                ]
            )

        output_tables = []
        member_ids = []
        next_member_id_by_permutation: dict[int, int] = {}
        for permutation_id in self._permutation_ids:
            output_tables.append(outputs[permutation_id])
            member_id = next_member_id_by_permutation.get(permutation_id, 0)
            member_ids.append(member_id)
            next_member_id_by_permutation[permutation_id] = member_id + 1

        return ensemble_table.gather_members(
            tables=output_tables,
            member_ids=member_ids,
        )

    @staticmethod
    def _permute(
        table: TableTensor,
        permutations: BufferList[Tensor],
    ) -> TableTensor:
        code = table.categorical.code.clone()
        valid_mask = table.categorical.isfinite()
        categories: list[Tensor] = []
        for index, category in zip(
            range(len(permutations)),
            _iter_categories(table.categorical),
            strict=True,
        ):
            permutation = permutations[index]
            codes = code[..., index]
            valid = valid_mask[..., index]
            if permutation.numel() > 0:
                mapped = permutation[codes.clamp_min(0).long()]
                code[..., index] = torch.where(
                    valid, mapped.to(codes.dtype), codes
                )
            categories.append(category[permutation.argsort()])

        categorical = CategoricalTensor(
            code=code,
            categories=categories,
        )
        return table.replace_blocks(categorical=categorical)

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}(method={self.method!r})"
        )


# ---- calendar ----

US_PER_MINUTE = 60 * 1_000_000
US_PER_HOUR = 60 * US_PER_MINUTE
US_PER_DAY = 24 * US_PER_HOUR


class AddCalendarFields(Processor):
    r"""Add numerical calendar fields derived from datetime columns.

    Args:
        fields: The calendar fields to add.
        encoding: How to encode each field. ``"raw"`` uses raw integer values.
            ``"cyclic"`` uses sine and cosine values.
    """

    handles_stypes = (Stype.datetime,)
    requires_fit = False

    def __init__(
        self,
        fields: Sequence[
            Literal[
                "minute",
                "hour",
                "weekday",
                "day_of_month",
                "month",
            ]
        ],
        encoding: Literal["raw", "cyclic"] = "raw",
    ) -> None:
        super().__init__()

        if len(fields) != len(set(fields)):
            raise ValueError("Expected datetime fields to be unique")

        self.fields = fields
        self.encoding = encoding

    def _transform(self, table: TableTensor) -> TableTensor:
        if len(self.fields) == 0:
            return table

        datetime = table.datetime
        na_mask = datetime == NaT

        days: Tensor | None = None
        if len({"weekday", "day_of_month", "month"} & set(self.fields)) > 0:
            days = datetime.div(US_PER_DAY, rounding_mode="floor")

        year = month = day = None
        if len({"day_of_month", "month"} & set(self.fields)) > 0:
            assert days is not None
            year, month, day = _civil_from_days(days)

        time_of_day: Tensor | None = None
        if len({"minute", "hour"} & set(self.fields)) > 0:
            time_of_day = datetime.remainder(US_PER_DAY)

        outs: dict[str, Tensor] = {}
        for field in self.fields:
            if field == "minute":
                assert time_of_day is not None
                out = time_of_day.div(US_PER_MINUTE, rounding_mode="floor")
                outs[field] = out.remainder(60)
                continue

            if field == "hour":
                assert time_of_day is not None
                out = time_of_day.div(US_PER_HOUR, rounding_mode="floor")
                outs[field] = out
                continue

            if field == "weekday":
                assert days is not None
                outs[field] = (days + 3).remainder(7)
                continue

            if field == "month":
                assert month is not None
                outs[field] = month - 1
                continue

            if field == "day_of_month":
                assert day is not None
                outs[field] = day - 1
                continue

            raise ValueError(
                f"{self.__class__.__name__!r} received unsupported "
                f"field {field!r}"
            )

        if self.encoding == "cyclic":
            for field, out in outs.items():
                if field == "minute":
                    outs[field] = out / 60.0
                elif field == "hour":
                    outs[field] = out / 24.0
                elif field == "weekday":
                    outs[field] = out / 7.0
                elif field == "month":
                    outs[field] = out / 12.0
                else:
                    assert field == "day_of_month"
                    assert year is not None
                    assert month is not None
                    period = torch.tensor(
                        [-1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
                        device=year.device,
                    )
                    period = period[month]
                    leap_year = (year.remainder(4) == 0) & (
                        (year.remainder(100) != 0) | (year.remainder(400) == 0)
                    )
                    period = torch.where(leap_year & (month == 2), 29, period)
                    outs[field] = out / period

        out = torch.stack(list(outs.values()), dim=-1)
        out = out.to(table.numerical.dtype)
        out = out.masked_fill(na_mask.unsqueeze(-1), float("nan"))
        out = out.flatten(-2, -1)

        if self.encoding == "cyclic":
            out *= 2 * torch.pi
            out = torch.stack([out.sin(), out.cos()], dim=-1).flatten(-2, -1)

            columns = tuple(
                f"{column}__{field}__{fn}"
                for column in table.datetime_columns
                for field in self.fields
                for fn in ("sin", "cos")
            )
        else:
            assert self.encoding == "raw"
            columns = tuple(
                f"{column}__{field}"
                for column in table.datetime_columns
                for field in self.fields
            )

        out_table = TableTensor(
            columns={Stype.numerical.value: columns},
            numerical=out,
        )

        return cast(TableTensor, torch.cat([table, out_table], dim=-1))

    def __repr__(self, *, indent: int = 0) -> str:
        field_repr = "".join(
            f"{' ' * (indent + 4)}{field!r},\n" for field in self.fields
        )
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n"
            f"{' ' * (indent + 2)}fields=[\n"
            f"{field_repr}"
            f"{' ' * (indent + 2)}],\n"
            f"{' ' * (indent + 2)}encoding={self.encoding!r},\n"
            f"{' ' * indent})"
        )


def _civil_from_days(days: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Convert days since the Unix epoch to Gregorian year, month, and day."""
    shifted = days + 719_468
    era = shifted.div(146_097, rounding_mode="floor")
    day_of_era = shifted - era * 146_097
    year_of_era = (
        day_of_era
        - day_of_era.div(1_460, rounding_mode="floor")
        + day_of_era.div(36_524, rounding_mode="floor")
        - day_of_era.div(146_096, rounding_mode="floor")
    ).div(365, rounding_mode="floor")
    year = year_of_era + era * 400
    day_of_year = day_of_era - (
        365 * year_of_era
        + year_of_era.div(4, rounding_mode="floor")
        - year_of_era.div(100, rounding_mode="floor")
    )
    month_prime = (5 * day_of_year + 2).div(153, rounding_mode="floor")
    month_offset = (153 * month_prime + 2).div(5, rounding_mode="floor")
    day = day_of_year - month_offset + 1
    month = month_prime + torch.where(month_prime < 10, 3, -9)
    year = year + (month <= 2)
    return year, month, day
