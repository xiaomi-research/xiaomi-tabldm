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

from __future__ import annotations

import abc
import torch
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Generic, TypeAlias, cast, overload
from torch import Tensor
from typing_extensions import TypeVar

from tabldm.v1_5._model._utils import Self
from tabldm.v1_5._model.stype import Stype, StypeLike
from tabldm.v1_5._model.tensor_base import DeviceMixin
from tabldm.v1_5._model.tensor_categorical import _iter_categories
from tabldm.v1_5._model.tensor_table import TableTensor


T = TypeVar("T")
TensorT = TypeVar("TensorT", bound=Tensor, default=Tensor)


class EnsembleData(abc.ABC, Generic[T]):
    """A collection of values.

    Args:
        groups: Groups containing the stored member values.
        locations: One ``(group, position)`` pair per member, in member order.
            Multiple members may reference the same stored value.
    """

    _groups: tuple[T, ...]
    _locations: tuple[tuple[int, int], ...]

    def __init__(
        self,
        groups: Sequence[T],
        locations: Sequence[tuple[int, int]],
    ) -> None:
        self._groups = tuple(groups)
        self._locations = tuple(locations)
        self._validate()

    def _validate(self) -> None:
        group_sizes = tuple(self._group_size(group) for group in self._groups)
        actual_locations = set(self._locations)
        if len(actual_locations) == sum(group_sizes) and all(
            0 <= group_id < len(group_sizes)
            and 0 <= position < group_sizes[group_id]
            for group_id, position in actual_locations
        ):
            return

        # Detailed diagnostics only for invalid input.
        expected_locations = {
            (group_id, position)
            for group_id, size in enumerate(group_sizes)
            for position in range(size)
        }
        missing_locations = expected_locations - actual_locations
        if missing_locations:
            raise ValueError(
                "Expected 'locations' to cover all group positions "
                f"(missing {sorted(missing_locations)})"
            )

        invalid_locations = actual_locations - expected_locations
        if invalid_locations:
            raise ValueError(
                "Expected 'locations' to reference existing group positions "
                f"(got {sorted(invalid_locations)})"
            )

    def __len__(self) -> int:
        return len(self._locations)

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"num_members={len(self)}, num_groups={len(self._groups)})"
        )

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice | Sequence[int]) -> Self: ...

    def __getitem__(self, index: int | slice | Sequence[int]) -> T | Self:
        if isinstance(index, int):
            group_id, position = self._locations[index]
            return self._select_member(self._groups[group_id], position)
        if isinstance(index, slice):
            index = range(*index.indices(len(self)))
        return self._select_members(index)

    def _iter_groups(self) -> Iterator[T]:
        return iter(self._groups)

    @staticmethod
    @abc.abstractmethod
    def _group_size(group: T) -> int:
        pass

    @staticmethod
    @abc.abstractmethod
    def _select_member(group: T, position: int) -> T:
        pass

    @abc.abstractmethod
    def _select_members(self, member_ids: Sequence[int]) -> Self:
        pass


class EnsembleTensor(EnsembleData[TensorT]):
    """A collection of :class:`torch.Tensor` values.

    Args:
        groups: Groups of compatible tensors, each stacked into a batch of
            shape ``[B, ...]``. ``B`` is the number of stored tensors and
            ``...`` their shape.
        locations: One ``(group, position)`` pair per member, in member order.
            The position indexes the group's leading dimension. Multiple
            members may reference the same stored tensor.
    """

    @staticmethod
    def _group_size(group: TensorT) -> int:
        return group.size(0)

    @staticmethod
    def _select_member(
        group: TensorT,
        position: int,
    ) -> TensorT:
        return cast(TensorT, group[position])

    def _select_members(self, member_ids: Sequence[int]) -> Self:
        member_ids = tuple(member_ids)
        if member_ids == tuple(range(len(self))):
            return self

        locations = tuple(
            self._locations[member_id] for member_id in member_ids
        )
        positions_by_group: dict[int, dict[int, int]] = {}
        for group_id, position in locations:
            positions = positions_by_group.setdefault(group_id, {})
            positions.setdefault(position, len(positions))

        groups: list[TensorT] = []
        group_ids: dict[int, int] = {}
        for new_group_id, (group_id, positions) in enumerate(
            positions_by_group.items()
        ):
            group = self._groups[group_id]
            selected_positions = tuple(positions)
            group_ids[group_id] = new_group_id
            start = selected_positions[0]
            step = (
                selected_positions[1] - start
                if len(selected_positions) > 1
                else 1
            )
            stop = start + step * len(selected_positions)
            if selected_positions == tuple(range(group.size(0))):
                groups.append(group)
            elif step > 0 and selected_positions == tuple(
                range(start, stop, step)
            ):
                # Evenly spaced members are selected as a view, not a copy.
                groups.append(cast(TensorT, group[start:stop:step]))
            else:
                groups.append(
                    cast(
                        TensorT,
                        torch.stack(
                            [
                                group[position]
                                for position in selected_positions
                            ],
                            dim=0,
                        ),
                    )
                )

        return self.__class__(
            groups=groups,
            locations=tuple(
                (group_ids[group_id], positions_by_group[group_id][position])
                for group_id, position in locations
            ),
        )


class EnsembleTable(DeviceMixin, EnsembleTensor[TableTensor]):
    """A collection of ``TableTensor`` tables.

    Args:
        groups: Groups of compatible tables, each stacked into a batch of
            shape ``[B, ..., R, C]``. ``B`` is the number of stored tables,
            ``...`` their additional batch dimensions, ``R`` the number of
            rows, and ``C`` the number of columns.
        locations: One ``(group, position)`` pair per member, in member order.
            The position indexes the group's leading dimension. Multiple
            members may reference the same stored table.
    """

    @classmethod
    def from_table(
        cls,
        table: TableTensor,
        *,
        num_members: int,
    ) -> Self:
        """Create an ensemble, sharing one table across all members.

        Args:
            table: Table used across members.
            num_members: Positive number of ensemble members.

        Returns:
            An ``EnsembleTable`` with one group.
        """
        return cls(
            groups=(cast(TableTensor, table.unsqueeze(0)),),
            locations=((0, 0),) * num_members,
        )

    @classmethod
    def from_tables(
        cls,
        tables: Sequence[TableTensor],
        member_table_ids: Sequence[int],
    ) -> Self:
        """Create an ensemble table from tables and their member assignments.

        Each referenced input table forms a separate group.
        ``member_table_ids`` contains one table index per member. For
        example, ``(0, 1, 0)`` assigns the first table to members 0 and 2 and
        the second table to member 1.

        Args:
            tables: Tables available to the ensemble members.
            member_table_ids: Index into ``tables`` for each ensemble member.

        Returns:
            An ensemble table preserving member order.
        """
        referenced_table_ids = set(member_table_ids)
        table_ids = tuple(
            table_id
            for table_id in range(len(tables))
            if table_id in referenced_table_ids
        )
        group_ids = {
            table_id: group_id for group_id, table_id in enumerate(table_ids)
        }
        return cls(
            groups=tuple(
                cast(TableTensor, tables[table_id].unsqueeze(0))
                for table_id in table_ids
            ),
            locations=tuple(
                (group_ids[table_id], 0) for table_id in member_table_ids
            ),
        )

    @staticmethod
    def _pack_tables(
        tables: Sequence[TableTensor],
    ) -> tuple[tuple[TableTensor, ...], tuple[tuple[int, int], ...]]:
        compatible_groups: dict[tuple[object, ...], list[int]] = {}
        compatibility_keys: list[tuple[object, ...]] = []
        vocabularies: list[tuple[Tensor, ...]] = []
        for index, table in enumerate(tables):
            if torch.compiler.is_compiling():
                # Compilation: id() can fail or give one tensor different IDs.
                categories = tuple(_iter_categories(table.categorical))
                for vocabulary_id, other in enumerate(vocabularies):
                    if len(categories) == len(other) and all(
                        category is other_category
                        for category, other_category in zip(categories, other)
                    ):
                        vocabulary_key = (vocabulary_id,)
                        break
                else:
                    # No tuple matched; the next list index is its new ID.
                    vocabulary_key = (len(vocabularies),)
                    vocabularies.append(categories)
            else:
                # Eager execution: use id() directly to avoid the search.
                vocabulary_key = tuple(
                    id(category) for category in table.categorical.categories
                )
            # Shape, schema, block layout, device, and categorical vocabularies
            # must match for torch.stack to preserve member semantics.
            compatibility_key: tuple[object, ...] = (
                table.column_groups,
                table.device,
                vocabulary_key,
                tuple(
                    (
                        stype,
                        type(block),
                        block.layout,
                        block.dtype,
                        block.size(),
                    )
                    for stype, block in TableTensor.items(table)
                ),
            )
            if torch.compiler.is_compiling():
                # Hash group IDs to avoid fixing row and column counts during
                # compilation; compare full keys to preserve grouping.
                for key_id, key in enumerate(compatibility_keys):
                    if key == compatibility_key:
                        compatibility_key = (key_id,)
                        break
                else:
                    compatibility_keys.append(compatibility_key)
                    compatibility_key = (len(compatibility_keys) - 1,)
            compatible_groups.setdefault(compatibility_key, []).append(index)

        groups: list[TableTensor] = []
        locations = [(-1, -1)] * len(tables)
        for indices in compatible_groups.values():
            group_index = len(groups)
            groups.append(
                cast(TableTensor, tables[indices[0]].unsqueeze(0))
                if len(indices) == 1
                else cast(
                    TableTensor,
                    torch.stack(
                        tensors=[tables[index] for index in indices],
                        dim=0,
                    ),
                )
            )
            for position, index in enumerate(indices):
                locations[index] = (group_index, position)

        return tuple(groups), tuple(locations)

    def gather_members(
        self,
        tables: Sequence[Self],
        member_ids: Sequence[int],
    ) -> Self:
        """Gather members from multiple ensemble tables.

        ``tables[i][member_ids[i]]`` supplies output member ``i``.

        Args:
            tables: Source ensemble table for each output member.
            member_ids: Logical source member position for each output member.

        Returns:
            An ensemble table preserving current group boundaries.
        """
        if len(tables) != len(member_ids):
            raise ValueError("Expected one source member per ensemble table")

        outputs: list[TableTensor] = []
        output_id_by_source: dict[tuple[int, tuple[int, int]], int] = {}
        member_table_ids = []
        for table, member_id in zip(tables, member_ids, strict=True):
            location = table._locations[member_id]
            key = (id(table), location)
            output_id = output_id_by_source.get(key)
            if output_id is None:
                output_id = len(outputs)
                output_id_by_source[key] = output_id
                outputs.append(table[member_id])
            member_table_ids.append(output_id)

        return self.replace_tables(
            tables=outputs,
            member_table_ids=member_table_ids,
        )

    @property
    def num_groups(self) -> int:
        """Return the number of table groups."""
        return len(self._groups)

    def num_members_in_group(self, group_id: int) -> int:
        """Return the number of members of a group.

        Args:
            group_id: Zero-based group index.
        """
        return sum(i == group_id for i, _ in self._locations)

    def expanded_group(self, group_id: int) -> TableTensor:
        """Return the logical members assigned to one group.

        Args:
            group_id: Zero-based group index.
        """
        group = self._groups[group_id]
        positions = tuple(
            position for i, position in self._locations if i == group_id
        )
        if positions == tuple(range(group.size(0))):
            return group
        if group.size(0) == 1:
            return cast(
                TableTensor,
                group.expand(len(positions), *group.size()[1:]),
            )
        index = torch.tensor(positions, device=group.device)
        return cast(TableTensor, group.index_select(0, index))

    def _tensors(self) -> Iterator[Tensor]:
        yield from self._groups

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        return self.replace_groups(
            [cast(TableTensor, fn(group)) for group in self._groups]
        )

    def select_stypes(
        self,
        stypes: StypeLike | Iterable[StypeLike],
    ) -> Self:
        r"""Return an ensemble table containing only ``stypes`` columns.

        Args:
            stypes: The semantic type or semantic types to select.

        Returns:
            An ensemble table preserving its logical member assignment.
        """
        if isinstance(stypes, (str, Stype)):
            stypes = (stypes,)
        stypes = tuple(Stype(stype) for stype in stypes)

        if len(stypes) == 0:
            return self.replace_groups(
                [group.select_columns(()) for group in self._groups]
            )
        return self.replace_groups(
            [group.select_stypes(stypes) for group in self._groups]
        )

    @classmethod
    def concatenate_columns(cls, tables: Sequence[Self]) -> Self:
        r"""Concatenate ensemble tables column-wise by logical member.

        Args:
            tables: Ensemble tables with the same number of logical members.

        Returns:
            An ensemble table preserving logical member order.
        """
        if len(tables) == 0:
            raise ValueError("Expected at least one ensemble table")

        first = tables[0]
        if any(len(table) != len(first) for table in tables[1:]):
            raise ValueError(
                "Cannot concatenate ensemble tables with different member "
                "counts"
            )

        nonempty_tables = tuple(
            table
            for table in tables
            if any(group.size(-1) > 0 for group in table._groups)
        )
        if len(nonempty_tables) > 0:
            tables = nonempty_tables
            first = tables[0]
        if len(tables) == 1:
            return first

        if all(table._locations == first._locations for table in tables[1:]):
            return first.replace_groups(
                [
                    cast(TableTensor, torch.cat(groups, dim=-1))
                    for groups in zip(
                        *(table._groups for table in tables),
                        strict=True,
                    )
                ]
            )

        # TODO: Concatenate compatible groups directly and unpack logical
        # members only when their layouts differ.
        outputs: list[TableTensor] = []
        output_id_by_locations: dict[tuple[tuple[int, int], ...], int] = {}
        member_table_ids = []
        for member_id in range(len(first)):
            locations = tuple(table._locations[member_id] for table in tables)
            output_id = output_id_by_locations.get(locations)
            if output_id is None:
                output_id = len(outputs)
                output_id_by_locations[locations] = output_id
                outputs.append(
                    cast(
                        TableTensor,
                        torch.cat(
                            tuple(table[member_id] for table in tables),
                            dim=-1,
                        ),
                    )
                )
            member_table_ids.append(output_id)

        return cls.from_tables(
            tables=outputs,
            member_table_ids=member_table_ids,
        )

    def replace_tables(
        self,
        tables: Sequence[TableTensor],
        member_table_ids: Sequence[int],
    ) -> Self:
        """Replace member tables.

        Args:
            tables: Replacement tables available to the ensemble members.
            member_table_ids: Index into ``tables`` for each ensemble member.

        Returns:
            An ensemble table preserving existing group boundaries.
        """
        if len(member_table_ids) != len(self):
            raise ValueError("Expected one replacement table per member")

        member_ids_by_group: list[list[int]] = [
            [] for _ in range(self.num_groups)
        ]
        for member_id, (group_id, _) in enumerate(self._locations):
            member_ids_by_group[group_id].append(member_id)

        groups: list[TableTensor] = []
        locations = [(-1, -1)] * len(self)
        for member_ids in member_ids_by_group:
            table_ids = tuple(
                dict.fromkeys(
                    member_table_ids[member_id] for member_id in member_ids
                )
            )
            packed_groups, packed_locations = self._pack_tables(
                tuple(tables[table_id] for table_id in table_ids)
            )
            group_offset = len(groups)
            groups.extend(packed_groups)
            locations_by_table_id = {
                table_id: (group_id + group_offset, position)
                for table_id, (group_id, position) in zip(
                    table_ids, packed_locations, strict=True
                )
            }
            for member_id in member_ids:
                locations[member_id] = locations_by_table_id[
                    member_table_ids[member_id]
                ]

        return self.__class__(groups=groups, locations=locations)

    def replace_groups(self, groups: Sequence[TableTensor]) -> Self:
        """Return an ensemble table with its groups replaced.

        Args:
            groups: One replacement group per current group.

        Returns:
            An ensemble table over ``groups`` with the current member
            assignment.
        """
        if len(groups) != self.num_groups:
            raise ValueError(
                f"Expected one replacement per group "
                f"({self.num_groups}), got {len(groups)}."
            )
        return self.__class__(groups=groups, locations=self._locations)


TableLike: TypeAlias = TableTensor | EnsembleTable
