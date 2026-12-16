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

"""Relational data containers, joins and task definitions."""


from __future__ import annotations


import importlib.util
import math
import pyarrow as pa
import pyarrow.compute as pc
import torch
from collections.abc import Sequence, Callable, Collection, Iterator, Mapping, Iterable
from dataclasses import dataclass
from html import escape
from typing import Literal, TYPE_CHECKING, Any, cast, Generic, TypeVar
from torch import Tensor


from tabldm.v1_5._model._utils import warn_once, Self
from tabldm.v1_5._model.ensemble import EnsembleTable, TableLike
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.tensor_base import arrow_as_tensor, to_cudf, DeviceMixin
from tabldm.v1_5._model.tensor_table import TableTensor, TableSchema


# ---- join ----

PREFIX = "tabldm_internal"
LEFT_ROW_ID = f"__{PREFIX}_left_row_id__"
RIGHT_ROW_ID = f"__{PREFIX}_right_row_id__"


def join_index(
    left_table: TableTensor,
    right_table: TableTensor,
    left_keys: Sequence[str],
    right_keys: Sequence[str],
    how: Literal["inner"] = "inner",
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Return row-index pairs for matching rows in two tables.

    Args:
        left_table: The left table.
        right_table: The right table.
        left_keys: Column names from ``left_table`` used as join keys.
        right_keys: Column names from ``right_table`` used as join keys.
        how: The join type.

    Returns:
        ``(left_index, right_index)`` pair with one entry per matched row.
    """
    assert how == "inner"

    if left_table.device != right_table.device:
        raise RuntimeError(
            "Expected 'left_table' and 'right_table' to be on the same device "
            f"(got '{left_table.device}' and '{right_table.device}')"
        )

    dtype = dtype or torch.long
    device = device or left_table.device

    left_table = left_table[list(left_keys)]
    right_table = right_table[list(right_keys)]
    left_rows = math.prod(left_table.size()[:-1])
    right_rows = math.prod(right_table.size()[:-1])

    if max(left_rows, right_rows) - 1 > torch.iinfo(dtype).max:
        raise ValueError(
            f"Creating row indices up to {max(left_rows, right_rows) - 1:,} "
            f"in '{dtype}' would overflow"
        )

    backend: Literal["arrow", "cudf"] = "arrow"
    if left_table.is_cuda:
        if importlib.util.find_spec("cudf") is not None:
            backend = "cudf"
        else:
            warn_once(
                key="missing-cudf-join",
                message=(
                    "Falling back to a CPU-based join because cuDF is not "
                    "installed. Install cuDF to enable faster CUDA-based "
                    "joins without device synchronization."
                ),
            )

    if backend == "arrow":
        left = left_table.to_arrow().append_column(
            LEFT_ROW_ID,
            pa.array(torch.arange(left_rows, dtype=dtype).numpy()),
        )
        right = right_table.to_arrow().append_column(
            RIGHT_ROW_ID,
            pa.array(torch.arange(right_rows, dtype=dtype).numpy()),
        )

        left = dropna(left, subset=left_keys)
        right = dropna(right, subset=right_keys)

        right_schema = right.schema
        for left_key, right_key in zip(left_keys, right_keys):
            left_type = left[left_key].type
            if left_type != right[right_key].type:
                index = right.schema.get_field_index(right_key)
                field = right.schema.field(index).with_type(left_type)
                right_schema = right_schema.set(index, field)
        if right_schema != right.schema:
            right = right.cast(right_schema, safe=True)

        joined = left.join(
            right,
            keys=left_keys,
            right_keys=right_keys,
            join_type=how,
        )

        return (
            arrow_as_tensor(joined[LEFT_ROW_ID], device=device),
            arrow_as_tensor(joined[RIGHT_ROW_ID], device=device),
        )

    assert backend == "cudf"
    with torch.cuda.device(left_table.device):
        left = left_table.to_cudf()
        left[LEFT_ROW_ID] = to_cudf(
            torch.arange(left_rows, dtype=dtype, device=left_table.device)
        )
        right = right_table.to_cudf()
        right[RIGHT_ROW_ID] = to_cudf(
            torch.arange(right_rows, dtype=dtype, device=right_table.device)
        )

        joined = left.dropna(subset=list(left_keys)).merge(
            right.dropna(subset=list(right_keys)),
            left_on=left_keys,
            right_on=right_keys,
            how=how,
        )

        return (
            torch.as_tensor(joined[LEFT_ROW_ID]).to(device),
            torch.as_tensor(joined[RIGHT_ROW_ID]).to(device),
        )


def dropna(
    table: pa.Table,
    subset: Sequence[str] | None = None,
) -> pa.Table:
    r"""Drop rows with null or NaN values in the given columns."""
    columns = table.column_names if subset is None else subset

    mask = None
    for name in columns:
        column = table[name]

        _mask = None
        if column.null_count > 0:
            _mask = column.is_valid()

        if pa.types.is_floating(column.type):
            __mask = pc.call_function(
                "invert", [pc.call_function("is_nan", [column])]
            )
            if _mask is not None:
                _mask = pc.call_function("and_kleene", [_mask, __mask])
            else:
                _mask = __mask

        if _mask is None:
            continue

        if mask is not None:
            mask = pc.call_function("and_kleene", [mask, _mask])
        else:
            mask = _mask

    return table if mask is None else table.filter(mask)


# ---- data ----

if TYPE_CHECKING:
    import graphviz


@dataclass(frozen=True, repr=False)
class Relationship:
    r"""Join relationship between two tables.

    Args:
        left_table: Name of the left table.
        left_columns: Column names from the left table.
        right_table: Name of the right table.
        right_columns: Column names from the right table.
    """

    left_table: str
    left_columns: tuple[str, ...]
    right_table: str
    right_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.left_columns) != len(self.right_columns):
            raise ValueError(
                f"Expected 'left_columns' and 'right_columns' to have the "
                f"same length (got {len(self.left_columns)} and "
                f"{len(self.right_columns)})"
            )

        if len(self.left_columns) == 0:
            raise ValueError(
                "Expected 'left_columns' and 'right_columns' to be non-empty"
            )

        for column in (*self.left_columns, *self.right_columns):
            for reserved in (LEFT_ROW_ID, RIGHT_ROW_ID):
                if column == reserved:
                    raise ValueError(
                        f"Column name {column!r} is reserved for internal "
                        f"row indexing"
                    )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str | Sequence[str]]) -> Self:
        r"""Create a :class:`Relationship` from a mapping.

        Args:
            mapping: The mapping with ``"left_table"``, ``"left_columns"``,
                ``"right_table"``, ``"right_columns"`` entries.
        """
        left_table = mapping["left_table"]
        assert isinstance(left_table, str)

        if "left_column" in mapping:
            left_columns = mapping["left_column"]
        else:
            left_columns = mapping["left_columns"]
        if isinstance(left_columns, str):
            left_columns = (left_columns,)

        right_table = mapping["right_table"]
        assert isinstance(right_table, str)

        if "right_column" in mapping:
            right_columns = mapping["right_column"]
        else:
            right_columns = mapping["right_columns"]
        if isinstance(right_columns, str):
            right_columns = (right_columns,)

        return cls(
            left_table=left_table,
            left_columns=tuple(left_columns),
            right_table=right_table,
            right_columns=tuple(right_columns),
        )

    def _left_columns_repr(self) -> str:
        if len(self.left_columns) == 1:
            return f"{self.left_table}.{self.left_columns[0]}"
        return f"{self.left_table}.[{','.join(self.left_columns)}]"

    def _right_columns_repr(self) -> str:
        if len(self.right_columns) == 1:
            return f"{self.right_table}.{self.right_columns[0]}"
        return f"{self.right_table}.[{','.join(self.right_columns)}]"

    def __repr__(self) -> str:
        return f"{self._left_columns_repr()} <> {self._right_columns_repr()}"


@dataclass(frozen=True, init=False, repr=False)
class RelationalData(DeviceMixin):
    r"""Collection of named tables and join relationships.

    .. testcode::

        from tabldm.v1_5._model import RelationalData, TableTensor

        data = RelationalData(
            tables={
                "users": TableTensor.from_columns(
                    {"user_id": [0, 1]},
                    stypes={"user_id": "id"},
                ),
                "orders": TableTensor.from_columns(
                    {
                        "user_id": [0, 1],
                        "item_id": [10, 11],
                    },
                    stypes={
                        "user_id": "id",
                        "item_id": "id",
                    },
                ),
                "items": TableTensor.from_columns(
                    {"item_id": [10, 11]},
                    stypes={"item_id": "id"},
                ),
            },
            relationships=[
                # Foreign key from orders to users:
                dict(left_table="orders", left_column="user_id", right_table="users", right_column="user_id"),
                # Foreign key from orders to items:
                dict(left_table="orders", left_column="item_id", right_table="items", right_column="item_id"),
            ],
        )

    Args:
        tables: Tables keyed by table name.
        relationships: Join relationships among ``tables``.
    """  # noqa: E501

    tables: Mapping[str, TableTensor]
    relationships: tuple[Relationship, ...]

    def __init__(
        self,
        tables: Mapping[str, TableTensor],
        relationships: Collection[
            Relationship | Mapping[str, str | Sequence[str]]
        ],
    ) -> None:

        relationships = tuple(
            relationship
            if isinstance(relationship, Relationship)
            else Relationship.from_mapping(relationship)
            for relationship in relationships
        )

        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "relationships", relationships)
        self.__post_init__()

    def __post_init__(self) -> None:
        for table in self.tables.values():
            if table.dim() != 2:
                raise ValueError("Tables need to be two-dimensional")

        for relationship in self.relationships:
            for table, columns in (
                (relationship.left_table, relationship.left_columns),
                (relationship.right_table, relationship.right_columns),
            ):
                if table not in self.tables:
                    raise ValueError(
                        f"Expected {table!r} to be registered as a table"
                    )

                for column in columns:
                    stype = self.tables[table].stype(column)
                    if stype != Stype.id:
                        raise ValueError(
                            f"Expected column {column!r} in table {table!r} "
                            f"to have semantic type {str(Stype.id)!r} "
                            f"(got {str(stype)!r})"
                        )

    def _tensors(self) -> Iterator[Tensor]:
        yield from self.tables.values()

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        return self.__class__(
            tables={
                name: cast(TableTensor, fn(table))
                for name, table in self.tables.items()
            },
            relationships=self.relationships,
        )

    def edge_indices(
        self,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, ...]:
        r"""Materialize heterogeneous graph edges for table relationships.


        Returns:
            The edge indices for each relationship in order.
            Each edge index has shape ``[2, num_edges]`` and stores left table
            indices in the first row and right table indices in the second row.
        """
        edge_indices: list[Tensor] = []
        for rel in self.relationships:
            src, dst = join_index(
                left_table=self.tables[rel.left_table],
                right_table=self.tables[rel.right_table],
                left_keys=rel.left_columns,
                right_keys=rel.right_columns,
                how="inner",
                dtype=dtype,
                device=device,
            )
            edge_indices.append(torch.stack([src, dst], dim=0))

        return tuple(edge_indices)

    def to_graphviz(
        self,
        *,
        hide_columns: bool = False,
        **kwargs: Any,
    ) -> graphviz.Graph:
        r"""Return a graph visualization of the relational schema.

        Args:
            hide_columns: Whether to hide column name descriptions.
            **kwargs: Additional keyword arguments passed to
                :class:`graphviz.Graph`.
        """
        import graphviz

        def left_align(keys: list[str]) -> str:
            if len(keys) == 0:
                return ""
            return "\\l".join(keys) + "\\l"

        graph = graphviz.Graph(**kwargs)

        for table_name, table in self.tables.items():
            if hide_columns:
                label = f"{{{table_name}}}"
            else:
                columns = [
                    f"{column}: {stype}"
                    for stype, columns in table.columns.items()
                    for column in columns
                ]
                label = f"{{{table_name}|{left_align(columns)}}}"
            graph.node(table_name, shape="record", label=label)

        for rel in self.relationships:
            label = "\\n".join(
                f" {left_column} <> {right_column} "
                for left_column, right_column in zip(
                    rel.left_columns, rel.right_columns
                )
            )
            graph.edge(
                rel.left_table,
                rel.right_table,
                label=label,
                fontsize="11pt",
            )

        return graph

    def __repr__(self) -> str:
        out = f"{self.__class__.__name__}(\n"
        if len(self.tables) > 0:
            out += "  tables={\n"
            out += "".join(
                f"    {name}: {table.__repr__(indent=4)[4:]},\n"
                for name, table in self.tables.items()
            )
            out += "  },\n"
        else:
            out += "  tables={},\n"
        if len(self.relationships) > 0:
            out += "  relationships=[\n"
            out += "".join(f"    {rel},\n" for rel in self.relationships)
            out += "  ],\n"
        else:
            out += "  relationships=[],\n"
        out += ")"
        return out

    def _repr_html_(self) -> str:
        import pandas as pd

        rows = [
            [
                name,
                table.size(-2),
                table.size(-1),
                ", ".join(
                    str(stype)
                    for stype, tensor in table.items()
                    if tensor.size(-1) > 0
                ),
            ]
            for name, table in self.tables.items()
        ]
        df = pd.DataFrame(
            rows,
            columns=pd.Index(["Table", "Rows", "Columns", "Stypes"]),
        )

        ul = "".join(
            f"<li>"
            f"<code>{escape(rel._left_columns_repr())}</code>"
            f" ↔️ "
            f"<code>{escape(rel._right_columns_repr())}</code>"
            f"</li>"
            for rel in self.relationships
        )

        return df.to_html(index=False, escape=True) + f"<ul>{ul}</ul>"


# ---- task ----

if TYPE_CHECKING:
    import graphviz


T = TypeVar("T", bound=TableLike)

TASK_TABLE = "__task_table__"


@dataclass(frozen=True, repr=False)
class TaskLink:
    r"""Link between task rows to a table in relational data.

    Args:
        task_columns: Column names in the task table.
        table: Name of the table referenced by task rows.
        table_columns: Column names in ``table``.
    """

    task_columns: tuple[str, ...]
    table: str
    table_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.task_columns) != len(self.table_columns):
            raise ValueError(
                f"Expected 'task_columns' and 'table_columns' to have the "
                f"same length (got {len(self.task_columns)} and "
                f"{len(self.table_columns)})"
            )

        if len(self.task_columns) == 0:
            raise ValueError(
                "Expected 'task_columns' and 'table_columns' to be non-empty"
            )

        for column in (*self.task_columns, *self.table_columns):
            for reserved in (LEFT_ROW_ID, RIGHT_ROW_ID):
                if column == reserved:
                    raise ValueError(
                        f"Column name {column!r} is reserved for internal "
                        f"row indexing"
                    )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str | Sequence[str]]) -> Self:
        r"""Create a :class:`TaskLink` from a mapping.

        Args:
            mapping: The mapping with ``"task_columns"``, ``"table"``, and
                ``"table_columns"`` entries.
        """
        if "task_column" in mapping:
            task_columns = mapping["task_column"]
        else:
            task_columns = mapping["task_columns"]
        if isinstance(task_columns, str):
            task_columns = (task_columns,)

        table = mapping["table"]
        assert isinstance(table, str)

        if "table_column" in mapping:
            table_columns = mapping["table_column"]
        else:
            table_columns = mapping["table_columns"]
        if isinstance(table_columns, str):
            table_columns = (table_columns,)

        return cls(
            task_columns=tuple(task_columns),
            table=table,
            table_columns=tuple(table_columns),
        )

    def _task_columns_repr(self) -> str:
        if len(self.task_columns) == 1:
            return self.task_columns[0]
        return f"[{','.join(self.task_columns)}]"

    def _table_columns_repr(self) -> str:
        if len(self.table_columns) == 1:
            return f"{self.table}.{self.table_columns[0]}"
        return f"{self.table}.[{','.join(self.table_columns)}]"

    def __repr__(self) -> str:
        return f"{self._task_columns_repr()} > {self._table_columns_repr()}"


@dataclass(frozen=True)
class RelatedTablesSchema:
    r"""The schema of :class:`RelatedTables`.

    Args:
        tables: Table schema keyed by table name.
        relationships: Join relationships among ``tables``.
        task_links: Links from task columns to related ``tables``.
    """

    tables: Mapping[str, TableSchema]
    relationships: tuple[Relationship, ...]
    task_links: tuple[TaskLink, ...]

    def is_subset_of(self, other: RelatedTablesSchema) -> bool:
        r"""Whether this schema is an induced subset of ``other``."""
        for table_name, schema in self.tables.items():
            if schema != other.tables.get(table_name):
                return False

        other_relationships = {
            relationship
            for relationship in other.relationships
            if relationship.left_table in self.tables
            and relationship.right_table in self.tables
        }
        if set(self.relationships) != other_relationships:
            return False

        other_task_links = {
            task_link
            for task_link in other.task_links
            if task_link.table in self.tables
        }
        return set(self.task_links) == other_task_links

    def __hash__(self) -> int:
        return hash(
            (
                frozenset(self.tables.items()),
                self.relationships,
                self.task_links,
            )
        )


@dataclass(frozen=True, init=False, repr=False)
class RelatedTables(DeviceMixin, Generic[T]):
    r"""Task-specific related tables attached to model inputs.

    :class:`RelatedTables` store the relational context provided to a model
    for a particular task table.
    It may contain a sampled subset of a larger :class:`RelationalData`.
    The ``task_links`` describe how rows in the model input match to rows in
    the related tables.

    .. testcode::

        from tabldm.v1_5._model import RelatedTables, TableTensor

        data = RelatedTables(
            tables={
                "users": TableTensor.from_columns(
                    {"user_id": [0, 1]},
                    stypes={"user_id": "id"},
                ),
                "orders": TableTensor.from_columns(
                    {
                        "user_id": [0, 1],
                        "item_id": [10, 11],
                    },
                    stypes={
                        "user_id": "id",
                        "item_id": "id",
                    },
                ),
                "items": TableTensor.from_columns(
                    {"item_id": [10, 11]},
                    stypes={"item_id": "id"},
                ),
            },
            relationships=[
                # Foreign key from orders to users:
                dict(left_table="orders", left_column="user_id", right_table="users", right_column="user_id"),
                # Foreign key from orders to items:
                dict(left_table="orders", left_column="item_id", right_table="items", right_column="item_id"),
            ],
            task_links=[
                # Foreign key in the task table to users:
                dict(task_column="ENTITY", table="users", table_column="user_id")
            ],
        )

    Args:
        tables: Related tables keyed by table name.
        relationships: Join relationships among ``tables``.
        task_links: Links from task columns to related ``tables``.
    """  # noqa: E501

    tables: Mapping[str, T]
    relationships: tuple[Relationship, ...]
    task_links: tuple[TaskLink, ...]

    def __init__(
        self,
        tables: Mapping[str, T],
        relationships: Collection[
            Relationship | Mapping[str, str | Sequence[str]]
        ],
        task_links: Collection[TaskLink | Mapping[str, str | Sequence[str]]],
    ) -> None:

        relationships = tuple(
            relationship
            if isinstance(relationship, Relationship)
            else Relationship.from_mapping(relationship)
            for relationship in relationships
        )

        task_links = tuple(
            task_link
            if isinstance(task_link, TaskLink)
            else TaskLink.from_mapping(task_link)
            for task_link in task_links
        )

        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "relationships", relationships)
        object.__setattr__(self, "task_links", task_links)

    def _tensors(self) -> Iterator[Tensor]:
        for table in self.tables.values():
            if isinstance(table, DeviceMixin):
                yield from table._tensors()
                continue
            yield table

    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        return self.__class__(
            tables={
                name: table._apply_tensor(fn)
                if isinstance(table, DeviceMixin)
                else cast(TableTensor, fn(table))
                for name, table in self.tables.items()
            },
            relationships=self.relationships,
            task_links=self.task_links,
        )

    @property
    def schema(self) -> RelatedTablesSchema:
        r"""The schema of this related context."""
        table_schemas = {}
        for name, table in self.tables.items():
            if isinstance(table, EnsembleTable):
                schemas = {group.schema for group in table._iter_groups()}
                if len(schemas) != 1:
                    raise ValueError(
                        "'schema' requires each 'EnsembleTable' to have a "
                        "unique table schema"
                    )
                table_schemas[name] = next(iter(schemas))
                continue
            table_schemas[name] = table.schema

        return RelatedTablesSchema(
            tables=table_schemas,
            relationships=self.relationships,
            task_links=self.task_links,
        )

    def is_same_schema(self, other: RelatedTables) -> bool:
        r"""Whether ``other`` has the same schema layout.

        Args:
            other: The object to compare against.
        """
        return self.schema == other.schema

    def select_tables(self, tables: Iterable[str]) -> Self:
        r"""Return related tables containing only ``tables``.

        Args:
            tables: The table names to select.
        """
        tables = set(tables)

        return self.__class__(
            tables={
                table_name: table
                for table_name, table in self.tables.items()
                if table_name in tables
            },
            relationships=tuple(
                relationship
                for relationship in self.relationships
                if relationship.left_table in tables
                and relationship.right_table in tables
            ),
            task_links=tuple(
                task_link
                for task_link in self.task_links
                if task_link.table in tables
            ),
        )

    def replace_tables(self, tables: Mapping[str, T]) -> Self:
        r"""Return related tables with replaced table data.

        Args:
            tables: Related tables keyed by table name.
        """
        if tables.keys() != self.tables.keys():
            raise ValueError("Expected 'tables' to match existing table names")

        return self.__class__(
            tables=tables,
            relationships=self.relationships,
            task_links=self.task_links,
        )

    def to_graphviz(
        self,
        *,
        hide_columns: bool = False,
        **kwargs: Any,
    ) -> graphviz.Graph:
        r"""Return a task visualization of the relational schema.

        Args:
            hide_columns: Whether to hide column name descriptions.
            **kwargs: Additional keyword arguments passed to
                :class:`graphviz.Graph`.
        """
        tables = {}
        for name, table in self.tables.items():
            if isinstance(table, EnsembleTable):
                if len({group.schema for group in table._iter_groups()}) != 1:
                    raise ValueError(
                        "'to_graphviz' requires each 'EnsembleTable' to have "
                        "a unique table schema"
                    )
                tables[name] = table[0]
                continue
            tables[name] = table

        graph = RelationalData(
            tables=tables,
            relationships=self.relationships,
        ).to_graphviz(hide_columns=hide_columns, **kwargs)

        graph.node(TASK_TABLE, label="", shape="point")

        for link in self.task_links:
            label = "\\n".join(
                f" {task_column} > {table_column} "
                for task_column, table_column in zip(
                    link.task_columns, link.table_columns
                )
            )
            graph.edge(
                TASK_TABLE,
                link.table,
                label=label,
                fontsize="11pt",
            )

        return graph

    def __repr__(self) -> str:
        out = f"{self.__class__.__name__}(\n"
        if len(self.tables) > 0:
            out += "  tables={\n"
            out += "".join(
                f"    {key}: {value.__repr__(indent=4)[4:]},\n"  # type: ignore
                for key, value in self.tables.items()
            )
            out += "  },\n"
        else:
            out += "  tables={},\n"
        if len(self.relationships) > 0:
            out += "  relationships=[\n"
            out += "".join(f"    {rel},\n" for rel in self.relationships)
            out += "  ],\n"
        else:
            out += "  relationships=[],\n"
        if len(self.task_links) > 0:
            out += "  task_links=[\n"
            out += "".join(f"    {link},\n" for link in self.task_links)
            out += "  ],\n"
        else:
            out += "  task_links=[],\n"
        out += ")"
        return out

    def _repr_html_(self) -> str:
        import pandas as pd

        rows = []
        for name, table in self.tables.items():
            row: list[Any] = [name]
            if isinstance(table, EnsembleTable):
                num_rows = {group.size(-2) for group in table._iter_groups()}
                row.append(
                    next(iter(num_rows))
                    if len(num_rows) == 1
                    else f"{min(num_rows)} - {max(num_rows)}"
                )
                num_cols = {group.size(-1) for group in table._iter_groups()}
                row.append(
                    next(iter(num_cols))
                    if len(num_cols) == 1
                    else f"{min(num_cols)} - {max(num_cols)}"
                )
                stypes = {
                    stype
                    for g in table._iter_groups()
                    for stype in g.active_stypes
                }
                row.append(", ".join(stypes))
            else:
                row += [
                    table.size(-2),
                    table.size(-1),
                    ", ".join(table.active_stypes),
                ]
            rows.append(row)

        df = pd.DataFrame(
            rows,
            columns=pd.Index(["Table", "Rows", "Columns", "Stypes"]),
        )

        ul = "".join(
            f"<li>"
            f"<code>{escape(link._task_columns_repr())}</code>"
            f" ➡️ "
            f"<code>{escape(link._table_columns_repr())}</code>"
            f"</li>"
            for link in self.task_links
        )
        ul += "".join(
            f"<li>"
            f"<code>{escape(rel._left_columns_repr())}</code>"
            f" ↔️ "
            f"<code>{escape(rel._right_columns_repr())}</code>"
            f"</li>"
            for rel in self.relationships
        )

        return df.to_html(index=False, escape=True) + f"<ul>{ul}</ul>"
