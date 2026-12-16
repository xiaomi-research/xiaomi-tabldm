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

"""Cross-stype processors (sequential, dispatch, choice, ...) and output processors."""


import copy
import torch
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import repeat
from typing import cast, Literal
from torch import Tensor
from torch.nn import ModuleDict, ModuleList


from tabldm.v1_5._model._utils import Self, warn_once
from tabldm.v1_5._model.ensemble import EnsembleTable
from tabldm.v1_5._model.layers import BufferList
from tabldm.v1_5._model.preprocess_core import (
    InvertibleMixin,
    Processor,
    EnsembleInvertibleMixin,
    EnsembleProcessor,
)
from tabldm.v1_5._model.stype import Stype, StypeLike
from tabldm.v1_5._model.tensor_table import TableTensor


class Identity(Processor, InvertibleMixin):
    r"""Return inputs unchanged."""

    handles_stypes = tuple(Stype)
    requires_fit = False

    def _transform(self, table: TableTensor) -> TableTensor:
        return table

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        return table


class Sequential(EnsembleProcessor, EnsembleInvertibleMixin):
    r"""Apply processors and callables to a table in sequence.

    Args:
        args: Sequence of :class:`Processor` instances or callables.
    """

    def __init__(self, *args: object) -> None:
        super().__init__()
        self.requires_fit = False
        self.extend(args)

    @property
    def handles_stypes(self) -> tuple[Stype, ...]:
        r""":meta private:"""  # noqa: D415
        if len(self) == 0:
            return Stype.all()
        return self._merge_stypes(self)

    def append(self, processor: object) -> Self:
        r"""Append a processor or callable to this sequence.

        Args:
            processor: The processor to append.
        """
        processor = EnsembleProcessor.as_processor(processor)
        if isinstance(processor, Sequential):
            for child in processor.children():
                self.add_module(str(len(self)), child)
        else:
            self.add_module(str(len(self)), processor)

        self.requires_fit = any(child.requires_fit for child in self)
        self._update_fitted(False)
        return self

    def prepend(self, processor: object) -> Self:
        r"""Prepend a processor or callable to this sequence.

        Args:
            processor: The processor to prepend.
        """
        processor = EnsembleProcessor.as_processor(processor)

        if isinstance(processor, Sequential):
            processors = tuple(processor.children())
        else:
            processors = (processor,)

        processors = (*processors, *self.children())

        self._modules.clear()
        for child in processors:
            self.add_module(str(len(self)), child)

        self.requires_fit = any(child.requires_fit for child in self)
        self._update_fitted(False)
        return self

    def extend(self, processors: Iterable[object]) -> Self:
        r"""Append multiple processors or callables to this sequence.

        Args:
            processors: The processors to append.
        """
        for processor in processors:
            self.append(processor)
        return self

    def _transform(self, table: TableTensor) -> TableTensor:
        out = table
        for child in self:
            out = child.transform(out)
        return out

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        out = ensemble_table
        for i, child in enumerate(self):
            if i < len(self) - 1:
                out = child.fit_transform_ensemble(out, generator=generator)
            else:
                child.fit_ensemble(out, generator=generator)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        out = ensemble_table
        for child in self:
            out = child.fit_transform_ensemble(out, generator=generator)
        return out

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        out = ensemble_table
        for child in self:
            out = child.transform_ensemble(out)
        return out

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        out = ensemble_table
        for child in reversed(list(self.children())):
            if not isinstance(child, EnsembleInvertibleMixin):
                raise AttributeError(
                    f"{child.__class__.__name__!r} object has no "
                    "attribute 'inverse_transform_ensemble'"
                )
            out = child.inverse_transform_ensemble(out)
        return out

    def __iter__(self) -> Iterator[EnsembleProcessor]:
        return cast(Iterator[EnsembleProcessor], self.children())

    def __len__(self) -> int:
        return len(self._modules)

    def __iadd__(self, other: object) -> Self:
        self.append(EnsembleProcessor.as_processor(other))
        return self

    def __repr__(self, *, indent: int = 0) -> str:
        if len(self) == 0:
            return super().__repr__(indent=indent)
        reprs = "".join(
            [f"{child.__repr__(indent=indent + 2)},\n" for child in self]
        )
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n{reprs}{' ' * indent})"
        )


class DropStypes(Processor):
    r"""Remove all columns for specific semantic types.

    Args:
        stypes: Semantic column types to remove. All other semantic types are
            preserved unchanged.
    """

    requires_fit = False

    def __init__(self, *stypes: StypeLike) -> None:
        super().__init__()
        self._stypes = stypes
        self.handles_stypes = tuple(
            dict.fromkeys(Stype(stype) for stype in stypes)
        )

    def _transform(self, table: TableTensor) -> TableTensor:
        return table.drop_stypes(self.handles_stypes)

    def __repr__(self, *, indent: int = 0) -> str:
        stypes = ", ".join(map(repr, self._stypes))
        return f"{' ' * indent}{self.__class__.__name__}({stypes})"


class StypeDispatch(EnsembleProcessor, EnsembleInvertibleMixin):
    r"""Apply separate processor pipelines to columns grouped by semantic type.

    For each configured route, matching columns from a
    ``TableTensor`` or
    ``EnsembleTable`` are passed to that processor. Ordinary
    processors learn separate state for each compatible ensemble group, while
    ensemble-aware processors operate on all groups directly. Compatible
    members are processed together and route outputs are concatenated in
    semantic type order while preserving logical member order. A route may
    change column values, names, count, or order. With the default passthrough
    behavior, unconfigured semantic types follow in input order.

    Inverse transform supports routes that preserve their semantic type. Every
    active route must be invertible, and routes must not share an output
    semantic type. Passthrough columns are preserved.

    Args:
        numerical: Processor or stateless callable route for numerical
            columns.
        categorical: Processor or stateless callable route for categorical
            columns.
        datetime: Processor or stateless callable route for datetime columns.
        text: Processor or stateless callable route for text columns.
        id: Processor or stateless callable route for identifier columns.
    """

    def __init__(
        self,
        *,
        numerical: object = None,
        categorical: object = None,
        datetime: object = None,
        id: object = None,
        text: object = None,
    ) -> None:
        super().__init__()
        self.processors: ModuleDict[EnsembleProcessor] = ModuleDict()
        for stype, processor in (
            (Stype.numerical, numerical),
            (Stype.categorical, categorical),
            (Stype.datetime, datetime),
            (Stype.text, text),
            (Stype.id, id),
        ):
            if processor is None:
                continue
            processor = EnsembleProcessor.as_processor(processor)
            self.processors[str(stype)] = processor

        self.handles_stypes = tuple(Stype(stype) for stype in self.processors)
        self.requires_fit = any(
            processor.requires_fit for processor in self.processors.values()
        )
        self._active_routes: tuple[str, ...] | None = None

    def get_extra_state(
        self,
    ) -> tuple[str, ...] | None:
        r""":meta private:"""  # noqa: D415
        return self._active_routes

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._active_routes = cast(tuple[str, ...] | None, state)

    def _find_active_routes(
        self,
        ensemble_table: EnsembleTable,
    ) -> tuple[str, ...]:
        active_stypes = tuple(
            stype.value
            for group in ensemble_table._iter_groups()
            for stype, columns in group.column_groups
            if columns
        )
        return tuple(
            stype for stype in self.processors if stype in active_stypes
        )

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._active_routes = self._find_active_routes(ensemble_table)
        for stype in self._active_routes:
            self.processors[stype].fit_ensemble(
                ensemble_table.select_stypes(stype),
                generator=generator,
            )

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        self._active_routes = self._find_active_routes(ensemble_table)
        outputs = [
            self.processors[stype].fit_transform_ensemble(
                ensemble_table.select_stypes(stype),
                generator=generator,
            )
            for stype in self._active_routes
        ]
        outputs.append(self._remainder_ensemble(ensemble_table))
        if len(outputs) == 0:
            return ensemble_table.select_stypes(())
        return EnsembleTable.concatenate_columns(outputs)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        active_routes = self._active_routes
        if not self.requires_fit or active_routes is None:
            active_routes = self._find_active_routes(ensemble_table)
            self._active_routes = active_routes
        outputs = [
            self.processors[stype].transform_ensemble(
                ensemble_table.select_stypes(stype)
            )
            for stype in active_routes
        ]
        outputs.append(self._remainder_ensemble(ensemble_table))
        if len(outputs) == 0:
            return ensemble_table.select_stypes(())
        return EnsembleTable.concatenate_columns(outputs)

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        active_routes = self._active_routes
        if not self.requires_fit or active_routes is None:
            active_routes = self._find_active_routes(ensemble_table)
            self._active_routes = active_routes

        outputs = []
        for stype in active_routes:
            processor = self.processors[stype]
            if not isinstance(processor, EnsembleInvertibleMixin):
                raise TypeError(
                    f"{processor.__class__.__name__!r} is not invertible."
                )
            # TODO This is wrong. A processor may not map to same stype back!
            outputs.append(
                processor.inverse_transform_ensemble(
                    ensemble_table.select_stypes(stype)
                )
            )

        outputs.append(self._remainder_ensemble(ensemble_table))
        return EnsembleTable.concatenate_columns(outputs)

    def _remainder_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        return ensemble_table.select_stypes(
            tuple(
                stype
                for stype in Stype.all()
                if str(stype) not in self.processors
            )
        )

    def __repr__(self, *, indent: int = 0) -> str:
        if len(self.processors) == 0:
            return super().__repr__(indent=indent)

        reprs = []
        for stype, processor in self.processors.items():
            processor = cast(Processor, processor)
            processor_repr = processor.__repr__(indent=indent + 2)
            processor_repr = processor_repr[indent + 2 :]
            reprs.append(f"{' ' * (indent + 2)}{stype}={processor_repr}")
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n"
            + ",\n".join(reprs)
            + f",\n{' ' * indent})"
        )


class TaskDispatch(EnsembleProcessor):
    """Apply separate processors based on the semantic type of the target.

    :class:`TaskDispatch` is resolved only during model execution.

    Args:
        classification: Processor selected for a categorical target.
        regression: Processor selected for a numerical target.
    """

    def __init__(
        self,
        *,
        classification: object = None,
        regression: object = None,
    ) -> None:
        super().__init__()
        self.processors: ModuleDict[EnsembleProcessor] = ModuleDict()
        for task, processor in (
            ("classification", classification),
            ("regression", regression),
        ):
            if processor is None:
                continue
            processor = EnsembleProcessor.as_processor(processor)
            self.processors[task] = processor

        self.requires_fit = any(
            processor.requires_fit for processor in self.processors.values()
        )
        self._task: Literal["classification", "regression"] | None = None

    @property
    def handles_stypes(self) -> tuple[Stype, ...]:
        r""":meta private:"""  # noqa: D415
        if self._task is None:
            return self._merge_stypes(self.processors.values())
        if self._task not in self.processors:
            return ()
        return self.processors[self._task].handles_stypes

    def _processor(self) -> EnsembleProcessor:
        if self._task is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} has no resolved task; use it "
                "in a 'Recipe' through model execution"
            )
        return self.processors[self._task]

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._processor().fit(table, generator=generator)

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        return self._processor().fit_transform(table, generator=generator)

    def _transform(self, table: TableTensor) -> TableTensor:
        return self._processor().transform(table)

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._processor().fit_ensemble(ensemble_table, generator=generator)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        return self._processor().fit_transform_ensemble(
            ensemble_table,
            generator=generator,
        )

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        return self._processor().transform_ensemble(ensemble_table)

    def get_extra_state(self) -> str | None:
        r""":meta private:"""  # noqa: D415
        return self._task

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._task = cast(
            Literal["classification", "regression"] | None,
            state,
        )

    def __repr__(self, *, indent: int = 0) -> str:
        if len(self.processors) == 0:
            return super().__repr__(indent=indent)

        reprs = []
        for task, processor in self.processors.items():
            processor = cast(Processor, processor)
            processor_repr = processor.__repr__(indent=indent + 2)
            processor_repr = processor_repr[indent + 2 :]
            reprs.append(f"{' ' * (indent + 2)}{task}={processor_repr}")
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n"
            + ",\n".join(reprs)
            + f",\n{' ' * indent})"
        )


class TableDispatch(EnsembleProcessor):
    """Apply separate feature processors to task and related tables.

    :class:`TableDispatch` is resolved only during model execution.

    Args:
        task: Processor used for the task table.
        related: Processor used for related tables.
    """

    def __init__(
        self,
        *,
        task: object = None,
        related: object = None,
    ) -> None:
        super().__init__()
        self.processors: ModuleDict[EnsembleProcessor] = ModuleDict()
        for route, processor in (("task", task), ("related", related)):
            if processor is None:
                continue
            self.processors[route] = EnsembleProcessor.as_processor(processor)

        self.requires_fit = any(
            processor.requires_fit for processor in self.processors.values()
        )
        self._route: Literal["task", "related"] | None = None

    @property
    def handles_stypes(self) -> tuple[Stype, ...]:
        r""":meta private:"""  # noqa: D415
        return self._merge_stypes(self.processors.values())

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        if self._route is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} has no resolved table route; "
                "use it in a 'Recipe' through model execution"
            )
        if self._route in self.processors:
            self.processors[self._route].fit_ensemble(
                ensemble_table,
                generator=generator,
            )

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        if self._route is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} has no resolved table route; "
                "use it in a 'Recipe' through model execution"
            )
        if self._route not in self.processors:
            return ensemble_table
        return self.processors[self._route].fit_transform_ensemble(
            ensemble_table,
            generator=generator,
        )

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if self._route is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} has no resolved table route; "
                "use it in a 'Recipe' through model execution"
            )
        if self._route not in self.processors:
            return ensemble_table
        return self.processors[self._route].transform_ensemble(ensemble_table)

    def get_extra_state(self) -> str | None:
        r""":meta private:"""  # noqa: D415
        return self._route

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._route = cast(Literal["task", "related"] | None, state)

    def __repr__(self, *, indent: int = 0) -> str:
        if len(self.processors) == 0:
            return super().__repr__(indent=indent)

        reprs = []
        for route, processor in self.processors.items():
            processor = cast(Processor, processor)
            processor_repr = processor.__repr__(indent=indent + 2)
            processor_repr = processor_repr[indent + 2 :]
            reprs.append(f"{' ' * (indent + 2)}{route}={processor_repr}")
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n"
            + ",\n".join(reprs)
            + f",\n{' ' * indent})"
        )


class EnsembleProcessorAdapter(EnsembleProcessor, EnsembleInvertibleMixin):
    """Adapt an ordinary processor to ensemble-aware processing.

    The adapter turns a ``Processor`` into an
    ``EnsembleProcessor``. It copies and fits the
    processor separately for each group of compatible tables in an
    ``EnsembleTable``.

    The wrapped processor must preserve row and leading dimensions as required
    by the ``Processor`` contract. A processor that
    changes the ensemble structure must implement
    ``EnsembleProcessor`` directly. Inverse
    transformation requires the wrapped processor to implement
    ``InvertibleMixin``.

    Args:
        processor: Processor to fit separately for each ensemble table group.
    """

    def __init__(self, processor: Processor) -> None:
        super().__init__()
        self.processor = processor
        self.requires_fit = processor.requires_fit

        self._processors: ModuleList[Processor] = ModuleList()
        self._fitted_locations: tuple[tuple[int, int], ...] = ()

    def get_extra_state(
        self,
    ) -> tuple[int, tuple[tuple[int, int], ...]]:
        r""":meta private:"""  # noqa: D415
        return len(self._processors), self._fitted_locations

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        num_processors, self._fitted_locations = cast(
            tuple[int, tuple[tuple[int, int], ...]], state
        )
        self._processors = ModuleList(
            [copy.deepcopy(self.processor) for _ in range(num_processors)]
        )

    @property
    def handles_stypes(self) -> tuple[Stype, ...]:
        r""":meta private:"""  # noqa: D415
        return self.processor.handles_stypes

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._fitted_locations = ensemble_table._locations
        self._processors = ModuleList()
        for group_id, group in enumerate(ensemble_table._iter_groups()):
            if group_id == 0:
                processor = self.processor
            else:
                processor = copy.deepcopy(self.processor)
            processor.fit(group, generator=generator)
            self._processors.append(processor)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        if not self.requires_fit:
            return self._transform_ensemble(ensemble_table)

        self._fitted_locations = ensemble_table._locations
        outputs = []
        self._processors = ModuleList()
        for group_id, group in enumerate(ensemble_table._iter_groups()):
            if group_id == 0:
                processor = self.processor
            else:
                processor = copy.deepcopy(self.processor)
            outputs.append(processor.fit_transform(group, generator=generator))
            self._processors.append(processor)
        return ensemble_table.replace_groups(outputs)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if self.requires_fit:
            processors = self._aligned_processors(ensemble_table)
        else:
            processors = repeat(self.processor, ensemble_table.num_groups)
        outputs = [
            processor.transform(group)
            for group, processor in zip(
                ensemble_table._iter_groups(), processors, strict=True
            )
        ]
        return ensemble_table.replace_groups(outputs)

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if self.requires_fit:
            processors = self._aligned_processors(ensemble_table)
        else:
            processors = repeat(self.processor, ensemble_table.num_groups)

        outputs = []
        for group, processor in zip(
            ensemble_table._iter_groups(), processors, strict=True
        ):
            if not isinstance(processor, InvertibleMixin):
                raise AttributeError(
                    f"{self.processor.__class__.__name__!r} object has no "
                    "attribute 'inverse_transform'"
                )
            outputs.append(processor.inverse_transform(group))
        return ensemble_table.replace_groups(outputs)

    def _aligned_processors(
        self,
        ensemble_table: EnsembleTable,
    ) -> tuple[Processor, ...]:
        if ensemble_table._locations == self._fitted_locations:
            return tuple(self._processors)

        # One fitted processor per transform ensemble group. Multiple
        # transform groups can share the same fitted processor.
        processors: list[Processor | None] = [None] * ensemble_table.num_groups
        # Current and fitted batch of every member sharing a fitted processor.
        batches_by_processor: dict[int, list[tuple[int, int, int]]] = {}
        for member_id, (group_id, batch_id) in enumerate(
            ensemble_table._locations
        ):
            fitted_group_id, fitted_batch_id = self._fitted_locations[
                member_id
            ]
            processor = self._processors[fitted_group_id]
            if processors[group_id] is None:
                processors[group_id] = processor
            elif processors[group_id] is not processor:
                raise RuntimeError(
                    "Cannot apply fitted processor state to an ensemble "
                    "group containing members from different fitted groups"
                )
            batches_by_processor.setdefault(fitted_group_id, []).append(
                (group_id, batch_id, fitted_batch_id)
            )

        # A processor fitted on a stacked tensor table stores per-batch state.
        # It can only operate on stacked tensor tables with the same layout,
        # but not on splits or reordered batches.
        for batches in batches_by_processor.values():
            if len({fitted for _, _, fitted in batches}) > 1 and (
                len({group for group, _, _ in batches}) > 1
                or any(current != fitted for _, current, fitted in batches)
            ):
                raise RuntimeError(
                    "Cannot apply position-dependent fitted processor state "
                    "after its ensemble group was split or reordered"
                )

        return tuple(cast(Processor, processor) for processor in processors)

    def __repr__(self, *, indent: int = 0) -> str:
        return self.processor.__repr__(indent=indent)


class Choice(EnsembleProcessor, EnsembleInvertibleMixin):
    """Route each table or ensemble member through one selected option.

    Options are selected when the processor is fitted. Only selected options
    are fitted, and refitting selects again.

    Args:
        args: Candidate processors or stateless callables.
        method: How to select options. ``"random"`` samples uniformly;
            ``"round_robin"`` assigns options by ensemble member position and
            selects the first option for a single table.
    """

    requires_fit = True

    def __init__(
        self,
        *args: object,
        method: Literal["random", "round_robin"] = "random",
    ) -> None:
        super().__init__()
        options = []
        for arg in args:
            options.append(EnsembleProcessor.as_processor(arg))
        self.options: ModuleList[EnsembleProcessor] = ModuleList(options)
        self.handles_stypes = self._merge_stypes(self.options)
        self.method = method
        self._option_ids: tuple[int, ...] = ()

    def get_extra_state(self) -> tuple[int, ...]:
        r""":meta private:"""  # noqa: D415
        return self._option_ids

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._option_ids = cast(tuple[int, ...], state)

    def _draw_option_ids(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[int, ...]:
        if self.method == "round_robin":
            return tuple(
                member_id % len(self.options)
                for member_id in range(len(ensemble_table))
            )

        assert self.method == "random"
        device = (
            next(ensemble_table._iter_groups()).device
            if generator is None
            else generator.device
        )
        return tuple(
            torch.randint(
                len(self.options),
                (len(ensemble_table),),
                generator=generator,
                device=device,
            ).tolist()
        )

    def _tables_by_option(
        self,
        ensemble_table: EnsembleTable,
    ) -> Iterator[tuple[int, EnsembleTable]]:
        member_ids_by_option: dict[int, list[int]] = {}
        for member_id, option_id in enumerate(self._option_ids):
            member_ids_by_option.setdefault(option_id, []).append(member_id)
        # Select lazily, since selecting members may copy them.
        for option_id, member_ids in sorted(member_ids_by_option.items()):
            yield option_id, ensemble_table[member_ids]

    def _gather_outputs(
        self,
        ensemble_table: EnsembleTable,
        outputs: dict[int, EnsembleTable],
    ) -> EnsembleTable:
        tables = []
        member_ids = []
        next_member_id_by_option: dict[int, int] = {}
        for option_id in self._option_ids:
            tables.append(outputs[option_id])
            member_id = next_member_id_by_option.get(option_id, 0)
            member_ids.append(member_id)
            next_member_id_by_option[option_id] = member_id + 1
        return ensemble_table.gather_members(
            tables=tables,
            member_ids=member_ids,
        )

    def _check_num_members(self, ensemble_table: EnsembleTable) -> None:
        if len(self._option_ids) != len(ensemble_table):
            raise RuntimeError(
                f"{self.__class__.__name__!r} was fitted with "
                f"{len(self._option_ids)} ensemble members, but got "
                f"{len(ensemble_table)}."
            )

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._option_ids = self._draw_option_ids(
            ensemble_table,
            generator=generator,
        )
        for option_id, table in self._tables_by_option(ensemble_table):
            self.options[option_id].fit_ensemble(table, generator=generator)

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        self._option_ids = self._draw_option_ids(
            ensemble_table,
            generator=generator,
        )
        outputs = {
            option_id: self.options[option_id].fit_transform_ensemble(
                table,
                generator=generator,
            )
            for option_id, table in self._tables_by_option(ensemble_table)
        }
        return self._gather_outputs(ensemble_table, outputs)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        self._check_num_members(ensemble_table)
        outputs = {
            option_id: self.options[option_id].transform_ensemble(table)
            for option_id, table in self._tables_by_option(ensemble_table)
        }
        return self._gather_outputs(ensemble_table, outputs)

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        self._check_num_members(ensemble_table)
        outputs = {}
        for option_id, table in self._tables_by_option(ensemble_table):
            processor = self.options[option_id]
            if not isinstance(processor, EnsembleInvertibleMixin):
                raise TypeError(
                    f"{processor.__class__.__name__!r} is not invertible."
                )
            outputs[option_id] = processor.inverse_transform_ensemble(table)
        return self._gather_outputs(ensemble_table, outputs)

    def __repr__(self, *, indent: int = 0) -> str:
        inner = ",\n".join(
            option.__repr__(indent=indent + 2) for option in self.options
        )
        if self.method != "random":
            inner += f",\n{' ' * (indent + 2)}method={self.method!r}"
        return (
            f"{' ' * indent}{self.__class__.__name__}(\n"
            f"{inner},\n"
            f"{' ' * indent})"
        )


class ToNumerical(Processor):
    """Move categorical columns into the numerical block.

    This is an stype conversion step:
    ``CategoricalTensor`` already stores ordinal category ids
    and the category vocabulary. ``ToNumerical`` reuses those existing ids,
    casts them to the numerical dtype, and clears the categorical block so
    numerical-only models can consume both original numerical and categorical
    columns. Missing categorical values remain ``-1``.

    Unhandled semantic types are preserved unchanged.

    """

    requires_fit = False
    handles_stypes = (Stype.numerical, Stype.categorical)

    def _transform(self, table: TableTensor) -> TableTensor:
        """Return ``table`` with categorical columns moved to ``numerical``."""
        # Already numerical-only: nothing to move.
        if all(
            stype == Stype.numerical or block.size(-1) == 0
            for stype, block in TableTensor.items(table)
        ):
            return table

        # Casting to the (floating-point) numerical dtype also unwraps a
        # CategoricalTensor to its raw ordinal ids as a plain tensor.
        categorical = table.categorical.to(table.numerical.dtype)
        columns = (
            *table.numerical_columns,
            *table.categorical_columns,
        )
        numerical = (
            categorical
            if table.numerical.size(-1) == 0
            else torch.cat((table.numerical, categorical), dim=-1)
        )
        out = table.__class__(
            columns={Stype.numerical: columns},
            numerical=numerical,
        )
        return cast(
            TableTensor,
            torch.cat(
                (table.drop_stypes((Stype.numerical, Stype.categorical)), out),
                dim=-1,
            ),
        )


class ShuffleColumns(EnsembleProcessor, EnsembleInvertibleMixin):
    """Permute numerical columns and their names.

    Convert non-numerical stypes before this step, for example with
    ``ToNumerical``.

    Args:
        method: Permutation strategy. ``"random"`` draws independent
            permutations, and ``"latin"`` draws coupled Latin
            permutations.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(
        self,
        method: Literal["random", "latin"] = "random",
    ) -> None:
        super().__init__()
        self.method = method
        self._permutations: BufferList[Tensor] = BufferList()
        self._host_permutations: tuple[tuple[int, ...], ...] = ()

    def get_extra_state(self) -> tuple[tuple[int, ...], ...]:
        r""":meta private:"""  # noqa: D415
        return self._host_permutations

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._host_permutations = cast(tuple[tuple[int, ...], ...], state)

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        device = next(ensemble_table._iter_groups()).device
        widths = [
            ensemble_table[member_id].numerical.size(-1)
            for member_id in range(len(ensemble_table))
        ]
        permutations = []
        if self.method == "latin":
            max_features = max(widths)
            base_rank = torch.randperm(
                max_features,
                generator=generator,
                device=device,
            )
            row_rank = torch.randperm(
                max_features,
                generator=generator,
                device=device,
            )
            for member_id, n_features in enumerate(widths):
                if n_features <= 1:
                    permutation = torch.arange(n_features, device=device)
                else:
                    base = base_rank
                    rows = row_rank
                    if n_features < max_features:
                        base = base[base < n_features]
                        rows = rows[rows < n_features]
                    pattern = member_id % n_features
                    permutation = base[(pattern - rows) % n_features]
                permutations.append(permutation)
        else:
            assert self.method == "random"
            for n_features in widths:
                if n_features <= 1:
                    permutation = torch.arange(n_features, device=device)
                else:
                    permutation = torch.randperm(
                        n_features,
                        generator=generator,
                        device=device,
                    )
                permutations.append(permutation)

        self._permutations = BufferList(permutations)
        # TODO: Add to EnsembleTable directly.
        member_ids_by_group: list[list[int]] = [
            [] for _ in range(ensemble_table.num_groups)
        ]
        for member_id, (group_id, _) in enumerate(ensemble_table._locations):
            member_ids_by_group[group_id].append(member_id)
        host_permutations = [()] * len(permutations)
        for member_ids in member_ids_by_group:
            host_rows = torch.stack(
                [permutations[member_id] for member_id in member_ids]
            ).tolist()
            for member_id, host_row in zip(member_ids, host_rows, strict=True):
                host_permutations[member_id] = tuple(host_row)
        self._host_permutations = tuple(host_permutations)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if len(self._permutations) != len(ensemble_table):
            raise RuntimeError(
                f"{self.__class__.__name__!r} was fitted with "
                f"{len(self._permutations)} ensemble members, but got "
                f"{len(ensemble_table)}."
            )
        tables: list[TableTensor] = []
        for member_id in range(len(ensemble_table)):
            table = ensemble_table[member_id]
            host_permutation = self._host_permutations[member_id]
            shuffled = table.__class__(
                columns={
                    Stype.numerical: tuple(
                        table.numerical_columns[i] for i in host_permutation
                    )
                },
                numerical=table.numerical.index_select(
                    -1, self._permutations[member_id]
                ),
            )
            tables.append(
                cast(
                    TableTensor,
                    torch.cat(
                        (table.drop_stypes(Stype.numerical), shuffled),
                        dim=-1,
                    ),
                )
            )
        return EnsembleTable.from_tables(
            tables=tables,
            member_table_ids=range(len(tables)),
        )

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if len(self._permutations) != len(ensemble_table):
            raise RuntimeError(
                f"{self.__class__.__name__!r} was fitted with "
                f"{len(self._permutations)} ensemble members, but got "
                f"{len(ensemble_table)}."
            )
        tables: list[TableTensor] = []
        for member_id in range(len(ensemble_table)):
            table = ensemble_table[member_id]
            host_permutation = self._host_permutations[member_id]
            inverse_host_permutation = [0] * len(host_permutation)
            for destination, source in enumerate(host_permutation):
                inverse_host_permutation[source] = destination
            shuffled = table.__class__(
                columns={
                    Stype.numerical: tuple(
                        table.numerical_columns[i]
                        for i in inverse_host_permutation
                    )
                },
                numerical=table.numerical.index_select(
                    -1, self._permutations[member_id].argsort()
                ),
            )
            tables.append(
                cast(
                    TableTensor,
                    torch.cat(
                        (table.drop_stypes(Stype.numerical), shuffled),
                        dim=-1,
                    ),
                )
            )
        return EnsembleTable.from_tables(
            tables=tables,
            member_table_ids=range(len(tables)),
        )

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}(method={self.method!r})"
        )


class SelectColumns(EnsembleProcessor):
    r"""Select a subset of columns for each semantic type.

    Args:
        max_columns: The maximum number of columns to keep per semantic type.
        method: The column selection method.
            ``"first"`` keeps the first columns according to their order within
            each semantic block. ``"round_robin"`` assigns each ensemble
            member the next consecutive chunk, wrapping to the first column
            after the last. For five columns and ``max_columns=2``, members
            0, 1, and 2 receive columns (0, 1), (2, 3), and (4, 0).
    """

    handles_stypes = tuple(Stype)
    requires_fit = False

    def __init__(
        self,
        max_columns: int,
        method: Literal["first", "round_robin"] = "first",
    ) -> None:
        super().__init__()
        if max_columns <= 0:
            raise ValueError("max_columns must be positive")
        self.max_columns = max_columns
        self.method = method

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:

        capacity = len(ensemble_table) * self.max_columns
        widths: dict[str, int] = defaultdict(int)
        for group in ensemble_table._iter_groups():
            for stype, block in TableTensor.items(group):
                widths[stype.value] = max(widths[stype.value], block.size(-1))
        if max(widths.values(), default=0) > capacity:
            warn_once(
                key="select-columns-coverage",
                message=(
                    "Some columns will not be seen by any estimator. "
                    "Increase the number of estimators for better coverage."
                ),
            )

        if all(
            group.size(-1) <= self.max_columns
            for group in ensemble_table._iter_groups()
        ):
            return ensemble_table

        if self.method == "first":
            groups = []
            for group in ensemble_table._iter_groups():
                columns: Mapping[StypeLike, Sequence[str]] = {
                    stype.value: column_names[: self.max_columns]
                    for stype, column_names in group.column_groups
                }
                blocks = {
                    stype: block[..., : self.max_columns]
                    for stype, block in TableTensor.items(group)
                }
                groups.append(group.__class__(columns=columns, **blocks))
            return ensemble_table.replace_groups(groups)

        assert self.method == "round_robin"
        tables: list[TableTensor] = []
        for member_id in range(len(ensemble_table)):
            table = ensemble_table[member_id]
            columns_by_type = dict(table.column_groups)
            columns: dict[StypeLike, tuple[str, ...]] = {}
            blocks = {}
            for stype, block in TableTensor.items(table):
                column_names = columns_by_type[stype]
                num_columns = len(column_names)
                # Empty blocks are passed through unchanged.
                if num_columns == 0:
                    columns[stype.value] = column_names
                    blocks[stype] = block
                    continue
                chunk_size = min(self.max_columns, num_columns)
                start = member_id * chunk_size % num_columns
                first_count = min(chunk_size, num_columns - start)
                wrap_count = chunk_size - first_count
                # Consecutive chunk from ``start``, wrapping past the last
                # column back to the first.
                columns[stype.value] = (
                    column_names[start : start + first_count]
                    + column_names[:wrap_count]
                )
                if wrap_count == 0:
                    blocks[stype] = block[..., start : start + first_count]
                    continue
                blocks[stype] = torch.cat(
                    [
                        block[..., start : start + first_count],
                        block[..., :wrap_count],
                    ],
                    dim=-1,
                )
            tables.append(
                table.__class__(
                    columns=columns,
                    **blocks,
                )
            )
        return ensemble_table.replace_tables(
            tables=tables,
            member_table_ids=range(len(tables)),
        )

    def __repr__(self, *, indent: int = 0) -> str:
        arguments = [f"max_columns={self.max_columns!r}"]
        if self.method != "first":
            arguments.append(f"method={self.method!r}")
        return (
            f"{' ' * indent}{self.__class__.__name__}({', '.join(arguments)})"
        )


# ---- clamp ----

class TailClip(Processor):
    """Clamp the predictions of selected ensemble members into a fixed interval.

    Runs on the stacked member outputs, i.e. after the target transforms are inverted and before
    the outputs are reduced, so the reduction already sees the clamped values. Only the members
    whose position matches ``member_ids`` are clamped; the others are left bit for bit unchanged.
    Missing values are preserved: a NaN compares ``False`` on both bounds and ``clamp_`` leaves it
    alone, so this is not a NaN guard.

    Args:
        lower: Lower bound, in the target's own (inverted) scale.
        upper: Upper bound, in the target's own (inverted) scale.
        member_ids: Positions along the leading ensemble dimension to clamp. Defaults to the odd
            positions, which is where ``Choice(Identity(), PowerTransform(), method="round_robin")``
            puts the power transform in the target pipeline.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(
        self,
        lower: float,
        upper: float,
        *,
        member_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        lower, upper = float(lower), float(upper)
        if not lower <= upper:
            raise ValueError(f"TailClip needs lower <= upper, got {lower} > {upper}")
        self.lower = lower
        self.upper = upper
        self.member_ids = None if member_ids is None else tuple(int(i) for i in member_ids)
        #: Cells changed by the last transform, for auditing.
        self.last_clipped_cells = 0

    def _selected(self, size: int) -> list[int]:
        if self.member_ids is not None:
            return [i for i in self.member_ids if 0 <= i < size]
        return list(range(1, size, 2))

    def _transform(self, table: TableTensor) -> TableTensor:
        values = table.numerical
        # The tensor that arrives here is ``[..., E, N, Q]``—the member axis is *not* dim 0.
        # When ``TailClip`` sits inside a ``Sequential`` inside ``Recipe.output``, the
        # ``EnsembleProcessorAdapter`` that wraps the Sequential calls ``from_table(...,
        # num_members=1)`` which prepends one group dimension, giving ``(1, E, N, Q)`` rather than
        # ``(E, N, Q)``. Using ``size(0)`` would see 1 instead of E and produce an empty selection
        # that clips nothing without any error. The correct member axis is always ``dim - 3``:
        #   (1, E, N, Q) → dim=4 → axis=1 → size(1)=E  ✓
        #   (E, N, Q)    → dim=3 → axis=0 → size(0)=E  ✓
        #   (N, Q)       → dim=2 → axis=-1 → no member axis  ✓
        axis = values.dim() - 3
        if axis < 0:
            self.last_clipped_cells = 0
            return table
        size = values.size(axis)
        selected = self._selected(size)
        if not selected:
            raise RuntimeError(
                f"TailClip selected no members (axis={axis}, size={size}, "
                f"member_ids={self.member_ids}). This is always a bug: either the member axis "
                "is wrong or member_ids does not cover this ensemble size."
            )
        changed = 0
        for member in selected:
            # ``select`` returns a view; ``clamp_`` writes back into the original tensor.
            rows = values.select(axis, member)
            changed += int(((rows < self.lower) | (rows > self.upper)).sum())
            rows.clamp_(min=self.lower, max=self.upper)
        self.last_clipped_cells = changed
        return table

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}"
            f"(lower={self.lower!r}, upper={self.upper!r})"
        )


# ---- reduce ----

class AverageEstimators(EnsembleProcessor):
    """Reduce the leading ensemble dimension of model outputs.

    Inputs must be a numerical output table with shape ``[E, ...]``, where
    ``E`` is the non-empty leading ensemble dimension.

    Args:
        trim_fraction: Fraction of estimators discarded from each tail after
            sorting each output coordinate, in ``[0, 0.5)``. This can make the
            aggregation less sensitive to outlying estimator predictions.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(
        self,
        *,
        trim_fraction: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= trim_fraction < 0.5:
            raise ValueError("'trim_fraction' must be in [0, 0.5)")
        self.trim_fraction = trim_fraction

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:

        if len(ensemble_table) == 1:
            return ensemble_table

        groups: list[Tensor] = [
            ensemble_table.expanded_group(group_id)
            for group_id in range(ensemble_table.num_groups)
        ]
        table = torch.cat(groups, dim=0) if len(groups) > 1 else groups[0]
        table = cast(TableTensor, table)

        out = table.numerical
        cut = int(self.trim_fraction * table.size(0))
        if cut > 0:
            out = out.sort(dim=0).values
            out = out[cut : out.size(0) - cut]
        out = out.mean(dim=0)

        return EnsembleTable.from_table(
            table=TableTensor(
                columns={Stype.numerical.value: table.numerical_columns},
                numerical=out,
            ),
            num_members=1,
        )

    def _transform(self, table: TableTensor) -> TableTensor:
        if table.dim() < 3:
            raise ValueError(
                f"Expected a leading ensemble dimension (got {table.dim()}D)"
            )

        ensemble_table = EnsembleTable(
            groups=(table,),
            locations=tuple((0, i) for i in range(table.size(0))),
        )
        return self._transform_ensemble(ensemble_table)[0]

    def __repr__(self, *, indent: int = 0) -> str:
        if self.trim_fraction == 0:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"trim_fraction={self.trim_fraction})"
        )


class Softmax(Processor):
    """Apply softmax to logits after temperature scaling.

    Softmax acts on the final class dimension and preserves all leading
    dimensions, so it supports both stacked and reduced estimator outputs.

    Args:
        temperature: Positive divisor applied to logits before softmax;
            higher values produce a softer distribution.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(
        self,
        *,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.temperature = temperature

    def _transform(self, table: TableTensor) -> TableTensor:
        """Return ``softmax(table / temperature)`` over the last dimension."""
        numerical = torch.softmax(
            table.numerical / self.temperature,
            dim=-1,
        )
        return table.replace_blocks(numerical=numerical)

    def __repr__(self, *, indent: int = 0) -> str:
        if self.temperature == 1.0:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"temperature={self.temperature})"
        )


class SortQuantiles(Processor):
    r"""Sort quantile predictions in ascending order.

    Args:
        num_quantiles: Number of consecutive numerical columns per target in
            case of multi-target predictions.
            If ``None``, all numerical columns form one quantile group.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, num_quantiles: int | None = None) -> None:
        super().__init__()
        self.num_quantiles = num_quantiles

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        if self.num_quantiles is not None:
            numerical = numerical.unflatten(-1, (-1, self.num_quantiles))
        numerical = numerical.sort(dim=-1).values
        if self.num_quantiles is not None:
            numerical = numerical.flatten(-2)
        return table.replace_blocks(numerical=numerical)

    def __repr__(self, *, indent: int = 0) -> str:
        if self.num_quantiles is None:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"num_quantiles={self.num_quantiles})"
        )


class SeriesEnsembleProcessor(EnsembleProcessor):
    r"""Base processor for consecutive, equally spaced time-series data."""

    _offset: Tensor | None

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_offset", None, persistent=False)


class TargetAwareEnsembleProcessor(EnsembleProcessor):
    r"""Base processor with access to unprocessed targets."""

    def __init__(self) -> None:
        super().__init__()
        self._target: EnsembleTable | None = None
