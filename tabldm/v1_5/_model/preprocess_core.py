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

"""Processor base classes, the execution engine, ensemble processing and ``Recipe``."""


from __future__ import annotations


import abc
import copy
import torch
from collections.abc import Iterator, Mapping, Sequence, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast, overload
from torch import Tensor
from torch.nn import Module


from tabldm.v1_5._model._utils import Self
from tabldm.v1_5._model.ensemble import EnsembleTable, TableLike
from tabldm.v1_5._model.relational import RelatedTables
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.tensor_table import TableTensor


# ---- base ----

if TYPE_CHECKING:
    from tabldm.v1_5._model.preprocess_common import Sequential


class Processor(torch.nn.Module, abc.ABC):
    r"""Base processor for tensor-aware table transformations.

    A :class:`Processor` defines a reusable transformation on
    ``TableTensor`` for feature, target and output
    preprocessing.
    A :class:`Processor` learns any required state via :meth:`fit`, and applies
    the transformation via :meth:`transform`. Implementations preserve batch
    dimensions, and preserve rows unless documented otherwise. Batch
    dimensions are processed independently.

    :meth:`fit`, :meth:`transform`, and :meth:`fit_transform` are no-ops for
    stypes outside of :attr:`handles_stypes`.
    """

    #: Semantic types this processor operates on.
    handles_stypes: tuple[Stype, ...]

    #: Whether this processor requires fitting.
    requires_fit: bool

    _fitted_state: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_fitted_state", torch.tensor(False))
        self.__fitted = False

    @property
    def _fitted(self) -> bool:
        return self.__fitted

    @_fitted.setter
    def _fitted(self, value: bool) -> None:
        self._update_fitted(value)

    def _update_fitted(self, value: bool) -> None:
        # Internal callers avoid deferring the property setter until replay.
        self.__fitted = value
        self._fitted_state.fill_(value)

    @property
    def is_fitted(self) -> bool:
        """Whether the processor has all state required for transformation."""
        return not self.requires_fit or self._fitted

    @staticmethod
    def as_processor(processor: object) -> Processor:
        r"""Normalize a processor-like object to a :class:`Processor`.

        Args:
            processor: A processor-like object. A :class:`Processor` is
                returned as-is, a callable is wrapped as a stateless processor,
                and a sequence of processor-like objects is normalized to
                ``Sequential``.
        """
        from tabldm.v1_5._model.preprocess_callable import Callable
        from tabldm.v1_5._model.preprocess_common import Sequential

        if isinstance(processor, Processor):
            return processor
        if callable(processor):
            return Callable(processor)  # type: ignore
        if isinstance(processor, Sequence) and not isinstance(processor, str):
            return Sequential(*processor)
        raise TypeError(
            f"Input must be a 'Processor', callable, or sequence of them "
            f"(got '{type(processor).__name__}')"
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Resize uninitialized buffers before PyTorch copies saved values.
        for name, buffer in self._buffers.items():
            state = state_dict.get(f"{prefix}{name}")
            if (
                buffer is not None
                and isinstance(state, Tensor)
                and (
                    buffer.shape != state.shape or buffer.dtype != state.dtype
                )
            ):
                self._buffers[name] = buffer.new_empty(
                    state.shape,
                    dtype=state.dtype,
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self.__fitted = bool(self._fitted_state)

    def _set_buffer(self, name: str, value: Tensor) -> None:
        # Use register_buffer to avoid assignment errors in torch.compile.
        self.register_buffer(
            name,
            value,
            persistent=name not in self._non_persistent_buffers_set,
        )

    def _set_fitted(self, device: torch.device) -> None:
        # Create fitted state explicitly so tracing preserves its value.
        self._set_buffer(
            "_fitted_state", torch.ones_like(self._fitted_state, device=device)
        )
        self._update_fitted(True)

    def _dynamic_dims(
        self,
    ) -> Iterator[tuple[Tensor, Mapping[int | None, int]]]:
        # Fitted tensors with their dimensions by the dimension of the fitted
        # table that they follow, such as `{-2: -1}` for one entry per row,
        # or by `None` if they follow the fitted data itself. Compiled models
        # keep them dynamic.
        yield from ()

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.__class__.__name__!r} is not fitted; "
                "call 'fit()' before."
            )

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def _transform(self, table: TableTensor) -> TableTensor:
        pass

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        if self.requires_fit:
            self._fit(table, generator=generator)
        return self._transform(table)

    def _handles_table(self, table: TableTensor) -> bool:
        # Check column counts directly so torch.compile can trace this without
        # constructing or intersecting sets of column types.
        for stype in self.handles_stypes:
            if getattr(table, stype.value).size(-1) > 0:
                return True
        return False

    def fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Self:
        r"""Fit the processor.

        Args:
            table: The table used to compute the processor state.
            generator: Pseudorandom number generator used for sampling.
        """
        if not self._handles_table(table):
            return self
        if self.requires_fit:
            self._fit(table, generator=generator)
            self._set_fitted(table.device)
        return self

    def transform(self, table: TableTensor) -> TableTensor:
        r"""Transform ``table``.

        Args:
            table: The table to transform.

        Returns:
            The transformed table.
        """
        if not self._handles_table(table):
            return table
        self._check_is_fitted()
        return self._transform(table)

    def forward(self, table: TableTensor) -> TableTensor:
        r"""Alias of :meth:`transform`."""
        return self.transform(table)

    def fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        r"""Fit the processor and transform ``table``.

        Args:
            table: The table to fit on and transform.
            generator: Pseudorandom number generator used for sampling.

        Returns:
            The transformed table.
        """
        if not self._handles_table(table):
            return table
        out = self._fit_transform(table, generator=generator)
        if self.requires_fit:
            self._set_fitted(table.device)
        return out

    def __add__(self, other: object) -> Sequential:
        from tabldm.v1_5._model.preprocess_common import Sequential

        try:
            other = Processor.as_processor(other)
        except TypeError:
            return NotImplemented
        return Sequential(self, other)

    def __radd__(self, other: object) -> Sequential:
        from tabldm.v1_5._model.preprocess_common import Sequential

        try:
            other = Processor.as_processor(other)
        except TypeError:
            return NotImplemented
        return Sequential(other, self)

    def __repr__(self, *, indent: int = 0) -> str:
        return f"{' ' * indent}{self.__class__.__name__}()"


class InvertibleMixin(abc.ABC):
    r"""Extend a :class:`Processor` by an inverse transformation."""

    @abc.abstractmethod
    def _inverse_transform(self, table: TableTensor) -> TableTensor: ...

    def inverse_transform(self, table: TableTensor) -> TableTensor:
        r"""Apply the inverse transformation to ``table``.

        Args:
            table: The table in transformed representation.

        Returns:
            The table restored to the representation before
            :meth:`~Processor.transform`.
        """
        self._check_is_fitted()
        return self._inverse_transform(table)

    if TYPE_CHECKING:
        # Provided at runtime by `Processor` via the MRO.
        def _check_is_fitted(self) -> None: ...


class EnsembleProcessor(Processor):
    r"""Base processor for ensemble-aware table transformations.

    An :class:`EnsembleProcessor` defines a reusable transformation on
    ``EnsembleTable`` for feature, target and output
    pre/post-processing across ensemble members.
    An :class:`EnsembleProcessor` learns any required state via
    :meth:`fit_ensemble` and applies the transformation via
    :meth:`transform_ensemble`. :meth:`fit_ensemble`,
    :meth:`transform_ensemble`, and :meth:`fit_transform_ensemble`
    are no-ops for stypes outside of
    ``Processor.handles_stypes``.

    As a ``Processor``, it also accepts a
    ``TableTensor`` and processes it as an ensemble
    with one member.
    """

    @staticmethod
    def as_processor(processor: object) -> EnsembleProcessor:
        r"""Normalize a processor-like object to a :class:`EnsembleProcessor`.

        Args:
            processor: A processor-like object. An :class:`EnsembleProcessor`
                is returned as-is, and any ordinary processor-like object is
                adapted to ensemble processing.
        """
        from tabldm.v1_5._model.preprocess_common import EnsembleProcessorAdapter

        processor = Processor.as_processor(processor)
        if isinstance(processor, EnsembleProcessor):
            return processor
        return EnsembleProcessorAdapter(processor)

    @staticmethod
    def _merge_stypes(processors: Iterable[Processor]) -> tuple[Stype, ...]:
        """Combine column types without duplicates, in input order."""
        return tuple(
            dict.fromkeys(
                stype
                for processor in processors
                for stype in processor.handles_stypes
            )
        )

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self._fit_ensemble(
            EnsembleTable.from_table(table, num_members=1),
            generator=generator,
        )

    def _transform(self, table: TableTensor) -> TableTensor:
        output = self._transform_ensemble(
            EnsembleTable.from_table(table, num_members=1)
        )
        return output[0]

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        if not self.requires_fit:
            return self._transform(table)
        output = self._fit_transform_ensemble(
            EnsembleTable.from_table(table, num_members=1),
            generator=generator,
        )
        return output[0]

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        pass

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        if self.requires_fit:
            self._fit_ensemble(ensemble_table, generator=generator)
        return self._transform_ensemble(ensemble_table)

    def fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> Self:
        """Fit the processor on an ensemble table.

        Args:
            ensemble_table: Ensemble table used to compute the processor state.
            generator: Pseudorandom number generator used for sampling.
        """
        if not any(
            self._handles_table(group)
            for group in ensemble_table._iter_groups()
        ):
            return self
        if self.requires_fit:
            self._fit_ensemble(ensemble_table, generator=generator)
            self._set_fitted(ensemble_table[0].device)
        return self

    def transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        """Transform an ensemble table with fitted state.

        Args:
            ensemble_table: Ensemble table to transform.

        Returns:
            The transformed ensemble table.
        """
        if not any(
            self._handles_table(group)
            for group in ensemble_table._iter_groups()
        ):
            return ensemble_table
        self._check_is_fitted()
        return self._transform_ensemble(ensemble_table)

    def fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        """Fit the processor and transform an ensemble table.

        Args:
            ensemble_table: Ensemble table to fit on and transform.
            generator: Pseudorandom number generator used for sampling.

        Returns:
            The transformed ensemble table.
        """
        if not any(
            self._handles_table(group)
            for group in ensemble_table._iter_groups()
        ):
            return ensemble_table
        output = self._fit_transform_ensemble(
            ensemble_table,
            generator=generator,
        )
        if self.requires_fit:
            self._set_fitted(ensemble_table[0].device)
        return output


class EnsembleInvertibleMixin(InvertibleMixin):
    r"""Extend a :class:`EnsembleProcessor` by an inverse transformation."""

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        output = self._inverse_transform_ensemble(
            EnsembleTable.from_table(table, num_members=1)
        )
        return output[0]

    @abc.abstractmethod
    def _inverse_transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable: ...

    def inverse_transform_ensemble(
        self, ensemble_table: EnsembleTable
    ) -> EnsembleTable:
        r"""Apply the inverse transformation to ``ensemble_table``.

        Args:
            ensemble_table: The ensemble table in transformed representation.

        Returns:
            The table restored to the representation before
            :meth:`~EnsembleProcessor.transform_ensemble`.
        """
        self._check_is_fitted()
        return self._inverse_transform_ensemble(ensemble_table)


# ---- recipe ----

@dataclass(init=False, repr=False)
class Recipe:
    """Processing contract around an external model boundary.

    A recipe bundles three processing pipelines, one per role the data plays
    relative to the model:

    - ``features``: model inputs, transformed before the model.
    - ``target``: labels transformed forward before the model. Regression
      predictions are inverted through this pipeline; classification outputs
      are reconstructed from the fitted target categories instead.
    - ``output``: transforms member outputs after they have been mapped to a
      common class or target space and stacked as ``[E, ..., R, O]``. An
      explicit dimension-changing step such as
      ``AverageEstimators`` removes ``E``; without one,
      the output remains stacked. Steps before the reducer must support
      stacked outputs, while steps after it receive already-reduced outputs.

    Each pipeline exposes ``fit``/``transform``/``fit_transform`` and, when its
    steps are invertible, ``inverse_transform``. Call them directly, e.g.
    ``recipe.features.transform(table)`` or
    ``recipe.target.inverse_transform(prediction)``. Recipes do not infer each
    step's non-finite input contract; order steps so values are imputed before
    processors that do not explicitly document non-finite support.

    Args:
        features: Steps applied to model inputs before model execution.
        target: Steps applied to labels before model execution.
        output: Steps applied to stacked model outputs.
    """

    _features: EnsembleProcessor
    _target: EnsembleProcessor
    _output: EnsembleProcessor

    def __init__(
        self,
        features: Processor | Iterable[Processor] | None = None,
        target: Processor | Iterable[Processor] | None = None,
        output: Processor | Iterable[Processor] | None = None,
    ) -> None:
        self._set_features(features)
        self._set_target(target)
        self._set_output(output)

    @property
    def features(self) -> EnsembleProcessor:
        r"""The steps applied to model inputs."""
        return self._features

    @features.setter
    def features(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        self._set_features(processor)

    def _set_features(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        if processor is None:
            processor = _common.Identity()
        self._features = EnsembleProcessor.as_processor(processor)

    @property
    def target(self) -> EnsembleProcessor:
        r"""The steps applied to labels."""
        return self._target

    @target.setter
    def target(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        self._set_target(processor)

    def _set_target(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        if processor is None:
            processor = _common.Identity()
        self._target = EnsembleProcessor.as_processor(processor)

        if any(
            isinstance(m, _common.TaskDispatch) for m in _iter_modules(self.target)
        ):
            raise ValueError(
                "'TaskDispatch' is not supported in 'Recipe.target'"
            )
        if any(
            isinstance(m, _common.TableDispatch) for m in _iter_modules(self.target)
        ):
            raise ValueError(
                "'TableDispatch' is not supported in 'Recipe.target'"
            )

    @property
    def output(self) -> EnsembleProcessor:
        r"""The steps applied to model outputs."""
        return self._output

    @output.setter
    def output(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        self._set_output(processor)

    def _set_output(
        self,
        processor: Processor | Iterable[Processor] | None,
    ) -> None:
        if processor is None:
            processor = _common.Identity()
        self._output = EnsembleProcessor.as_processor(processor)

        if any(
            isinstance(m, _common.TableDispatch) for m in _iter_modules(self.output)
        ):
            raise ValueError(
                "'TableDispatch' is not supported in 'Recipe.output'"
            )
        if self.output.requires_fit:
            raise ValueError("'Recipe.output' should not require fitting")

    def prepend_features(self, processor: object) -> Self:
        """Prepend a processor to the feature pipeline."""
        self.features = processor + self.features
        return self

    def append_features(self, processor: object) -> Self:
        """Append a processor to the feature pipeline."""
        self.features = self.features + processor
        return self

    def prepend_target(self, processor: object) -> Self:
        """Prepend a processor to the target pipeline."""
        self.target = processor + self.target
        return self

    def append_target(self, processor: object) -> Self:
        """Append a processor to the target pipeline."""
        self.target = self.target + processor
        return self

    def prepend_output(self, processor: object) -> Self:
        """Prepend a processor to the output pipeline."""
        self.output = processor + self.output
        return self

    def append_output(self, processor: object) -> Self:
        """Append a processor to the output pipeline."""
        self.output = self.output + processor
        return self

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  features={self.features.__repr__(indent=2)[2:]},\n"
            f"  target={self.target.__repr__(indent=2)[2:]},\n"
            f"  output={self.output.__repr__(indent=2)[2:]},\n"
            ")"
        )


def _iter_modules(
    module: Module, seen: set[Module] | None = None
) -> Iterator[Module]:
    # torch.compile can reject modules()/named_modules() while tracing
    # processor initialization. Call Module.named_children directly to visit
    # their registered children.
    if seen is None:
        seen = set()
    if module in seen:
        return
    seen.add(module)
    yield module
    for _, child in Module.named_children(module):
        yield from _iter_modules(child, seen)


# ---- execution ----

class MemberContext(NamedTuple):
    """Transformed context tables for one ensemble member."""

    x: TableTensor
    y: TableTensor
    x_context_only: TableTensor | None
    related_tables: RelatedTables[TableTensor] | None
    #: Semantic types of the raw context columns before ``recipe.features``.
    input_stypes: Mapping[str, Stype]


class MemberQuery(NamedTuple):
    """Transformed query tables for one ensemble member."""

    x: TableTensor
    related_tables: RelatedTables[TableTensor] | None


class RecipeExecution:
    """Recipe execution manager during model processing."""

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe

        self._related_processors: Mapping[str, EnsembleProcessor] | None = None
        self._related_locations: (
            Mapping[str, tuple[tuple[int, int], ...]] | None
        ) = None
        self._num_estimators: int | None = None
        self._y_locations: tuple[tuple[int, int], ...] | None = None

    @property
    def num_members(self) -> int:
        r"""The number of fitted members."""
        assert self._y_locations is not None
        return len(self._y_locations)

    def _dynamic_dims(
        self,
    ) -> Iterator[tuple[Tensor, Mapping[int | None, int]]]:
        processors = [
            self.recipe.features,
            self.recipe.target,
            *(self._related_processors or {}).values(),
        ]
        for processor in processors:
            for module in _iter_modules(processor):
                if isinstance(module, Processor):
                    yield from module._dynamic_dims()

    @overload
    def fit_transform(
        self,
        x: Tensor | TableTensor,
        y: Tensor | TableTensor,
        related_tables: RelatedTables | None,
        *,
        num_members: int | None = None,
        context_only_columns: Sequence[str] | Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[MemberContext, ...]: ...

    @overload
    def fit_transform(
        self,
        x: Tensor | TableTensor,
        y: None,
        related_tables: RelatedTables | None,
        *,
        num_members: int | None = None,
        context_only_columns: None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[MemberQuery, ...]: ...

    def fit_transform(
        self,
        x: Tensor | TableTensor,
        y: Tensor | TableTensor | None,
        related_tables: RelatedTables | None,
        *,
        num_members: int | None = None,
        context_only_columns: Sequence[str] | Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[MemberContext | MemberQuery, ...]:
        """Fit and transform context data."""
        self._num_estimators = num_members

        # Transform target first to be able to resolve task type. Inverse
        # target transforms require distinct member assignment:
        series_processors: tuple[_common.SeriesEnsembleProcessor, ...] = ()
        if y is not None:
            y: EnsembleTable = _to_ensemble_table(y, num_members, expand=True)

            for processor in (
                self.recipe.features,
                self.recipe.output,
            ):
                for module in _iter_modules(processor):
                    if isinstance(module, _common.TargetAwareEnsembleProcessor):
                        module._target = y

            series_processors = tuple(
                module
                for processor in (self.recipe.features, self.recipe.target)
                for module in _iter_modules(processor)
                if isinstance(module, _common.SeriesEnsembleProcessor)
            )
            for module in series_processors:
                module._set_buffer(
                    name="_offset",
                    value=torch.zeros(
                        size=(len(y),),
                        dtype=torch.long,
                        device=y[0].device,
                    ),
                )

            y = self.recipe.target.fit_transform_ensemble(
                y, generator=generator
            )
            self._y_locations = y._locations

            task_dispatchers = tuple(
                module
                for processor in (self.recipe.features, self.recipe.output)
                for module in _iter_modules(processor)
                if isinstance(module, _common.TaskDispatch)
            )
            if len(task_dispatchers) > 0:
                if any(group.size(-1) != 1 for group in y._iter_groups()):
                    raise ValueError(
                        "Expected the transformed target to contain exactly "
                        "one column"
                    )

                if all(
                    group.numerical.size(-1) == 1 for group in y._iter_groups()
                ):
                    task = "regression"
                elif all(
                    group.categorical.size(-1) == 1
                    for group in y._iter_groups()
                ):
                    task = "classification"
                else:
                    raise ValueError(
                        "'Recipe.target' must resolve to a single task type"
                    )

                for task_dispatcher in task_dispatchers:
                    task_dispatcher._task = task

        self._related_processors = None
        self._related_locations = None
        related_ensembles: Mapping[str, EnsembleTable] = {}
        if related_tables is not None:
            self._related_processors = {}
            self._related_locations = {}
            for name, table in related_tables.tables.items():
                processor = copy.deepcopy(self.recipe.features)
                for module in _iter_modules(processor):
                    if isinstance(module, _common.TableDispatch):
                        module._route = "related"
                self._related_processors[name] = processor
                ensemble_table = _to_ensemble_table(table, num_members)
                self._related_locations[name] = ensemble_table._locations
                related_ensembles[name] = processor.fit_transform_ensemble(
                    ensemble_table,
                    generator=generator,
                )
                for module in _iter_modules(processor):
                    if isinstance(module, _common.SeriesEnsembleProcessor):
                        module._set_buffer(
                            name="_offset",
                            value=torch.tensor(
                                data=[
                                    ensemble_table[i].size(-2)
                                    for i in range(len(ensemble_table))
                                ],
                                dtype=torch.long,
                                device=ensemble_table[0].device,
                            ),
                        )

        for module in _iter_modules(self.recipe.features):
            if isinstance(module, _common.TableDispatch):
                module._route = "task"

        x_context_only: EnsembleTable | None = None
        if context_only_columns:
            assert y is not None
            if not isinstance(x, TableTensor):
                x = TableTensor.from_tensor(cast(Tensor, x))
            context_only_columns = [str(col) for col in context_only_columns]
            processor = copy.deepcopy(self.recipe.features)
            x_context_only = processor.fit_transform_ensemble(
                _to_ensemble_table(
                    x.select_columns(context_only_columns), num_members
                ),
                generator=generator,
            )
            x = x.drop_columns(context_only_columns)

        inputs = _to_ensemble_table(x, num_members)
        x: EnsembleTable = self.recipe.features.fit_transform_ensemble(
            inputs,
            generator=generator,
        )

        for module in series_processors:
            module._set_buffer(
                name="_offset",
                value=torch.tensor(
                    data=[x[i].size(-2) for i in range(len(x))],
                    dtype=torch.long,
                    device=x[0].device,
                ),
            )

        members: list[MemberContext | MemberQuery] = []
        for member_id in range(len(x)):
            related_tables_i: RelatedTables[TableTensor] | None = None
            if related_tables is not None:
                related_tables_i = RelatedTables(
                    tables={
                        name: table[member_id]
                        for name, table in related_ensembles.items()
                    },
                    relationships=related_tables.relationships,
                    task_links=related_tables.task_links,
                )
            if y is not None:
                member = MemberContext(
                    x=x[member_id],
                    y=y[member_id],
                    x_context_only=x_context_only[member_id]
                    if x_context_only is not None
                    else None,
                    related_tables=related_tables_i,
                    input_stypes=inputs[member_id].stypes,
                )
            else:
                member = MemberQuery(
                    x=x[member_id],
                    related_tables=related_tables_i,
                )
            members.append(member)

        return tuple(members)

    def transform(
        self,
        x: Tensor | TableTensor,
        related_tables: RelatedTables | None,
    ) -> tuple[MemberQuery, ...]:
        """Transform query data."""
        x: EnsembleTable = _to_ensemble_table(x, self._num_estimators)
        x = self.recipe.features.transform_ensemble(x)

        related_ensembles: Mapping[str, EnsembleTable] = {}
        if related_tables is not None:
            assert self._related_processors is not None
            assert self._related_locations is not None
            for name, table in related_tables.tables.items():
                processor = self._related_processors[name]
                ensemble_table = _to_ensemble_table(
                    table, self._num_estimators
                )
                ensemble_table = _align_to_fitted_groups(
                    ensemble_table,
                    self._related_locations[name],
                )
                related_ensembles[name] = processor.transform_ensemble(
                    ensemble_table
                )

        members: list[MemberQuery] = []
        for member_id in range(len(x)):
            related_tables_i: RelatedTables[TableTensor] | None = None
            if related_tables is not None:
                related_tables_i = RelatedTables(
                    tables={
                        name: table[member_id]
                        for name, table in related_ensembles.items()
                    },
                    relationships=related_tables.relationships,
                    task_links=related_tables.task_links,
                )
            members.append(
                MemberQuery(
                    x=x[member_id],
                    related_tables=related_tables_i,
                )
            )

        return tuple(members)

    def inverse_transform_target(
        self,
        outputs: Sequence[TableTensor],
    ) -> tuple[TableTensor, ...]:
        """Invert fitted target transforms on member outputs."""
        assert len(outputs) == self.num_members

        # Reconstruct the group layout of the transformed target:
        assert self._y_locations is not None
        num_groups = max(group for group, _ in self._y_locations) + 1
        groups: list[list[TableTensor | None]] = [
            [] for _ in range(num_groups)
        ]
        for group_id, _ in self._y_locations:
            groups[group_id].append(None)
        for i, (group_id, position) in enumerate(self._y_locations):
            groups[group_id][position] = outputs[i]

        table = EnsembleTable(
            groups=[
                cast(
                    TableTensor,
                    group[0].unsqueeze(0)  # type: ignore
                    if len(group) == 1
                    else torch.stack(group, dim=0),  # type: ignore
                )
                for group in groups
            ],
            locations=self._y_locations,
        )

        if not isinstance(self.recipe.target, EnsembleInvertibleMixin):
            raise RuntimeError("Target recipe is not invertible")
        table = self.recipe.target.inverse_transform_ensemble(table)
        return tuple(table[i] for i in range(len(table)))

    def transform_output(
        self,
        outputs: Sequence[TableTensor],
    ) -> TableTensor:
        """Apply ``recipe.output`` to member outputs."""
        if len(outputs) == 1:
            out = outputs[0].unsqueeze(0)
        else:
            expected = set(outputs[0].numerical_columns)
            for output in outputs[1:]:
                if set(output.numerical_columns) != expected:
                    raise ValueError(
                        "Expected all model outputs to have the same columns "
                        "before applying 'Recipe.output'. Ensure every target "
                        "contains the same set of classes."
                    )

            out = torch.stack(list(outputs), dim=0)

        return self.recipe.output.transform(cast(TableTensor, out))


def _align_to_fitted_groups(
    ensemble_table: EnsembleTable,
    fitted_locations: Sequence[tuple[int, int]],
) -> EnsembleTable:
    """Align query groups with the fitted related-table groups."""
    fitted_locations = tuple(fitted_locations)
    if ensemble_table._locations == fitted_locations:
        return ensemble_table

    members_by_fitted_position: list[dict[int, list[int]]] = [
        {} for _ in range(max(group for group, _ in fitted_locations) + 1)
    ]
    for member_id, (group, position) in enumerate(fitted_locations):
        members_by_fitted_position[group].setdefault(position, []).append(
            member_id
        )

    groups = []
    locations = list(fitted_locations)
    for group_id, fitted_positions in enumerate(members_by_fitted_position):
        positions_and_members = tuple(sorted(fitted_positions.items()))
        sources_by_position = tuple(
            tuple(
                dict.fromkeys(
                    ensemble_table._locations[member_id]
                    for member_id in member_ids
                )
            )
            for _, member_ids in positions_and_members
        )

        # A fitted position may fan out only when its state can broadcast over
        # the entire group; otherwise states could map to the wrong queries.
        if len(sources_by_position) > 1 and any(
            len(sources) > 1 for sources in sources_by_position
        ):
            raise ValueError(
                "Cannot align query tables with fitted related-table groups"
            )

        if len(sources_by_position) == 1:
            source_locations = sources_by_position[0]
            position_by_source = {
                source: position
                for position, source in enumerate(source_locations)
            }
            for member_id in positions_and_members[0][1]:
                locations[member_id] = (
                    group_id,
                    position_by_source[ensemble_table._locations[member_id]],
                )
        else:
            source_locations = tuple(
                sources[0] for sources in sources_by_position
            )

        tables = tuple(
            ensemble_table._groups[group][position]
            for group, position in source_locations
        )
        # Reuse one shared query without materializing a copy per fitted state.
        if all(source == source_locations[0] for source in source_locations):
            table = tables[0]
            output = cast(
                TableTensor,
                table.unsqueeze(0).expand(len(tables), *table.size()),
            )
        else:
            packed_groups, _ = EnsembleTable._pack_tables(tables)
            if len(packed_groups) != 1:
                raise ValueError(
                    "Cannot align query tables with fitted related-table "
                    "groups"
                )
            output = packed_groups[0]
        groups.append(output)

    return EnsembleTable(groups=groups, locations=locations)


def _to_ensemble_table(
    x: Tensor | TableLike,
    num_estimators: int | None,
    *,
    expand: bool = False,
) -> EnsembleTable:
    r"""Convert model input data into an ensemble-aware representation.

    Args:
        x: The input table.
        num_estimators: Number of estimators to represent. If ``None``, a 2D
            input creates one estimator and higher-rank inputs infer the
            estimator count from their leading dimension.
        expand: Whether to expand shared inputs into distinct logical member
            positions.
    """
    if isinstance(x, EnsembleTable):
        if num_estimators is not None and num_estimators != len(x):
            raise ValueError(
                f"Expected {num_estimators} members in 'EnsembleTable' "
                f"(got {len(x)})"
            )
        if expand:
            groups = [x.expanded_group(i) for i in range(x.num_groups)]
            locations = []
            next_pos = [0] * x.num_groups
            for i, _ in x._locations:
                locations.append((i, next_pos[i]))
                next_pos[i] += 1
            x = EnsembleTable(
                groups=tuple(groups),
                locations=tuple(locations),
            )
        if len(x) < 1:
            raise ValueError("'num_estimators' needs to be positive")
        return x

    if not isinstance(x, TableTensor):
        x = TableTensor.from_tensor(x)

    # Treat leading dimension as ensemble dimension:
    if x.dim() > 2 and num_estimators is None:
        locations = tuple((0, i) for i in range(x.size(0)))
        x = EnsembleTable(groups=(x,), locations=locations)
        if len(x) < 1:
            raise ValueError("'num_estimators' needs to be positive")
        return x

    num_estimators = 1 if num_estimators is None else num_estimators
    if num_estimators < 1:
        raise ValueError("'num_estimators' needs to be positive")

    # Add a leading ensemble dimension:
    x = x.unsqueeze(0)
    if expand:
        x = x.expand(num_estimators, *x.size()[1:])

    if x.size(0) == 1:
        locations = ((0, 0),) * num_estimators
    else:
        locations = tuple((0, i) for i in range(num_estimators))

    return EnsembleTable(groups=(cast(TableTensor, x),), locations=locations)


# Imported last: preprocess_common builds on the classes above, and the methods above reach back
# into it lazily through this module reference.
import tabldm.v1_5._model.preprocess_common as _common  # noqa: E402
