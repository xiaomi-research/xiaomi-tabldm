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


"""In-context-learning model base: ICLModel, ECOC wrapper, callbacks and compile helpers."""


from __future__ import annotations


import abc
import copy
import math
import torch
from collections.abc import Callable, Iterator, Sequence, Hashable, Iterable, Mapping
from contextlib import ContextDecorator
from functools import partial
from typing import ClassVar, Any, cast, Generic, TypeVar
from torch import Tensor


from tabldm.v1_5._model._utils import (
    Self,
    warn_once,
    inference_mode,
    set_pinned_max_round_threshold,
)
from tabldm.v1_5._model.cache import Cache
from tabldm.v1_5._model.ensemble import EnsembleTable
from tabldm.v1_5._model.preprocess_core import Recipe, MemberContext, MemberQuery, RecipeExecution
from tabldm.v1_5._model.relational import RelatedTables, RelatedTablesSchema
from tabldm.v1_5._model.stype import Stype, StypeLike
from tabldm.v1_5._model.task import Task, TaskLike
from tabldm.v1_5._model.tensor_base import DeviceMixin
from tabldm.v1_5._model.tensor_table import TableTensor, TableSchema
from tabldm.v1_5._model.tensor_var_len import _mark_dynamic


class Callback:
    r"""Base class for callbacks attached to a model."""

    #: Whether this callback requires gradient calculation.
    requires_grad: ClassVar[bool] = False

    def on_context_preprocessing_end(
        self,
        model: torch.nn.Module,
        x: TableTensor,
        y: TableTensor,
        x_context_only: TableTensor | None,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> tuple[
        TableTensor,
        TableTensor,
        TableTensor | None,
        RelatedTables[TableTensor] | None,
    ]:
        r"""Called after context preprocessing.

        Args:
            model: The model receiving the callback.
            x: The feature tensor of in-context examples with shape
                ``[..., R, D]`` with ``R`` rows and ``D`` columns.
            y: The targets of in-context examples with shape ``[..., R, Y]``,
                where ``Y`` is the number of target columns.
            x_context_only: The feature tensor available only in context with
                shape ``[..., R, D_only]``, or ``None`` when absent.
            related_tables: Related context for in-context examples.
        """
        return x, y, x_context_only, related_tables

    def on_query_preprocessing_end(
        self,
        model: torch.nn.Module,
        x: TableTensor,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> tuple[TableTensor, RelatedTables[TableTensor] | None]:
        r"""Called after query preprocessing.

        Args:
            model: the model receiving the callback.
            x: The feature tensor of query examples with shape ``[..., R, D]``
                with ``R`` rows and ``D`` columns.
            related_tables: Related context for query examples.
        """
        return x, related_tables

    def on_model_forward_end(
        self,
        model: torch.nn.Module,
        out: TableTensor,
    ) -> TableTensor:
        """Called after the model forward pass.

        Args:
            model: the model receiving the callback.
            out: The output produced by the model.
        """
        return out


def compile_predict(
    model: ICLModel,
    dynamic_dims: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Callable[..., TableTensor]:
    r"""Compile ``model.predict`` using :func:`torch.compile`.

    One graph serves queries and fits of any size along the dynamic
    dimensions, with any lists of categories, except that a size of zero or
    one compiles a graph of its own, *e.g.*, for a categorical column that
    holds a single category or only missing values in the query or in the
    context. Queries that declare the categories of the context, *e.g.*, a
    pandas ``Categorical`` with fixed categories, avoid it. With dynamic
    dimensions, a query without rows is predicted without the graph.

    Args:
        dynamic_dims: The dimensions of the query to mark as dynamic
            instead of the default of ``model``, *e.g.*, ``(-2,)`` for the
            rows. The tensors that ``fit`` saved follow the query: with
            ``-2``, the context rows are dynamic as well. ``()`` marks none:
            the shapes are static, and every new shape compiles another
            graph. A dimension that the model cannot keep dynamic fails to
            compile.
        **kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the marked
            dimensions are dynamic. ``isolate_recompiles`` defaults to
            ``True``, since all models would otherwise share one recompile
            limit.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    compiled = torch.compile(model.predict, **kwargs)
    if dynamic_dims is None:
        dynamic_dims = model._default_dynamic_dims()
    # Without dynamic dimensions, none of the steps below are needed.
    if not dynamic_dims:
        return compiled
    for patch in model._dynamic_compile_patches():
        compiled = patch(compiled)

    def predict(
        x: Tensor | TableTensor,  # [..., R, D]
        *args: Any,
        **kwargs: Any,
    ) -> TableTensor:
        rows = x.size(-2)
        cache = model._cache
        if rows == 0 or cache is None:
            return model.predict(x, *args, **kwargs)
        # Counted from the last dimension, *e.g.*, `{-2}` for the rows, as the
        # tensors that `fit` saved declare theirs.
        dims = {dim % x.dim() - x.dim() for dim in dynamic_dims}
        # A graph specializes on sizes of zero and one, so a single row is
        # repeated if the rows are dynamic, unless callbacks see the rows.
        # Without a copy, queries that are different slices of one table, such
        # as `table[40:]` and `table[41:44]`, recompile or fail to compile.
        repeat = rows == 1 and -2 in dims and not kwargs.get("callbacks")
        x = x.clone(memory_format=torch.contiguous_format)
        if repeat:
            x = torch.cat([x, x], dim=-2)
        _mark_query(x, dims)
        cache._mark_dynamic(dims)
        out = compiled(x, *args, **kwargs)
        return out[..., :1, :] if repeat else out

    return predict


def _mark_query(x: Tensor, dims: set[int]) -> None:
    for dim in dims:
        dim %= x.dim()
        if isinstance(x, TableTensor):
            x._mark_dynamic(dim)
        else:
            torch._dynamo.mark_dynamic(x, dim)
    if isinstance(x, TableTensor):
        # Like the fitted lists of categories, the lists of the query follow
        # its data.
        for categories in x.categorical.categories:
            _mark_dynamic(categories, 0)


class ECOC(torch.nn.Module):
    """Extend a classifier with `error-correcting output codes <https://arxiv.org/abs/cs/9501101>`_.

    For more than ``max_classes`` classes, this uses the approach from
    `TabPFN Extensions <https://github.com/PriorLabs/tabpfn-extensions>`__:
    batched tasks each separate ``max_classes - 1`` classes and merge the rest.
    Scores average log probabilities over tasks where each class is separate.
    Apply softmax to normalize them.

    Args:
        max_classes: Number of classes supported by the model.
    """

    def __init__(self, max_classes: int) -> None:
        super().__init__()
        self.max_classes = max_classes

    def forward(
        self,
        model: torch.nn.Module,
        x: Tensor,
        y: Tensor,
        *,
        num_classes: int,
        num_members: int = 1,
        cache: Cache | None = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Predict scores over the original classes.

        Args:
            model: Classifier accepting ``model(x, y, **kwargs)`` with leading
                batch dimensions and returning ``[..., R_query, max_classes]``
                logits. Must accept ``cache`` when caching is used.
            x: Context then query features of shape ``[..., R, C]``, for
                ``R`` rows and ``C`` columns.
            y: Integer context labels in ``[0, num_classes)``, of shape
                ``[..., R_context]``.
            num_classes: Total number of target classes ``K``, including those
                absent from the context.
            num_members: Number of ensemble members stacked along the first
                dimension of ``x`` and ``y``. Each member draws its own
                codebook, in member order, as separate calls would.
            cache: Cache for model state and the codebook. On replay, pass
                query-only ``x``, an empty context axis in ``y``, and the same
                ``num_classes``.
            generator: Codebook sampling generator on ``x.device``. Ignored
                on cache replay.
            kwargs: Model arguments. Tensors must broadcast over the leading
                task dimension.

        Returns:
            Scores of shape ``[..., R_query, K]`` for the query rows: model
            logits within class capacity, otherwise averaged log probabilities.
        """
        if num_classes <= self.max_classes:
            if cache is not None:
                kwargs["cache"] = cache
            return model(x, y, **kwargs)[..., :num_classes]

        if cache is not None and cache.is_replaying:
            codebook = cast(Tensor, cache["ecoc_codebook"])
            if num_classes != codebook.size(-1):
                raise ValueError(
                    "'num_classes' must match the cached ECOC codebook "
                    f"(expected {codebook.size(-1)}, got {num_classes})"
                )
            kwargs["cache"] = cast(Cache, cache["ecoc_model"])
        elif num_members == 1:
            # [T, K]
            codebook = self._draw_codebook(num_classes, x.device, generator)
        else:
            # [E, T, K]
            codebook = torch.stack(
                [
                    self._draw_codebook(num_classes, x.device, generator)
                    for _ in range(num_members)
                ]
            )
        if cache is not None and not cache.is_replaying:
            cache["ecoc_codebook"] = codebook
            kwargs["cache"] = cache["ecoc_model"] = Cache()

        T = codebook.size(-2)
        if codebook.dim() == 2:
            y = codebook.index_select(dim=1, index=y.reshape(-1)).view(
                T, *y.shape
            )  # [T, ..., R_context]
        else:
            E = codebook.size(0)
            y = (
                codebook.gather(
                    dim=-1,
                    index=y.long().reshape(E, 1, -1).expand(E, T, -1),
                )  # [E, T, N]
                .view(E, T, *y.shape[1:])
                .movedim(1, 0)
            )  # [T, E, ..., R_context]
        logits = model(x=x.expand(T, *x.shape), y=y, **kwargs)
        if codebook.dim() == 2:
            index = codebook.view(T, *(1,) * (logits.dim() - 2), num_classes)
        else:
            index = codebook.movedim(1, 0).reshape(
                T, E, *(1,) * (logits.dim() - 3), num_classes
            )
        scores = logits.log_softmax(dim=-1).gather(
            dim=-1,
            index=index.expand(*logits.shape[:-1], num_classes),
        )  # [T, ..., R_query, K]
        active = index != self.max_classes - 1
        return scores.masked_fill(~active, 0).sum(dim=0) / active.sum(dim=0)

    def _draw_codebook(
        self,
        num_classes: int,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Tensor:
        rest_idx = self.max_classes - 1
        num_codes = max(
            # Give every class its own output in at least one task.
            math.ceil(num_classes / rest_idx),
            4 * math.ceil(math.log(num_classes, self.max_classes)),
        )
        # Bound the quadratic distance search for large targets.
        num_draws = 50 if num_classes <= 200 else 1
        codebook = torch.full(
            size=(num_draws, num_codes, num_classes),
            fill_value=rest_idx,
            dtype=torch.long,
            device=device,
        )
        coverage = torch.zeros(num_draws, num_classes, device=device)
        for code in codebook.unbind(dim=1):
            priority = coverage + 0.1 * torch.rand(
                num_draws, num_classes, device=device, generator=generator
            )
            chosen = priority.argsort(dim=-1)[:, :rest_idx]
            symbols = torch.rand(
                num_draws, rest_idx, device=device, generator=generator
            ).argsort(dim=-1)
            code.scatter_(dim=-1, index=chosen, src=symbols)
            coverage.scatter_add_(
                dim=-1,
                index=chosen,
                src=torch.ones_like(chosen, dtype=coverage.dtype),
            )

        if num_draws == 1:
            return codebook[0]

        distance = torch.zeros(
            num_draws,
            num_classes,
            num_classes,
            dtype=torch.long,
            device=device,
        )
        for code in codebook.unbind(dim=1):
            distance += code.unsqueeze(-1) != code.unsqueeze(-2)
        rows, cols = torch.triu_indices(
            num_classes, num_classes, offset=1, device=device
        )
        pairwise = distance[:, rows, cols]
        # Prefer minimum distance, breaking ties by total pairwise distance.
        score = pairwise.amin(dim=-1) * (
            pairwise.size(-1) * num_codes + 1
        ) + pairwise.sum(dim=-1)
        return codebook.index_select(0, score.argmax().view(1)).squeeze(0)


# ---- model ----

T = TypeVar("T", bound=Tensor | DeviceMixin)


class Model(torch.nn.Module, abc.ABC):
    r"""Base model for foundation models on structured data.

    :class:`Model` extends :class:`torch.nn.Module` by unified pre-processing
    and post-processing routines, caching, and ensembling.
    """

    #: Semantic types supported for input columns in this model.
    supported_feature_stypes: ClassVar[frozenset[Stype]]

    def __init__(self) -> None:
        super().__init__()

        self._cache: Cache | None = None
        self._transfer_streams: dict[torch.device, torch.cuda.Stream] = {}

    @abc.abstractmethod
    def default_recipe(self) -> Recipe:
        r"""Return the default processing recipe for this model."""

    def clear(self) -> None:
        r"""Clear any cached state."""
        self._cache = None

    # Helpers #################################################################

    def _prefetch(
        self,
        items: Sequence[T],
        device: torch.device,
    ) -> "_Prefetcher[T]":

        stream: torch.cuda.Stream | None = None
        if device.type == "cuda":
            if device not in self._transfer_streams:
                self._transfer_streams[device] = torch.cuda.Stream(device)
            stream = self._transfer_streams[device]

        return _Prefetcher(items, device, stream)

    # Python Builtins #########################################################

    def __getstate__(self) -> dict[str, object]:
        for stream in self._transfer_streams.values():
            stream.synchronize()
        state = super().__getstate__()
        state.pop("_transfer_streams", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        self._transfer_streams = {}

    def __repr__(self) -> str:
        device = next(self.parameters()).device
        device_repr = f"device={device}" if device.type != "cpu" else ""
        return f"{self.__class__.__name__}({device_repr})"

    # Helpers #################################################################

    def _validate_feature_stype(self, x: TableTensor) -> None:
        invalid = x.active_stypes - self.supported_feature_stypes - {Stype.id}
        if len(invalid) > 0:
            stypes = ", ".join(f"{str(stype)!r}" for stype in invalid)
            warn_once(
                key="model-unsupported-feature-stypes",
                message=(
                    f"{self.__class__.__name__!r} received unsupported "
                    f"feature stypes {stypes}. Columns with unsupported "
                    f"feature stypes will not be consumed by the model."
                ),
            )


def _copy_to_device(
    tensor: Tensor,
    device: torch.device,
    stream: torch.cuda.Stream,
) -> Tensor:
    """Keep copy allocations separate from the parent graph's buffer reuse."""
    with torch.cuda.stream(stream):
        return tensor.to(device=device, non_blocking=True)


# Keep eager imports working on PyTorch 2.7; this API was added in 2.8.
if hasattr(torch.compiler, "nested_compile_region"):
    _copy_to_device = torch.compiler.nested_compile_region(_copy_to_device)


def _transfer(
    item: T,
    device: torch.device,
    stream: torch.cuda.Stream,
) -> T:
    """Move a tensor or tensor container onto the prefetch stream."""
    if not torch.compiler.is_compiling():
        with torch.cuda.stream(stream):
            return item.to(device=device, non_blocking=True)  # type: ignore
    if isinstance(item, DeviceMixin):
        return item._apply_tensor(
            partial(_transfer, device=device, stream=stream)
        )
    if item.device == device:
        return item
    return _copy_to_device(item, device, stream)  # type: ignore


class _Prefetcher(Generic[T]):
    def __init__(
        self,
        items: Sequence[T],
        device: torch.device,
        stream: torch.cuda.Stream | None,
    ) -> None:
        if len(items) == 0:
            raise ValueError("Expected at least one item to prefetch")

        self._items = items
        self._device = device
        self._transfer_stream = stream

        self._compute_stream: torch.cuda.Stream | None = None
        self._next: T | None = None

    def __enter__(self) -> Self:
        if self._transfer_stream is not None:
            self._compute_stream = torch.cuda.current_stream(self._device)
            try:
                self._next = _transfer(
                    item=self._items[0],
                    device=self._device,
                    stream=self._transfer_stream,
                )
            except BaseException:
                self._transfer_stream.synchronize()
                raise
        else:
            self._next = self._items[0].to(self._device)  # type: ignore

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        *args: object,
    ) -> None:
        if exc_type is not None and self._transfer_stream is not None:
            self._transfer_stream.synchronize()

    def __iter__(self) -> Iterator[T]:
        for i in range(len(self._items)):
            item, self._next = self._next, None
            assert item is not None

            if self._transfer_stream is not None:
                assert self._compute_stream is not None
                event = self._transfer_stream.record_event()
                self._compute_stream.wait_event(event)
                if isinstance(item, DeviceMixin):
                    for tensor in item._tensors():
                        tensor.record_stream(self._compute_stream)
                else:
                    item.record_stream(self._compute_stream)

            if i + 1 < len(self._items):
                self._next = self._items[i + 1]

            if self._next is not None:
                if self._transfer_stream is not None:
                    self._next = _transfer(
                        item=self._next,
                        device=self._device,
                        stream=self._transfer_stream,
                    )
                else:
                    self._next = self._next.to(self._device)  # type: ignore

            yield item


class ICLModel(Model):
    r"""Base model for in-context foundation models on structured data.

    :class:`ICLModel` defines the public interface shared among in-context
    foundation models on structured data.

    Args:
        task: The tasks to initialize. If ``None``, all tasks supported by this
            model are initialized.
    """

    #: Semantic types supported for target columns in this model.
    supported_target_stypes: ClassVar[frozenset[Stype]]

    #: Prediction tasks supported in this model.
    supported_tasks: ClassVar[frozenset[Task]]

    #: Whether this model supports multi-target predictions.
    supports_multi_target: ClassVar[bool]

    #: Whether this model supports columns available only in the context.
    supports_context_only_columns: ClassVar[bool]

    #: Whether this model supports additional related context.
    supports_related_tables: ClassVar[bool]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if hasattr(cls, "supported_target_stypes"):
            cls.supported_tasks = frozenset(
                Task.from_stype(stype) for stype in cls.supported_target_stypes
            )

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
    ) -> None:
        super().__init__()

        if task is None:
            self.tasks = self.supported_tasks
        elif isinstance(task, str):
            self.tasks = frozenset({Task(task)})
        else:
            self.tasks = frozenset({Task(t) for t in task})

        if not self.tasks.issubset(self.supported_tasks):
            invalid = ", ".join(
                f"{str(task)!r}" for task in self.tasks - self.supported_tasks
            )
            raise ValueError(
                f"{self.__class__.__name__!r} received unsupported tasks "
                f"{invalid}"
            )

    def forward(
        self,
        x_context: Tensor | TableTensor,  # [..., R_context, D]
        y_context: Tensor | TableTensor,  # [..., R_context, Y]
        x_query: Tensor | TableTensor,  # [..., R_query, D]
        related_context_tables: RelatedTables | None = None,
        related_query_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> TableTensor:  # Recipe-defined output shape.
        r"""The in-context learning forward pass.

        Args:
            x_context: The feature tensor of in-context examples with shape
                ``[..., R_context, D]`` with ``R_context`` rows and ``D``
                columns.
            y_context: The targets of in-context examples with shape
                ``[..., R_context, Y]``, where ``Y`` is the number of target
                columns. Models without multi-target support require ``Y=1``.
            x_query: The feature tensor of query examples with shape
                ``[..., R_query, D]`` with ``R_query`` rows and ``D`` columns.
            related_context_tables: Related context for in-context examples.
            related_query_tables: Related context for query examples.
            recipe: The custom recipe for pre- and post-processing.
            num_estimators: The number of estimators ``E`` for ensembling.
                If ``None``, the leading dimension of higher-rank inputs is
                used as the estimator dimension, allowing input data to be
                customized per estimator (*e.g.*, different in-context examples
                per estimator).
            estimator_batch_size: Maximum number of consecutive estimators run
                through the model in one call. ``1`` (default) runs estimators
                one by one; ``None`` batches as many as possible. Estimators
                whose preprocessed tables differ in shape or target class
                set, or that come with related tables, run in separate
                calls. Device memory grows with the batch size.
            callbacks: Callbacks applied in sequence to this model call.
            generator: Pseudorandom number generator used for sampling during
                pre-processing and model execution.
            kwargs: Additional keyword arguments passed to the model.

        Returns:
            The processed prediction after applying ``recipe.output`` to the
            stacked estimator outputs with shape ``[E, ..., R_query, *]``.
        """
        callbacks = () if callbacks is None else callbacks
        inputs = [x_context, y_context, x_query]
        for tables in (related_context_tables, related_query_tables):
            if tables is not None:
                inputs.extend(tables.tables.values())
        input_requires_grad = any(
            any(
                group.numerical.requires_grad for group in value._iter_groups()
            )
            if isinstance(value, EnsembleTable)
            else value.numerical.requires_grad
            if isinstance(value, TableTensor)
            else value.requires_grad
            for value in inputs
        )
        requires_grad = self.training or input_requires_grad
        requires_grad |= any(callback.requires_grad for callback in callbacks)

        context_only_columns = None
        if (
            self.supports_context_only_columns
            and isinstance(x_context, TableTensor)
            and isinstance(x_query, TableTensor)
        ):
            query_columns = x_query.column_names
            context_only_columns = tuple(
                column
                for columns in x_context.columns.values()
                for column in columns
                if column not in query_columns
            )

        if (related_context_tables is None) != (related_query_tables is None):
            raise ValueError(
                "Expected 'related_context_tables' and 'related_query_tables' "
                "to be provided together"
            )

        if related_query_tables is not None:
            assert related_context_tables is not None
            related_query_tables = related_query_tables.select_tables(
                tables=related_context_tables.tables
            )

        recipe_execution = RecipeExecution(
            self.default_recipe() if recipe is None else copy.deepcopy(recipe)
        )
        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode(
                "grad"
                if input_requires_grad
                else "no_grad"
                if requires_grad
                else "inference"
            ),
        ):
            contexts = recipe_execution.fit_transform(
                x=x_context,
                y=y_context,
                related_tables=related_context_tables,
                num_members=num_estimators,
                context_only_columns=context_only_columns,
                generator=generator,
            )
        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode(
                "grad"
                if input_requires_grad
                else "no_grad"
                if requires_grad
                else "inference"
            ),
        ):
            queries = recipe_execution.transform(
                x=x_query,
                related_tables=related_query_tables,
            )

        outs = self._forward_members(
            contexts=contexts,
            queries=queries,
            estimator_batch_size=estimator_batch_size,
            callbacks=callbacks,
            requires_grad=requires_grad,
            generator=generator,
            **kwargs,
        )

        # Regression: invert target before stacking estimator outputs.
        if contexts[0].y.numerical.size(-1) > 0:
            with (
                torch.amp.autocast(x_query.device.type, enabled=False),
                inference_mode("grad" if requires_grad else "inference"),
            ):
                outs = list(recipe_execution.inverse_transform_target(outs))

        with (
            torch.amp.autocast(x_query.device.type, enabled=False),
            inference_mode("grad" if requires_grad else "inference"),
        ):
            return recipe_execution.transform_output(outs)

    def fit(
        self,
        x: Tensor | TableTensor,  # [..., R, D]
        y: Tensor | TableTensor,  # [..., R, Y]
        related_tables: RelatedTables | None = None,
        *,
        recipe: Recipe | None = None,
        num_estimators: int | None = None,
        context_only_columns: Sequence[str] | None = None,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Fit and cache in-context examples.

        Repeated calls to :meth:`predict` can then reuse the same in-context
        examples while only providing new query examples.

        Args:
            x: The feature tensor of in-context examples with shape
                ``[..., R, D]`` with ``R`` rows and ``D`` columns.
            y: The targets of in-context examples with shape
                ``[..., R, Y]``, where ``Y`` is the number of target columns.
                Models without multi-target support require ``Y=1``.
            related_tables: Related context for in-context examples.
            recipe: The custom recipe for pre- and post-processing.
            num_estimators: The number of estimators ``E`` for ensembling.
                If ``None``, the leading dimension of higher-rank inputs is
                used as the estimator dimension, allowing input data to be
                customized per estimator (*e.g.*, different in-context examples
                per estimator).
            context_only_columns: Feature column names available only in
                context and omitted from prediction inputs.
            estimator_batch_size: Maximum number of consecutive estimators run
                through the model in one call. ``1`` (default) runs estimators
                one by one; ``None`` batches as many as possible. Estimators
                whose preprocessed tables differ in shape or target class
                set, or that come with related tables, run in separate
                calls. Device memory grows with the batch size. Estimators
                fitted together are predicted together.
            callbacks: Callbacks applied in sequence to this model call.
            generator: Pseudorandom number generator used for sampling during
                pre-processing and model execution.
            kwargs: Additional keyword arguments passed to the model.
        """
        if context_only_columns and not self.supports_context_only_columns:
            raise ValueError(
                f"{self.__class__.__name__!r} does not support context-only "
                "columns"
            )

        callbacks = () if callbacks is None else callbacks
        kv_cache_dtype = kwargs.pop("kv_cache_dtype", None)
        # tabldm: ``offload_cache=False`` keeps the key/value cache on the device even with several
        # estimators, for when the host memory is the scarce one.
        offload_cache_override = kwargs.pop("offload_cache", None)

        self.clear()

        recipe_execution = RecipeExecution(
            self.default_recipe() if recipe is None else copy.deepcopy(recipe)
        )
        with (
            torch.amp.autocast(x.device.type, enabled=False),
            inference_mode("no_grad"),
        ):
            contexts = recipe_execution.fit_transform(
                x=x,
                y=y,
                related_tables=related_tables,
                num_members=num_estimators,
                context_only_columns=context_only_columns,
                generator=generator,
            )

        contexts = [
            self._prepare_context(context, callbacks) for context in contexts
        ]
        # Integrated GPUs share system memory with the CPU.
        offload_cache = (
            x.is_cuda
            and len(contexts) > 1
            and not torch.cuda.get_device_properties(x.device).is_integrated
            and offload_cache_override is not False
        )
        if offload_cache:
            set_pinned_max_round_threshold(mb=1)

        class_values = _class_values(contexts, estimator_batch_size)
        batches = _batch_slices(
            contexts=contexts,
            queries=None,
            class_values=class_values,
            estimator_batch_size=estimator_batch_size,
        )
        cache = Cache(
            recipe_execution=recipe_execution,
            kwargs=kwargs,
            num_batches=len(batches),
        )
        for i, batch in enumerate(batches):
            with inference_mode("no_grad"):
                context = _stack_context(contexts[batch])
                categorical_mask = _categorical_mask(contexts[batch])
                batch_cache = Cache(
                    x_schemas=tuple(
                        context.x.schema for context in contexts[batch]
                    ),
                    y_schema=context.y.schema,
                    related_tables_schema=context.related_tables.schema
                    if context.related_tables is not None
                    else None,
                    classes=(
                        context.y.categorical.categories[0]
                        if context.y.categorical.size(-1) > 0
                        else None
                    ),
                    class_values=class_values[batch],
                    categorical_mask=categorical_mask,
                    kv_cache_dtype=kv_cache_dtype,
                )
                self._forward(
                    x_context=context.x,
                    y_context=context.y,
                    x_query=None,
                    x_context_only=context.x_context_only,
                    related_context_tables=context.related_tables,
                    related_query_tables=None,
                    cache=batch_cache,
                    generator=generator,
                    categorical_mask=categorical_mask,
                    **kwargs,
                )

            if offload_cache:
                # Keep class labels on GPU for compiled prediction.
                classes = batch_cache.pop("classes")
                try:  # Copy to pinned CPU memory:
                    batch_cache = batch_cache._apply_tensor(
                        lambda tensor: torch.ops.aten._to_copy.default(
                            tensor,
                            device="cpu",
                            pin_memory=True,
                            non_blocking=True,  # Required for `pin_memory`.
                        )
                    )
                finally:
                    batch_cache["classes"] = classes
                    torch.cuda.current_stream(x.device).synchronize()

            cache[i] = batch_cache

        self._cache = cache.freeze()

        # Prepare the stream before compiled predict to avoid recompilation.
        if x.is_cuda and x.device not in self._transfer_streams:
            self._transfer_streams[x.device] = torch.cuda.Stream(x.device)

    def predict(
        self,
        x: Tensor | TableTensor,  # [..., R, D]
        related_tables: RelatedTables | None = None,
        *,
        callbacks: Sequence[Callback] | None = None,
    ) -> TableTensor:  # Recipe-defined output shape.
        r"""Predict unseen query examples.

        .. note::

            This method requires a prior call to :meth:`fit`.

        Args:
            x: The feature tensor of query examples with shape
                ``[..., R, D]`` with ``R`` rows and ``D`` columns.
            related_tables: Related context for query examples.
            callbacks: Callbacks applied in sequence to this model call.

        Returns:
            The processed prediction after applying ``recipe.output`` to the
            stacked estimator outputs with shape ``[E, ..., R, *]``.
        """
        if self.training:
            raise RuntimeError(
                f"{self.__class__.__name__!r}.predict() does not support "
                "gradient-based training through a fitted context cache. "
                "To fix, call `model.eval()`."
            )

        callbacks = () if callbacks is None else callbacks
        inputs = [x]
        if related_tables is not None:
            inputs.extend(related_tables.tables.values())
        input_requires_grad = any(
            any(
                group.numerical.requires_grad for group in value._iter_groups()
            )
            if isinstance(value, EnsembleTable)
            else value.numerical.requires_grad
            if isinstance(value, TableTensor)
            else value.requires_grad
            for value in inputs
        )
        requires_grad = input_requires_grad or any(
            callback.requires_grad for callback in callbacks
        )

        if self._cache is None:
            raise RuntimeError(
                f"{self.__class__.__name__!r} not yet fitted. Make sure to "
                f"call '{self.__class__.__name__}.fit()' before."
            )

        if related_tables is not None:
            if cast(Cache, self._cache[0])["related_tables_schema"] is None:
                raise ValueError(
                    "Expected related tables to be provided together"
                )
            related_tables = related_tables.select_tables(
                tables=cast(
                    RelatedTablesSchema,
                    cast(Cache, self._cache[0])["related_tables_schema"],
                ).tables,
            )

        recipe_execution = cast(
            RecipeExecution,
            self._cache["recipe_execution"],
        )
        with self._prefetch(
            items=[
                cast(Cache, self._cache[i])
                for i in range(cast(int, self._cache["num_batches"]))
            ],
            device=x.device,
        ) as caches:
            with (
                torch.amp.autocast(x.device.type, enabled=False),
                inference_mode(
                    "grad"
                    if input_requires_grad
                    else "no_grad"
                    if requires_grad
                    else "inference"
                ),
            ):
                queries = recipe_execution.transform(x, related_tables)

            outs: list[TableTensor] = []
            start = 0
            for cache in caches:
                x_schemas = cast(tuple[TableSchema, ...], cache["x_schemas"])
                batch_queries = [
                    self._prepare_query(
                        query=query,
                        x_schema=x_schema,
                        related_tables_schema=cast(
                            "RelatedTablesSchema | None",
                            cache["related_tables_schema"],
                        ),
                        callbacks=callbacks,
                    )
                    for query, x_schema in zip(
                        queries[start : start + len(x_schemas)],
                        x_schemas,
                        strict=True,
                    )
                ]
                start += len(x_schemas)

                outs += self._forward_batch(
                    contexts=None,
                    queries=batch_queries,
                    cache=cache,
                    categorical_mask=cast(Tensor, cache["categorical_mask"]),
                    class_values=cast(
                        "Sequence[tuple[Any, ...] | None] | None",
                        cache["class_values"],
                    ),
                    callbacks=callbacks,
                    requires_grad=requires_grad,
                    generator=None,
                    **cast(dict[str, Any], self._cache["kwargs"]),
                )

        # Regression: invert target before stacking estimator outputs.
        if cast(Cache, self._cache[0])["classes"] is None:
            with (
                torch.amp.autocast(x.device.type, enabled=False),
                inference_mode("grad" if requires_grad else "inference"),
            ):
                outs = list(recipe_execution.inverse_transform_target(outs))

        with (
            torch.amp.autocast(x.device.type, enabled=False),
            inference_mode("grad" if requires_grad else "inference"),
        ):
            return recipe_execution.transform_output(outs)

    def _compile_predict(self, **kwargs: Any) -> Callable[..., TableTensor]:
        r"""Compile :meth:`predict` using :func:`torch.compile`.

        Args:
            kwargs: Keyword arguments passed to
                ``compile_predict``.

        Returns:
            The compiled function, which is called like :meth:`predict`.
            :meth:`predict` itself is not compiled.
        """
        return compile_predict(self, **kwargs)

    def _default_dynamic_dims(self) -> tuple[int, ...]:
        r"""Return the default dynamic dimensions of a compiled query."""
        return ()

    def _dynamic_compile_patches(self) -> list[ContextDecorator]:
        r"""Return the compiler settings for dynamic dimensions."""
        return []

    # Abstract Methods ########################################################

    @abc.abstractmethod
    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, Y]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, *]
        r"""Run the model on preprocessed tables of one estimator batch.

        Tables carry shape ``[E, ..., R, D]`` when ``E > 1`` estimators run
        together and ``[..., R, D]`` otherwise. Column names and category
        vocabularies are those of the first estimator; per-estimator column
        and class order is not observable from the tables.

        Args:
            x_context: The feature tensor of in-context examples, or ``None``
                when replaying a cache.
            y_context: The targets of in-context examples, or ``None`` when
                replaying a cache.
            x_query: The feature tensor of query examples, or ``None`` when
                recording a cache.
            x_context_only: Features available only in context, or ``None``
                when absent or replaying a cache.
            related_context_tables: Related context for in-context examples.
            related_query_tables: Related context for query examples.
            cache: The cache to record into or replay from, or ``None``.
                Recorded tensors are replayed with queries of the same
                estimator batch.
            generator: Pseudorandom number generator for model execution.
            categorical_mask: Boolean ``[C]`` or ``[E, 1, ..., C]`` tensor
                broadcastable to ``x.numerical.size()[:-2] + (C,)`` marking
                numerical feature columns that were categorical before
                preprocessing. Passed on recording, replaying and uncached
                calls alike.
            kwargs: Additional keyword arguments passed by the caller.

        Returns:
            Predictions of shape ``[..., R_query, *]``. Classification outputs
            hold exactly one column per class in the order of
            ``y_context.categorical.categories[0]`` (``cache["classes"]`` on
            replay), each named by its class value; :class:`ICLModel` relabels
            them per estimator when stacked.
        """

    # Helpers #################################################################

    def _forward_members(
        self,
        contexts: Sequence[MemberContext],
        queries: Sequence[MemberQuery],
        *,
        estimator_batch_size: int | None = 1,
        callbacks: Sequence[Callback] | None = None,
        requires_grad: bool = False,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> list[TableTensor]:
        r"""Run recipe-transformed members that live on the model device.

        Returns one output per member before target inversion and
        ``recipe.output``.
        """
        callbacks = () if callbacks is None else callbacks
        requires_grad |= self.training
        requires_grad |= any(callback.requires_grad for callback in callbacks)

        if estimator_batch_size == 1 and len(contexts) > 1:
            outs: list[TableTensor] = []
            for context, query in zip(contexts, queries, strict=True):
                outs.extend(
                    self._forward_members(
                        contexts=(context,),
                        queries=(query,),
                        estimator_batch_size=1,
                        callbacks=callbacks,
                        requires_grad=requires_grad,
                        generator=generator,
                        **kwargs,
                    )
                )
            return outs

        contexts = [
            self._prepare_context(context, callbacks) for context in contexts
        ]
        queries = [
            self._prepare_query(
                query=query,
                x_schema=context.x.schema,
                related_tables_schema=context.related_tables.schema
                if context.related_tables is not None
                else None,
                callbacks=callbacks,
            )
            for context, query in zip(contexts, queries, strict=True)
        ]
        class_values = _class_values(contexts, estimator_batch_size)
        outs: list[TableTensor] = []
        for batch in _batch_slices(
            contexts=contexts,
            queries=queries,
            class_values=class_values,
            estimator_batch_size=estimator_batch_size,
        ):
            outs += self._forward_batch(
                contexts=contexts[batch],
                queries=queries[batch],
                cache=None,
                categorical_mask=None,
                class_values=class_values[batch],
                callbacks=callbacks,
                requires_grad=requires_grad,
                generator=generator,
                **kwargs,
            )
        return outs

    def _prepare_context(
        self,
        context: MemberContext,
        callbacks: Sequence[Callback],
    ) -> MemberContext:
        for callback in callbacks:
            context = MemberContext(
                *callback.on_context_preprocessing_end(
                    model=self,
                    x=context.x,
                    y=context.y,
                    x_context_only=context.x_context_only,
                    related_tables=context.related_tables,
                ),
                input_stypes=context.input_stypes,
            )
        self._validate_context(
            x=context.x,
            y=context.y,
            x_context_only=context.x_context_only,
            related_tables=context.related_tables,
        )
        return context

    def _prepare_query(
        self,
        query: MemberQuery,
        x_schema: TableSchema,
        related_tables_schema: RelatedTablesSchema | None,
        callbacks: Sequence[Callback],
    ) -> MemberQuery:
        for callback in callbacks:
            query = MemberQuery(
                *callback.on_query_preprocessing_end(self, *query)
            )
        self._validate_query(
            x_context=x_schema,
            x_query=query.x,
            related_context_tables=related_tables_schema,
            related_query_tables=query.related_tables,
        )
        return query

    def _forward_batch(
        self,
        contexts: Sequence[MemberContext] | None,
        queries: Sequence[MemberQuery],
        *,
        cache: Cache | None,
        categorical_mask: Tensor | None,
        class_values: Sequence[tuple[Any, ...] | None] | None,
        callbacks: Sequence[Callback],
        requires_grad: bool,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> list[TableTensor]:
        # Stacking inside the autograd region keeps callback-captured leaves
        # attached to the graph.
        with inference_mode("grad" if requires_grad else "inference"):
            context = None if contexts is None else _stack_context(contexts)
            if categorical_mask is None:
                assert contexts is not None
                categorical_mask = _categorical_mask(contexts)
            query = _stack_query(queries)
            out = self._forward(
                x_context=None if context is None else context.x,
                y_context=None if context is None else context.y,
                x_query=query.x,
                x_context_only=None
                if context is None
                else context.x_context_only,
                related_context_tables=(
                    None if context is None else context.related_tables
                ),
                related_query_tables=query.related_tables,
                cache=cache,
                generator=generator,
                categorical_mask=categorical_mask,
                **kwargs,
            )
            outs = _unstack(out, class_values, len(queries))
            for i in range(len(outs)):
                for callback in callbacks:
                    outs[i] = callback.on_model_forward_end(self, outs[i])
        return [cast(TableTensor, out.to(query.x.dtype)) for out in outs]

    def _validate_context(
        self,
        x: TableTensor,
        y: TableTensor,
        x_context_only: TableTensor | None,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> None:

        if not self.supports_multi_target and y.size(-1) != 1:
            raise ValueError(
                f"Expected target to have exactly one column "
                f"(got {y.size(-1)})"
            )
        if x.size()[:-1] != y.size()[:-1]:
            raise ValueError(
                f"Expected features and targets to have matching row "
                f"dimensions (got {tuple(x.size()[:-1])} and "
                f"{tuple(y.size()[:-1])})"
            )
        self._validate_feature_stype(x)

        if x_context_only is not None:
            if x_context_only.size()[:-1] != y.size()[:-1]:
                raise ValueError(
                    f"Expected context-only features and targets to have "
                    f"matching row dimensions "
                    f"(got {tuple(x_context_only.size()[:-1])} and "
                    f"{tuple(y.size()[:-1])})"
                )
            self._validate_feature_stype(x_context_only)

        invalid = y.active_stypes - self.supported_target_stypes
        if len(invalid) > 0:
            stypes = ", ".join(f"{str(stype)!r}" for stype in invalid)
            raise ValueError(
                f"{self.__class__.__name__!r} received unsupported target "
                f"stypes {stypes}"
            )
        invalid = y.active_stypes - {task.stype for task in self.tasks}
        if len(invalid) > 0:
            tasks = ", ".join(
                f"{str(Task.from_stype(stype))!r}" for stype in invalid
            )
            raise ValueError(
                f"{self.__class__.__name__!r} is not initialized for tasks "
                f"{tasks}"
            )

        if related_tables is not None:
            if not self.supports_related_tables:
                raise ValueError(
                    f"{self.__class__.__name__!r} does not support related "
                    f"tables"
                )
            for table in related_tables.tables.values():
                self._validate_feature_stype(table)

    def _validate_query(
        self,
        x_context: TableSchema,
        x_query: TableTensor,
        related_context_tables: RelatedTablesSchema | None,
        related_query_tables: RelatedTables[TableTensor] | None,
    ) -> None:

        if x_context.columns != x_query.columns:
            raise ValueError(
                "Expected context and query features to share the same schema"
            )

        if (related_context_tables is None) != (related_query_tables is None):
            raise ValueError("Expected related tables to be provided together")

        if related_context_tables is not None:
            assert related_query_tables is not None
            if not related_query_tables.schema.is_subset_of(
                related_context_tables
            ):
                raise ValueError(
                    "Expected related context and query tables to share the "
                    "same schema"
                )


def _stack(tables: Sequence[TableTensor]) -> TableTensor:
    ref = tables[0]
    if len(tables) == 1:
        return ref
    # torch.stack aligns columns by name, which would undo per-estimator column
    # shuffles; renaming to the first member's names stacks blocks by position.
    columns = cast(Mapping[StypeLike, Sequence[str]], ref.columns)
    renamed: list[Tensor] = [
        ref,
        *(
            table.__class__(columns=columns, **dict(TableTensor.items(table)))
            for table in tables[1:]
        ),
    ]
    return cast(TableTensor, torch.stack(renamed))


def _stack_context(members: Sequence[MemberContext]) -> MemberContext:
    if len(members) == 1:
        return members[0]
    return MemberContext(
        x=_stack([member.x for member in members]),
        y=_stack([member.y for member in members]),
        x_context_only=None
        if members[0].x_context_only is None
        else _stack(
            [cast(TableTensor, member.x_context_only) for member in members]
        ),
        related_tables=None,
        input_stypes=members[0].input_stypes,
    )


def _stack_query(members: Sequence[MemberQuery]) -> MemberQuery:
    if len(members) == 1:
        return members[0]
    return MemberQuery(
        x=_stack([member.x for member in members]), related_tables=None
    )


def _batch_slices(
    contexts: Sequence[MemberContext],
    queries: Sequence[MemberQuery] | None,
    class_values: Sequence[tuple[Any, ...] | None],
    estimator_batch_size: int | None,
) -> list[slice]:
    # Consecutive estimators that can go through one `_forward` together,
    # split when shapes/dtypes or the target class set change, or the
    # batch is full.
    related = any(context.related_tables is not None for context in contexts)
    if queries is not None:
        related = related or any(
            query.related_tables is not None for query in queries
        )
    if related:
        return [slice(i, i + 1) for i in range(len(contexts))]

    batches: list[slice] = []
    start = 0
    key: Hashable = None
    # Stack when table shapes/dtypes match and the target class set matches.
    for i, context in enumerate(contexts):
        query = None if queries is None else queries[i]
        tables = (
            [context.x, context.y]
            if query is None
            else [context.x, context.y, query.x]
        )
        if context.x_context_only is not None:
            tables.append(context.x_context_only)
        classes = class_values[i]
        member_key = (
            tuple(
                (
                    tuple(
                        (stype, block.size(), block.dtype)
                        for stype, block in TableTensor.items(table)
                    ),
                    tuple(c.numel() for c in table.categorical.categories),
                )
                for table in tables
            ),
            None if classes is None else frozenset(classes),
        )
        if i > start and (
            member_key != key
            or (
                estimator_batch_size is not None
                and i - start == estimator_batch_size
            )
        ):
            batches.append(slice(start, i))
            start = i
        key = member_key
    batches.append(slice(start, len(contexts)))
    return batches


def _categorical_mask(members: Sequence[MemberContext]) -> Tensor:
    x = members[0].x
    mask = torch.tensor(
        [
            [
                member.input_stypes.get(column) == Stype.categorical
                for column in member.x.numerical_columns
            ]
            for member in members
        ],
        dtype=torch.bool,
        device=x.device,
    )  # [E, C]
    if len(members) == 1:
        return mask[0]
    # Insert the member's batch dimensions so the mask broadcasts over them:
    return mask.view(len(members), *(1,) * (x.dim() - 2), -1)  # [E, 1, ..., C]


def _class_values(
    contexts: Sequence[MemberContext],
    estimator_batch_size: int | None,
) -> list[tuple[Any, ...] | None]:
    # Class labels per estimator, used to group and relabel stacked batches.
    # Unused when each estimator already has its own ``_forward``.
    if (
        estimator_batch_size == 1
        or contexts[0].related_tables is not None
        or contexts[0].y.categorical.size(-1) == 0
    ):
        return [None] * len(contexts)
    return [
        tuple(context.y.categorical.categories[0].tolist())
        for context in contexts
    ]


def _unstack(
    out: TableTensor,
    class_values: Sequence[tuple[Any, ...] | None] | None,
    num_members: int,
) -> list[TableTensor]:
    outs = (
        [out]
        if num_members == 1
        else list(cast(tuple[TableTensor, ...], out.unbind(0)))
    )
    if class_values is None or len(class_values) == 1:
        return outs
    first = class_values[0]
    if first is None:
        return outs
    # The model labels columns in the first member's class order; member `e`'s
    # column `j` holds class `class_values[e][j]`.
    labels = out.numerical_columns
    index = {value: i for i, value in enumerate(first)}
    stacked = cast(Sequence[tuple[Any, ...]], class_values)
    return [
        TableTensor(
            columns={Stype.numerical: [labels[index[v]] for v in classes]},
            numerical=member_out.numerical,
        )
        for member_out, classes in zip(outs, stacked, strict=True)
    ]
