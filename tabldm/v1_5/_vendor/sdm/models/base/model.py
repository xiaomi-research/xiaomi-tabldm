# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Iterator, Sequence
from functools import partial
from typing import ClassVar, Generic, TypeVar
from tabldm.v1_5._vendor.sdm._compat import Self

import torch
from torch import Tensor

from tabldm.v1_5._vendor.sdm import Recipe, Stype, TableTensor
from tabldm.v1_5._vendor.sdm._warnings import warn_once
from tabldm.v1_5._vendor.sdm.cache import Cache
from tabldm.v1_5._vendor.sdm.tensor.mixin import DeviceMixin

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
