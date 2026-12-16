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

"""Tensor mixin helpers and Arrow / cuDF conversion utilities shared by the tensor containers."""


from __future__ import annotations


import abc
import warnings
import pyarrow as pa
import torch
from collections.abc import Callable, Iterator
from typing import Any, TYPE_CHECKING
from torch import Tensor


from tabldm.v1_5._model._utils import Self


class DeviceMixin(abc.ABC):
    r"""Add :class:`torch.Tensor`-like device capabilities to an object."""

    def to(
        self,
        device: torch.device | str | None,
        *,
        non_blocking: bool = False,
    ) -> Self:
        r"""Perform device conversion.

        Args:
            non_blocking: If ``True``, attempt to perform the conversion
                asynchronously with respect to the host when possible.
        """
        return self._apply_tensor(
            lambda x: x.to(device, non_blocking=non_blocking)
        )

    def cpu(self) -> Self:
        r"""Copy data in CPU memory."""
        return self._apply_tensor(lambda x: x.cpu())

    def cuda(
        self,
        device: torch.device | str | int | None = None,
        *,
        non_blocking: bool = False,
    ) -> Self:
        r"""Copy data in CUDA memory.

        Args:
            non_blocking: If ``True`` and the source is in pinned memory, the
                copy will be asynchronous with respect to the host. Otherwise,
                the argument has no effect.
        """
        return self._apply_tensor(
            lambda x: x.cuda(device, non_blocking=non_blocking)
        )

    @property
    def device(self) -> torch.device:
        r"""The :class:`torch.device` where the data is."""
        devices = {tensor.device for tensor in self._tensors()}
        if len(devices) == 0:
            raise RuntimeError(
                f"Could not determine 'device' of empty "
                f"{self.__class__.__name__!r}"
            )
        if len(devices) > 1:
            raise RuntimeError(
                f"Expected tensors in {self.__class__.__name__!r} to be on "
                f"the same device (got {list(devices)})"
            )
        return next(iter(devices))

    @property
    def is_cpu(self) -> bool:
        r"""Whether the data is stored on the CPU."""
        devices = {tensor.device for tensor in self._tensors()}
        if len(devices) == 0:
            raise RuntimeError(
                f"Could not determine 'is_cpu' of empty "
                f"{self.__class__.__name__!r}"
            )
        return all(device.type == "cpu" for device in devices)

    @property
    def is_cuda(self) -> bool:
        r"""Whether the data is stored on the GPU."""
        devices = {tensor.device for tensor in self._tensors()}
        if len(devices) == 0:
            raise RuntimeError(
                f"Could not determine 'is_cuda' of empty "
                f"{self.__class__.__name__!r}"
            )
        return all(device.type == "cuda" for device in devices)

    def pin_memory(self) -> Self:
        r"""Copy data to pinned memory, if it is not already pinned."""
        return self._apply_tensor(lambda x: x.pin_memory())

    def is_pinned(self) -> bool:
        r"""Returns ``True`` if data resides in pinned memory."""
        tensors = tuple(tensor for tensor in self._tensors())
        if len(tensors) == 0:
            raise RuntimeError(
                f"Could not determine 'in_pinned' of empty "
                f"{self.__class__.__name__!r}"
            )
        return all(tensor.is_pinned() for tensor in tensors)

    @abc.abstractmethod
    def _tensors(self) -> Iterator[Tensor]:
        pass

    @abc.abstractmethod
    def _apply_tensor(self, fn: Callable[[Tensor], Tensor]) -> Self:
        pass


def _resolve_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if device.type == "mps" and device.index is None:
        return torch.device("mps", 0)
    return device


def _record_compiled_stream(tensor: Any, stream_index: int) -> None:
    """Keep each stored tensor's memory alive while the stream uses it."""
    tensor_names, _ = tensor.__tensor_flatten__()
    for tensor_name in tensor_names:
        stored_tensor = getattr(tensor, tensor_name)
        torch.ops.streams.record_stream.default(stored_tensor, stream_index)


# ---- arrow ----

ARROW_TORCH_DTYPES = {
    pa.bool_(): torch.bool,
    pa.uint8(): torch.uint8,
    pa.uint16(): torch.uint16,
    pa.uint32(): torch.uint32,
    pa.uint64(): torch.uint64,
    pa.int8(): torch.int8,
    pa.int16(): torch.int16,
    pa.int32(): torch.int32,
    pa.int64(): torch.int64,
    pa.float16(): torch.float16,
    pa.float32(): torch.float32,
    pa.float64(): torch.float64,
}
TORCH_ARROW_DTYPES = {value: key for key, value in ARROW_TORCH_DTYPES.items()}


def combine_arrow_chunks(array: pa.ChunkedArray) -> pa.Array:
    r"""Combine a :class:`pyarrow.ChunkedArray` into a single array.

    String and string-dictionary chunks are promoted to large-string storage
    before combining to prevent offset overflows.

    Args:
        array: The :class:`pyarrow.ChunkedArray`.
    """
    if array.num_chunks == 0:
        return array.combine_chunks()
    if array.num_chunks == 1:
        return array.chunk(0)

    if pa.types.is_string(array.type):
        array = array.cast(pa.large_string())
    elif pa.types.is_dictionary(array.type) and pa.types.is_string(
        array.type.value_type
    ):
        array = array.cast(
            pa.dictionary(
                array.type.index_type,
                pa.large_string(),
                ordered=array.type.ordered,
            )
        )

    return array.combine_chunks()


def arrow_as_tensor(
    array: pa.Array | pa.ChunkedArray,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Convert a :class:`pyarrow.Array` to a tensor.

    Args:
        array: The :class:`pyarrow.Array` or :class:`pyarrow.ChunkedArray`.
    """
    if isinstance(array, pa.ChunkedArray):
        array = combine_arrow_chunks(array)

    if pa.types.is_boolean(array.type) and array.null_count > 0:
        dtype = dtype or torch.get_default_dtype()
        if dtype.is_floating_point:
            array = array.cast(TORCH_ARROW_DTYPES[dtype])
        else:
            array = array.fill_null(False)

    values = array.to_numpy(zero_copy_only=False)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given NumPy array is not writable",
        )
        return torch.as_tensor(values, dtype=dtype, device=device)


def to_arrow(tensor: Tensor, valid_mask: Tensor | None = None) -> pa.Array:
    r"""Convert a tensor to a flat :class:`pyarrow.Array`.

    Args:
        valid_mask: Boolean mask indicating valid, non-null tensor elements.
    """
    tensor = tensor.detach().contiguous().view(-1).cpu()
    if valid_mask is not None:
        valid_mask = valid_mask.contiguous().view(-1).cpu()

    arrow_type = TORCH_ARROW_DTYPES.get(tensor.dtype)
    if arrow_type is None:
        raise TypeError(f"Unsupported data type '{tensor.dtype}'")

    if tensor.dtype == torch.bool:
        buffer = pa.array(tensor.numpy(), type=pa.bool_()).buffers()[1]
    else:
        buffer = pa.py_buffer(tensor.numpy())

    return pa.Array.from_buffers(
        type=arrow_type,
        length=tensor.numel(),
        buffers=[
            pa.array(valid_mask.numpy(), type=pa.bool_()).buffers()[1]
            if valid_mask is not None
            else None,
            buffer,
        ],
        null_count=-1 if valid_mask is not None else 0,
    )


# ---- cudf ----

if TYPE_CHECKING:
    import cudf


def to_cudf(tensor: Tensor, valid_mask: Tensor | None = None) -> cudf.Series:
    r"""Convert a CUDA tensor to a flat :class:`cudf.Series`.

    Args:
        tensor: The CUDA tensor.
        valid_mask: Boolean mask indicating valid, non-null tensor elements.
    """
    import cudf

    if not tensor.is_cuda:
        raise ValueError(
            f"Expected tensor to be on a CUDA device (got '{tensor.device}')"
        )

    tensor = tensor.detach().contiguous().view(-1)
    with torch.cuda.device(tensor.device):
        ser = cudf.Series(tensor, copy=False, nan_as_null=valid_mask is None)

    if valid_mask is None:
        return ser

    if valid_mask.device != tensor.device:
        raise ValueError(
            f"Expected 'valid_mask' to be on device '{tensor.device}' "
            f"(got '{valid_mask.device}')"
        )

    with torch.cuda.device(tensor.device):
        mask = to_cudf(valid_mask.contiguous().view(-1))._column.as_mask()
        if not isinstance(mask, tuple):
            mask = (mask,)

        return cudf.Series._from_column(ser._column.set_mask(*mask))
