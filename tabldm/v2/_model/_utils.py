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

"""Small shared helpers: py3.10 compat shims, constants, warn-once, memory and inference utilities."""


import contextlib
import os
import sys
import warnings
import torch
from collections.abc import Iterator
from enum import Enum
from typing import Final, Literal
from torch.fx.experimental.symbolic_shapes import statically_known_true


# ---- _compat ----

if sys.version_info >= (3, 11):
    from enum import StrEnum
    from typing import Self
else:
    from typing_extensions import Self

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)

        @staticmethod
        def _generate_next_value_(name, start, count, last_values):
            return name.lower()


# ---- _constants ----

NaT: Final[int] = -9223372036854775808  # torch.iinfo(torch.int64).min


# ---- _warnings ----

_warned_once: set[str] = set()


def warn_once(
    key: str,
    message: str,
    *,
    category: type[Warning] = RuntimeWarning,
    stacklevel: int = 2,
) -> None:
    r"""Issue a warning once per process.

    The warning is not issued from compiled code.
    """
    if torch.compiler.is_compiling():
        return

    if not torch.is_warn_always_enabled() and key in _warned_once:
        return

    if not torch.is_warn_always_enabled():
        message += (
            " This warning will be suppressed for the remainder of this "
            "process."
        )
        _warned_once.add(key)

    warnings.warn(message, category=category, stacklevel=stacklevel)


# ---- _memory ----

def _split_tensor(
    tensor: torch.Tensor, size: int, dim: int
) -> tuple[torch.Tensor, ...]:
    """Return one chunk when the dimension provably fits the split size."""
    if statically_known_true(tensor.size(dim) <= size):
        return (tensor,)
    return tensor.split(size, dim=dim)


def set_pinned_max_round_threshold(
    mb: int | None,
    force: bool = False,
) -> None:
    r"""Set the process-wide rounding threshold for pinned allocations.

    Args:
        mb: Threshold in MiB for power-of-two rounding of new pinned
            allocations. Requests above this threshold are not rounded up.
            ``None`` restores PyTorch's default threshold.
        force: Whether to replace an existing threshold.
    """
    if torch.__version__ < "2.14":
        return
    if mb is None:
        mb = (2**64 - 1) // 1024**2
    settings = torch._C._accelerator_getAllocatorSettings()
    if not force and "pinned_max_round_threshold_mb" in settings:
        return
    options = [
        option
        for option in settings.split(",")
        if option
        and option.split(":")[0].strip() != "pinned_max_round_threshold_mb"
    ]
    options.append(f"pinned_max_round_threshold_mb:{mb}")
    torch._C._accelerator_setAllocatorSettings(",".join(options))


def chunk_memory_limit(device: torch.device) -> int:
    r"""Bytes one chunk of a chunked operation may occupy on a CUDA device.

    The limit is the ``TABLDM_CHUNK_MEMORY_FRACTION`` (default ``0.05``) share of
    the device memory available to this process.
    """
    return int(
        torch.cuda.get_device_properties(device).total_memory
        * torch.cuda.get_per_process_memory_fraction(device)
        * float(os.getenv("TABLDM_CHUNK_MEMORY_FRACTION", "0.05"))
    )


def split_size(num_items: int, item_bytes: int, device: torch.device) -> int:
    r"""Split size of balanced chunks of items of ``item_bytes`` bytes each.

    On CUDA devices, chunks fit :func:`chunk_memory_limit`, unless a single
    item exceeds the limit. Autograd keeps the memory of every chunk, so one
    chunk holds all items elsewhere or while gradients are enabled. Compiled
    code also uses one chunk: a new number of chunks would force a recompile.
    """
    if (
        device.type != "cuda"
        or torch.is_grad_enabled()
        or torch.compiler.is_dynamo_compiling()
        or item_bytes == 0
    ):
        return max(num_items, 1)
    limit = max(chunk_memory_limit(device), 1)
    capacity = max(limit // item_bytes, 1)
    num_chunks = max(-(-num_items // capacity), 1)
    return max(-(-num_items // num_chunks), 1)


# ---- _inference ----

@contextlib.contextmanager
def inference_mode(
    mode: Literal["inference", "no_grad", "grad", "none"] = "inference",
) -> Iterator[None]:
    r"""Context manager to adjust PyTorch inference and autograd states.

    Args:
        mode: The desired mode. ``"inference"`` runs under
            :func:`torch.inference_mode` (falling back to :func:`torch.no_grad`
            inside compiled regions), ``"no_grad"`` runs under
            :func:`torch.no_grad`, ``"grad"`` runs under
            :func:`torch.enable_grad`, and ``"none"`` preserves the ambient
            PyTorch context.
    """
    if mode == "inference":
        # `torch.inference_mode` is not supported inside a compiled region:
        # https://github.com/pytorch/pytorch/issues/180823
        context = (
            torch.no_grad()
            if torch.compiler.is_compiling()
            else torch.inference_mode()
        )
    elif mode == "no_grad":
        context = torch.no_grad()
    elif mode == "grad":
        context = torch.enable_grad()
    else:
        assert mode == "none"
        context = contextlib.nullcontext()

    with context:
        yield
