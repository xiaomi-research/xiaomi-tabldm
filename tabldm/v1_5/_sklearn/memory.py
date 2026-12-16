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


"""Memory planning and OOM handling for the v1.5 estimators.

Does not import the network code, so it can be tested without it. The numbers here are estimates from
tensor shapes; they ignore allocator fragmentation, which is why a closed-loop retry
(:func:`run_with_oom_retry`) backs up the open-loop plan.

Where the memory goes (``fit``, per ensemble member): the cell-embedding buffer
``[rows, readout + cols, cell_channels]`` is allocated whole, so it dominates. At 200k rows x
500 columns and 256 channels that is about 103 GB in float32 and 52 GB in bf16.
``predict`` replays a cache and only embeds ``batch_size`` query rows, so it stays small. The
cache has two parts: one key/value block per row through the ICL layers, and one per column and
embedding layer through the row embedding. The second is smaller but does not shrink when rows
are cut, so it is a floor on the host budget.
"""

from __future__ import annotations

import contextlib
import gc
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

#: Share of the free device memory the plan may use.
GPU_BUDGET_FRACTION = 0.85
#: Share of the available host memory the key/value cache may use.
HOST_BUDGET_FRACTION = 0.8
#: Headroom over the buffer for chunked temporaries and fragmentation.
BUFFER_SLACK = 1.25


class TabLDMOutOfMemoryError(RuntimeError):
    """Raised when the lowest setting the memory policy may reach still runs out of memory."""


@dataclass(frozen=True)
class ModelDims:
    """The shape parameters of the checkpoint that decide its memory use."""

    cell_channels: int = 256
    readout_tokens: int = 4
    icl_channels: int = 1024
    icl_layers: int = 24
    icl_heads: int = 16
    icl_kv_heads: Optional[int] = 2  # None: the cache keeps every head
    embed_layers: int = 4
    embed_heads: int = 4
    inducing_points: int = 128

    @classmethod
    def from_config(cls, config: dict) -> "ModelDims":
        defaults = cls()
        return cls(
            cell_channels=int(config.get("cell_channels", defaults.cell_channels)),
            readout_tokens=int(config.get("num_readout_tokens", defaults.readout_tokens)),
            icl_channels=int(config.get("icl_channels", defaults.icl_channels)),
            icl_layers=int(config.get("num_icl_layers", defaults.icl_layers)),
            icl_heads=int(config.get("num_icl_heads", defaults.icl_heads)),
            icl_kv_heads=config.get("num_icl_key_value_heads_for_query", defaults.icl_kv_heads),
            embed_layers=int(config.get("num_embedding_layers", defaults.embed_layers)),
            embed_heads=int(config.get("num_embedding_heads", defaults.embed_heads)),
            inducing_points=int(config.get("num_inducing_points", defaults.inducing_points)),
        )


# ---- device and host budgets ----
def gpu_free_bytes(device) -> Optional[int]:
    """Free device memory in bytes, or ``None`` off CUDA."""
    import torch

    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return int(free)


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path) as handle:
            text = handle.read().strip()
        return None if text == "max" else int(text)
    except (OSError, ValueError):
        return None


#: ``(limit file, usage file, stat file, stat key of the reclaimable page cache)`` per cgroup version.
_CGROUPS = (
    ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
    (
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.stat",
        "total_inactive_file",
    ),
)


def _read_stat(path: str, key: str) -> int:
    """One ``key value`` line of a cgroup ``memory.stat``; 0 when missing."""
    try:
        with open(path) as handle:
            for line in handle:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def host_available_bytes() -> Optional[int]:
    """Host memory available to this process, honouring a cgroup limit. ``None`` if unknown.

    The cgroup usage counter includes the page cache, which the kernel gives back on demand
    (dataset and checkpoint reads, written results). That share, the ``inactive_file`` bytes of
    ``memory.stat``, is not counted as used: otherwise a long-lived process sees its budget
    shrink with every file it reads.
    """
    available = None
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError):
        pass
    for limit_path, used_path, stat_path, cache_key in _CGROUPS:
        limit, used = _read_int(limit_path), _read_int(used_path)
        if limit is not None and used is not None and limit < 1 << 60:
            room = min(max(limit - used + _read_stat(stat_path, cache_key), 0), limit)
            available = room if available is None else min(available, room)
            break
    return available


# ---- precision ----
def resolve_amp_dtype(amp_dtype: Optional[str], device):
    """``torch.dtype`` for autocast, or ``None`` for plain float32.

    ``"auto"`` (the estimator default) is bfloat16 on a CUDA device that supports it and
    float32 otherwise. float16 is never chosen automatically: it can overflow in attention.
    """
    import torch

    names = {
        None: None, "float32": None, "fp32": None,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float16": torch.float16, "fp16": torch.float16,
    }
    if amp_dtype == "auto":
        if getattr(device, "type", None) == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if amp_dtype not in names:
        raise ValueError(f"Unknown amp_dtype {amp_dtype!r}. Use 'auto', None, 'bfloat16' or 'float16'.")
    return names[amp_dtype]


def element_bytes(dtype) -> int:
    import torch

    return 4 if dtype is None else torch.empty((), dtype=dtype).element_size()


# ---- estimation ----
def estimate_fit(
    n_rows: int,
    n_cols: int,
    dims: ModelDims,
    *,
    elem_bytes: int,
    n_members: int,
    estimator_batch_size: int = 1,
    kv_elem_bytes: Optional[int] = None,
    cache_on_device: bool = False,
) -> dict:
    """Estimated peak device bytes and host bytes of ``fit``, with the parts listed.

    ``cache_on_device`` keeps every member's key/value cache on the device instead of the pinned
    host memory.
    """
    kv_elem_bytes = elem_bytes if kv_elem_bytes is None else kv_elem_bytes
    batch = max(1, min(int(estimator_batch_size or n_members), n_members))
    cells = n_rows * n_cols
    buffer = batch * n_rows * (dims.readout_tokens + n_cols) * dims.cell_channels * elem_bytes
    raw = cells * 4  # the context table on the device
    members = n_members * cells * 4  # preprocessed float32 context of every member
    transient = 2 * cells * 8  # the recipe casts to float64
    head_dim = dims.icl_channels // max(dims.icl_heads, 1)
    kv_heads = dims.icl_heads if dims.icl_kv_heads is None else int(dims.icl_kv_heads)
    embed_head_dim = dims.cell_channels // max(dims.embed_heads, 1)
    # The ICL cache holds one token per row; the row embedding holds one inducing-point block per
    # column and layer, so that part does not shrink when rows are cut.
    row_cache = n_rows * dims.icl_layers * kv_heads * head_dim * 2 * kv_elem_bytes
    column_cache = (
        n_cols * dims.embed_layers * dims.inducing_points
        * dims.embed_heads * embed_head_dim * 2 * kv_elem_bytes
    )
    cache_per_member = row_cache + column_cache
    # With several members the cache moves to pinned host memory; with one it stays on the device.
    if n_members > 1 and not cache_on_device:
        host, device_cache = n_members * cache_per_member, 0
    else:
        host, device_cache = 0, n_members * cache_per_member
    gpu = int(buffer * BUFFER_SLACK) + raw + members + transient + device_cache
    return {
        "gpu_bytes": gpu,
        "host_bytes": host,
        "buffer_bytes": buffer,
        "cache_bytes_per_member": cache_per_member,
    }


def plan_context(
    n_rows: int,
    n_cols: int,
    dims: ModelDims,
    *,
    elem_bytes: int,
    n_members: int,
    estimator_batch_size: int,
    gpu_budget: Optional[int],
    host_budget: Optional[int],
    min_rows: int,
    min_cols: int = 32,
    kv_elem_bytes: Optional[int] = None,
    cache_on_device: bool = False,
) -> tuple[int, int]:
    """Largest ``(rows, cols)`` not above the input that fits the budgets.

    Rows come down first, because the model was pretrained on at most 60k rows; columns come
    down only when ``min_rows`` still does not fit. Returns ``(min_rows, min_cols)`` if nothing
    fits, so the caller decides whether to try anyway.
    """

    def fits(rows: int, cols: int) -> bool:
        est = estimate_fit(
            rows, cols, dims, elem_bytes=elem_bytes, n_members=n_members,
            estimator_batch_size=estimator_batch_size, kv_elem_bytes=kv_elem_bytes,
            cache_on_device=cache_on_device,
        )
        return (gpu_budget is None or est["gpu_bytes"] <= gpu_budget) and (
            host_budget is None or est["host_bytes"] <= host_budget
        )

    floor_rows = min(n_rows, max(1, min_rows))
    if fits(n_rows, n_cols):
        return n_rows, n_cols
    cols = n_cols
    while True:
        if fits(floor_rows, cols):
            lo, hi = floor_rows, n_rows  # lo fits, hi does not
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if fits(mid, cols) else (lo, mid)
            return lo, cols
        if cols <= min(min_cols, n_cols):
            return floor_rows, cols
        cols = max(min(min_cols, n_cols), int(cols * 0.75))


# ---- context subsampling ----
def stratified_subsample(y: np.ndarray, n_keep: int, *, classification: bool, seed: int) -> np.ndarray:
    """Sorted row indices, ``n_keep`` of them, keeping the label distribution.

    Classification keeps at least ``n_keep // (4 * classes)`` rows of every class (all of it
    for a rarer class). Regression stratifies on 20 target quantile bins.
    """
    n = len(y)
    if n_keep >= n:
        return np.arange(n)
    if classification:
        _, labels = np.unique(y, return_inverse=True)
    else:
        edges = np.quantile(y, np.linspace(0, 1, 21)[1:-1])
        labels = np.searchsorted(np.unique(edges), y)
    counts = np.bincount(labels)
    k = len(counts)
    floor = np.minimum(counts, max(1, n_keep // (4 * k)))
    if floor.sum() > n_keep:  # more classes than rows to give: one row each, largest classes first
        floor = np.zeros(k, dtype=np.int64)
        floor[np.argsort(-counts)[:n_keep]] = 1
    spare = counts - floor
    remaining = n_keep - int(floor.sum())
    share = remaining * spare / max(int(spare.sum()), 1)
    quota = floor + np.floor(share).astype(np.int64)
    leftover = n_keep - int(quota.sum())
    order = np.argsort(-(share - np.floor(share)))
    for cls in order:
        if leftover <= 0:
            break
        if quota[cls] < counts[cls]:
            quota[cls] += 1
            leftover -= 1
    rng = np.random.RandomState(seed)
    keep = [rng.permutation(np.flatnonzero(labels == c))[: quota[c]] for c in range(k)]
    return np.sort(np.concatenate(keep))


# ---- process-level settings ----
def configure_allocator() -> None:
    """Ask the CUDA allocator for expandable segments, if nothing chose otherwise.

    Only effective before the first CUDA allocation. Never overrides the user's setting.
    """
    import torch

    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ or "PYTORCH_ALLOC_CONF" in os.environ:
        return
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


@contextlib.contextmanager
def chunk_fraction(fraction: Optional[float]):
    """Set the model's ``TABLDM_CHUNK_MEMORY_FRACTION`` for the duration of the block."""
    if fraction is None:
        yield
        return
    previous = os.environ.get("TABLDM_CHUNK_MEMORY_FRACTION")
    os.environ["TABLDM_CHUNK_MEMORY_FRACTION"] = repr(float(fraction))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TABLDM_CHUNK_MEMORY_FRACTION", None)
        else:
            os.environ["TABLDM_CHUNK_MEMORY_FRACTION"] = previous


def release_memory() -> None:
    """Collect garbage and return the cached device and pinned host blocks.

    Freed pinned blocks stay in torch's host allocator for reuse and still count toward the
    cgroup usage, so they would look like memory the next ``fit`` cannot have.
    """
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        empty_host_cache = getattr(torch._C, "_host_emptyCache", None)  # not in every torch build
        if empty_host_cache is not None:
            try:
                empty_host_cache()
            except Exception:  # noqa: BLE001 - a missing optimisation, never a failure
                pass


def is_oom(error: BaseException) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError)


def run_with_oom_retry(
    run: Callable[[], object],
    degrade: Callable[[int], Optional[str]],
    *,
    max_retries: int,
    cleanup: Callable[[], None] = release_memory,
    what: str = "fit",
):
    """Call ``run()``; on a CUDA OOM lower the setting with ``degrade`` and call it again.

    ``degrade(attempt)`` changes the state ``run`` reads and returns a short name of the step,
    or ``None`` when no step is left. The retry happens after the ``except`` block has exited,
    so the exception's traceback no longer holds tensors when ``cleanup`` runs. Raises
    :class:`TabLDMOutOfMemoryError` when the retries or the steps run out.
    """
    attempt = 0
    while True:
        oom = False
        message = ""
        try:
            return run()
        except BaseException as error:  # noqa: BLE001 - re-raised unless it is a CUDA OOM
            if not is_oom(error):
                raise
            oom, message = True, str(error).splitlines()[0] if str(error) else "out of memory"
        assert oom
        cleanup()
        step = degrade(attempt) if attempt < max_retries else None
        if step is None:
            raise TabLDMOutOfMemoryError(
                f"{what} ran out of device memory after {attempt} retr{'y' if attempt == 1 else 'ies'}: "
                f"{message}. Lower n_estimators, max_context_rows or feature_cap, pass "
                "amp_dtype='bfloat16', or use a device with more memory."
            ) from None
        attempt += 1
