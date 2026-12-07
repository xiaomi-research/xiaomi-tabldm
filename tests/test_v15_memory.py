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
"""Tests for the v1.5 memory planning and OOM handling.

No ``sdm``, GPU or checkpoint needed: the model is replaced by a fake that raises
``torch.cuda.OutOfMemoryError`` on demand.
"""
from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pytest
import torch

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402
from tabldm.v1_5 import memory as mem  # noqa: E402

DIMS = mem.ModelDims()  # the large model


def _oom():
    return torch.cuda.OutOfMemoryError("CUDA out of memory. fake")


def test_estimate_matches_the_buffer_shape():
    est = mem.estimate_fit(200_000, 500, DIMS, elem_bytes=2, n_members=16)
    assert est["buffer_bytes"] == 200_000 * 504 * 256 * 2  # ~52 GB in bf16
    fp32 = mem.estimate_fit(200_000, 500, DIMS, elem_bytes=4, n_members=16)
    assert fp32["buffer_bytes"] == 2 * est["buffer_bytes"]
    assert est["host_bytes"] == 16 * est["cache_bytes_per_member"]
    assert mem.estimate_fit(1000, 10, DIMS, elem_bytes=2, n_members=1)["host_bytes"] == 0


def test_cache_has_a_column_block_term():
    # row_embedding.col_block caches one inducing-point block per column and layer: K and V,
    # 4 blocks of 128 inducing points, 4 heads of 64 channels each, bf16.
    per_column = 4 * 128 * 4 * 64 * 2 * 2
    narrow = mem.estimate_fit(1000, 10, DIMS, elem_bytes=2, n_members=16)
    wide = mem.estimate_fit(1000, 20, DIMS, elem_bytes=2, n_members=16)
    assert wide["cache_bytes_per_member"] - narrow["cache_bytes_per_member"] == 10 * per_column
    assert narrow["host_bytes"] == 16 * narrow["cache_bytes_per_member"]


def test_column_block_cache_ignores_rows_while_the_icl_cache_follows_them():
    per_row = 24 * 2 * 64 * 2 * 2  # icl_layers x kv_heads x head_dim x K and V, bf16
    short = mem.estimate_fit(1000, 50, DIMS, elem_bytes=2, n_members=1)
    tall = mem.estimate_fit(3000, 50, DIMS, elem_bytes=2, n_members=1)
    assert tall["cache_bytes_per_member"] - short["cache_bytes_per_member"] == 2000 * per_row


def test_model_dims_reads_the_row_embedding_shape_from_the_config():
    dims = mem.ModelDims.from_config(
        {"num_embedding_layers": 6, "num_embedding_heads": 8, "num_inducing_points": 64}
    )
    assert (dims.embed_layers, dims.embed_heads, dims.inducing_points) == (6, 8, 64)
    default = mem.ModelDims.from_config({})
    assert (default.embed_layers, default.embed_heads, default.inducing_points) == (4, 4, 128)


def test_plan_cuts_columns_because_of_the_column_block_cache():
    per_column = 4 * 128 * 4 * 64 * 2 * 2
    row_at_floor = 4096 * 24 * 2 * 64 * 2 * 2
    budget = 16 * (row_at_floor + 500 * per_column) - 1  # one byte short of the full width at the floor
    rows, cols = mem.plan_context(
        200_000, 500, DIMS, elem_bytes=2, n_members=16, estimator_batch_size=1,
        gpu_budget=None, host_budget=budget, min_rows=4096,
    )
    assert cols < 500 and 4096 < rows < 200_000  # columns cut, then rows bought back
    assert mem.estimate_fit(rows, cols, DIMS, elem_bytes=2, n_members=16)["host_bytes"] <= budget
    # Counting only the row cache, the full width would have looked affordable.
    assert 16 * row_at_floor <= budget


def test_plan_cuts_rows_before_columns_and_fits():
    kwargs = dict(elem_bytes=2, n_members=16, estimator_batch_size=1, host_budget=None, min_rows=4096)
    gpu = 40 * 2**30
    rows, cols = mem.plan_context(200_000, 500, DIMS, gpu_budget=gpu, **kwargs)
    assert cols == 500 and 4096 <= rows < 200_000
    assert mem.estimate_fit(rows, cols, DIMS, elem_bytes=2, n_members=16)["gpu_bytes"] <= gpu
    assert mem.estimate_fit(rows + 1, cols, DIMS, elem_bytes=2, n_members=16)["gpu_bytes"] > gpu
    assert mem.plan_context(1000, 50, DIMS, gpu_budget=gpu, **kwargs) == (1000, 50)
    rows, cols = mem.plan_context(200_000, 500, DIMS, gpu_budget=2**30, **kwargs)  # 4096 rows x 500 too big
    assert cols < 500 and rows >= 4096
    assert mem.estimate_fit(rows, cols, DIMS, elem_bytes=2, n_members=16)["gpu_bytes"] <= 2**30


def test_plan_respects_the_host_budget():
    rows, _ = mem.plan_context(
        200_000, 500, DIMS, elem_bytes=2, n_members=16, estimator_batch_size=1,
        gpu_budget=None, host_budget=8 * 2**30, min_rows=4096,
    )
    assert mem.estimate_fit(rows, 500, DIMS, elem_bytes=2, n_members=16)["host_bytes"] <= 8 * 2**30 < \
        mem.estimate_fit(rows + 1, 500, DIMS, elem_bytes=2, n_members=16)["host_bytes"]


def test_stratified_subsample_keeps_rare_classes():
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(9000, int), np.ones(990, int), np.full(10, 2)]
    rng.shuffle(y)
    keep = mem.stratified_subsample(y, 500, classification=True, seed=1)
    assert len(keep) == 500 and len(set(keep)) == 500 and (np.diff(keep) > 0).all()
    assert set(np.unique(y[keep])) == {0, 1, 2}
    assert (y[keep] == 2).sum() >= 10 or (y[keep] == 2).sum() == (y == 2).sum()
    assert np.array_equal(keep, mem.stratified_subsample(y, 500, classification=True, seed=1))


def test_stratified_subsample_regression_and_edges():
    y = np.random.RandomState(0).randn(5000)
    keep = mem.stratified_subsample(y, 700, classification=False, seed=0)
    assert len(keep) == 700
    assert abs(np.median(y[keep]) - np.median(y)) < 0.2
    assert np.array_equal(mem.stratified_subsample(y, 9999, classification=False, seed=0), np.arange(5000))
    few = mem.stratified_subsample(np.arange(100), 10, classification=True, seed=0)  # 100 classes, 10 rows
    assert len(few) == 10


def test_resolve_amp_dtype_is_bf16_on_capable_cuda_only(monkeypatch):
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    assert mem.resolve_amp_dtype("auto", cpu) is None
    assert mem.resolve_amp_dtype(None, cuda) is None
    assert mem.resolve_amp_dtype("bfloat16", cpu) is torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert mem.resolve_amp_dtype("auto", cuda) is torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    assert mem.resolve_amp_dtype("auto", cuda) is None
    with pytest.raises(ValueError):
        mem.resolve_amp_dtype("int8", cpu)


def test_run_with_oom_retry_lowers_until_it_fits_and_ignores_other_errors():
    state = {"size": 8}

    def run():
        if state["size"] > 2:
            raise _oom()
        return state["size"]

    def degrade(_):
        state["size"] //= 2
        return f"size={state['size']}"

    assert mem.run_with_oom_retry(run, degrade, max_retries=5, cleanup=lambda: None) == 2

    def boom():
        raise KeyError("not an oom")

    with pytest.raises(KeyError):
        mem.run_with_oom_retry(boom, degrade, max_retries=5, cleanup=lambda: None)


def test_run_with_oom_retry_gives_up_with_advice():
    def always():
        raise _oom()

    with pytest.raises(mem.TabLDMOutOfMemoryError, match="n_estimators"):
        mem.run_with_oom_retry(always, lambda _: None, max_retries=3, cleanup=lambda: None)
    calls = []
    with pytest.raises(mem.TabLDMOutOfMemoryError):
        mem.run_with_oom_retry(always, lambda i: calls.append(i) or "step", max_retries=2, cleanup=lambda: None)
    assert calls == [0, 1]


def test_retry_runs_after_the_except_block_has_exited():
    held = []

    def run():
        raise _oom()

    def cleanup():
        import sys

        held.append(sys.exc_info()[0])  # no exception may be in flight during cleanup

    with pytest.raises(mem.TabLDMOutOfMemoryError):
        mem.run_with_oom_retry(run, lambda _: None, max_retries=1, cleanup=cleanup)
    assert held == [None]


# ---- the estimators, with a fake model ----
class _FakeModel:
    memory_config = {"cell_channels": 8, "num_icl_layers": 2, "icl_channels": 16, "num_icl_heads": 2}

    def __init__(self, max_rows=None, max_batch=None, max_cols=None):
        self.max_rows, self.max_batch, self.max_cols = max_rows, max_batch, max_cols
        self.fits, self.cleared, self.predicted_cols = [], 0, []

    def fit(self, x, y, num_estimators, estimator_batch_size, generator, **kwargs):
        self.fits.append((x.shape, estimator_batch_size, kwargs))
        if self.max_rows is not None and x.shape[0] > self.max_rows:
            raise _oom()
        if self.max_cols is not None and x.shape[1] > self.max_cols:
            raise _oom()

    def predict(self, table):
        self.predicted_cols.append(table.shape[1])
        if self.max_batch is not None and table.shape[0] > self.max_batch:
            raise _oom()
        return torch.arange(table.shape[0], dtype=torch.float32).unsqueeze(1).expand(-1, 5).contiguous()

    def clear(self):
        self.cleared += 1


def _estimator(model, **kwargs):
    kwargs.setdefault("recipe_mode", "matched")
    kwargs.setdefault("max_context_rows", None)
    est = tabldm.TabLDMv15Regressor(model_path="fake.ckpt", device="cpu", **kwargs)
    est._build_model = lambda device, resolved: setattr(est, "model_", model)
    est._to_table = lambda X, cat_columns, device: torch.as_tensor(X)
    return est


def _data(n=20_000, d=12):
    rng = np.random.RandomState(0)
    X = rng.randn(n, d).astype(np.float32)
    return X, X[:, 0] + 0.1 * rng.randn(n)


def test_fit_retries_with_fewer_rows_and_reports_it():
    X, y = _data()
    model = _FakeModel(max_rows=6000)
    est = _estimator(model, min_context_rows=1000)
    with pytest.warns(RuntimeWarning, match="reduced the context"):
        est.fit(X, y)
    report = est.memory_report_
    assert report["rows_in"] == 20_000 and report["rows_used"] <= 6000
    assert report["retry_steps"][:2] == ["chunk_memory_fraction=0.025", "chunk_memory_fraction=0.0125"]
    assert any(step.startswith("context_rows") for step in report["retry_steps"])
    assert model.cleared == len(report["retry_steps"])
    assert report["amp_dtype"] is None  # CPU: float32


def test_retry_mode_never_reduces_the_data():
    X, y = _data()
    est = _estimator(_FakeModel(max_rows=6000), memory_mode="retry")
    with pytest.raises(mem.TabLDMOutOfMemoryError):
        est.fit(X, y)


def test_on_oom_mode_keeps_the_data_when_the_estimate_is_over_budget(monkeypatch):
    X, y = _data(n=20_000, d=12)
    model = _FakeModel()
    est = _estimator(model, memory_mode="on_oom", n_estimators=8)
    # The estimate is far over any plausible budget, and the host is "full": neither may cut
    # the data, because nothing has actually run out of memory yet.
    monkeypatch.setattr(mem, "gpu_free_bytes", lambda device: 1 << 20)
    monkeypatch.setattr(mem, "host_available_bytes", lambda: 1 << 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(X, y)
    report = est.memory_report_
    assert report["rows_used"] == 20_000 and report["columns_used"] == 12
    assert report["retry_steps"] == [] and not report["preflight_reduced"]
    assert report["estimate_gpu_bytes"] is not None  # still recorded, just not acted on
    assert len(model.fits) == 1 and model.fits[0][0] == (20_000, 12)
    assert model.fits[0][2].get("offload_cache") is None  # no planned cache move either


def test_on_oom_mode_degrades_only_after_a_real_oom():
    X, y = _data()
    model = _FakeModel(max_rows=6000)
    est = _estimator(model, memory_mode="on_oom", min_context_rows=1000)
    with pytest.warns(RuntimeWarning, match="reduced the context"):
        est.fit(X, y)
    report = est.memory_report_
    assert model.fits[0][0] == (20_000, 12)  # the first attempt is the data as given
    assert report["rows_used"] <= 6000
    assert report["retry_steps"][:2] == ["chunk_memory_fraction=0.025", "chunk_memory_fraction=0.0125"]
    assert any(step.startswith("context_rows") for step in report["retry_steps"])
    assert not report["preflight_reduced"]


def test_off_mode_lets_the_oom_through():
    X, y = _data()
    est = _estimator(_FakeModel(max_rows=6000), memory_mode="off")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        est.fit(X, y)


def test_columns_go_last_and_predict_uses_the_same_ones():
    X, y = _data(n=3000, d=200)
    model = _FakeModel(max_rows=-1)  # every fit fails: rows stay at the floor, columns run down
    est = _estimator(model, min_context_rows=3000, max_oom_retries=30)
    with pytest.raises(mem.TabLDMOutOfMemoryError):
        est.fit(X, y)
    shapes = [shape for shape, _, _ in model.fits]
    assert shapes[0] == (3000, 200) and shapes[-1] == (3000, 32)
    assert [s[1] for s in shapes] == sorted((s[1] for s in shapes), reverse=True)

    model = _FakeModel(max_cols=100)
    est = _estimator(model, min_context_rows=3000)
    with pytest.warns(RuntimeWarning):
        est.fit(X, y)
    assert est.memory_report_["columns_used"] <= 100 and est.memory_report_["rows_used"] == 3000
    assert len(est.col_index_) == est.memory_report_["columns_used"]
    est.predict(X[:10])
    assert model.predicted_cols == [len(est.col_index_)]

    full = _estimator(_FakeModel(), min_context_rows=3000)
    full.fit(X, y)
    assert full.col_index_ is None  # nothing reduced: all columns are used


def test_predict_halves_the_batch_on_oom_and_keeps_the_order():
    X, y = _data(n=1000, d=4)
    model = _FakeModel(max_batch=100)
    est = _estimator(model, batch_size=800)
    est.fit(X, y)
    with pytest.warns(RuntimeWarning, match="batch_size=400"):
        out = est.predict(np.zeros((1000, 4), dtype=np.float32))
    assert out.shape == (1000,) and out.dtype == np.float32
    # the fake numbers the rows of every chunk from 0, so chunk borders are visible: 100 rows each
    assert np.array_equal(out[:100], np.arange(100)) and out[100] == 0 and len(model.predicted_cols) == 4 + 9


def test_predict_gives_up_at_the_minimum_batch():
    X, y = _data(n=300, d=4)
    est = _estimator(_FakeModel(max_batch=10), batch_size=256)
    est.fit(X, y)
    with pytest.raises(mem.TabLDMOutOfMemoryError):
        est.predict(np.zeros((300, 4), dtype=np.float32))


def test_invalid_memory_arguments():
    X, y = _data(n=50, d=3)
    with pytest.raises(ValueError, match="memory_mode"):
        _estimator(_FakeModel(), memory_mode="nope").fit(X, y)
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        _estimator(_FakeModel(), kv_cache_dtype="int4").fit(X, y)


def test_kv_cache_dtype_is_passed_to_the_model():
    X, y = _data(n=50, d=3)
    model = _FakeModel()
    _estimator(model, kv_cache_dtype="fp8_per_head").fit(X, y)
    assert model.fits[0][2] == {"kv_cache_dtype": "fp8_per_head"}


def test_kv_cache_on_device_is_a_user_option():
    X, y = _data(n=50, d=3)
    model = _FakeModel()
    est = _estimator(model, kv_cache_on_device=True)
    est.fit(X, y)
    assert model.fits[0][2].get("offload_cache") is False  # on the device from the first fit
    assert est.memory_report_["kv_cache_on_device"] is True

    plain = _FakeModel()
    est = _estimator(plain)
    assert est.kv_cache_on_device is False  # off unless asked for
    est.fit(X, y)
    assert plain.fits[0][2].get("offload_cache") is None


def test_forced_kv_cache_on_device_goes_back_to_the_host_on_oom():
    X, y = _data()
    model = _FakeModel(max_rows=6000)
    est = _estimator(model, kv_cache_on_device=True, min_context_rows=1000)
    with pytest.warns(RuntimeWarning):
        est.fit(X, y)
    report = est.memory_report_
    assert model.fits[0][2].get("offload_cache") is False
    assert report["retry_steps"][0] == "kv_cache=host"  # lossless: the device is the scarce one
    assert model.fits[1][2].get("offload_cache") is None
    assert report["kv_cache_on_device"] is False


def _fake_cgroup(tmp_path, monkeypatch, *, limit, used, inactive_file):
    (tmp_path / "max").write_text(str(limit))
    (tmp_path / "current").write_text(str(used))
    (tmp_path / "stat").write_text(f"anon 1\ninactive_file {inactive_file}\nactive_file 5\n")
    monkeypatch.setattr(
        mem, "_CGROUPS", ((str(tmp_path / "max"), str(tmp_path / "current"), str(tmp_path / "stat"), "inactive_file"),)
    )
    monkeypatch.setattr("builtins.open", _meminfo_free(open))


def _meminfo_free(real_open):
    import io

    def fake(path, *args, **kwargs):
        if path == "/proc/meminfo":
            return io.StringIO("MemAvailable: 900000000 kB\n")
        return real_open(path, *args, **kwargs)

    return fake


def test_host_budget_does_not_count_reclaimable_page_cache(tmp_path, monkeypatch):
    gib = 1 << 30
    _fake_cgroup(tmp_path, monkeypatch, limit=51 * gib, used=48 * gib, inactive_file=30 * gib)
    assert mem.host_available_bytes() == 33 * gib  # 51 - 48 + 30
    _fake_cgroup(tmp_path, monkeypatch, limit=51 * gib, used=48 * gib, inactive_file=0)
    assert mem.host_available_bytes() == 3 * gib
    _fake_cgroup(tmp_path, monkeypatch, limit=51 * gib, used=10 * gib, inactive_file=60 * gib)
    assert mem.host_available_bytes() == 51 * gib  # never above the limit


def test_preflight_releases_cached_memory_before_cutting_rows(monkeypatch):
    X, y = _data(n=20_000, d=12)
    est = _estimator(_FakeModel(), memory_mode="auto")
    free = {"bytes": 1 << 20}  # looks full until the caches are released
    monkeypatch.setattr(mem, "host_available_bytes", lambda: free["bytes"])
    released = []
    monkeypatch.setattr(mem, "release_memory", lambda: (released.append(1), free.update(bytes=1 << 40)))
    est.fit(X, y)
    assert released and est.memory_report_["rows_used"] == 20_000
    assert not est.memory_report_["preflight_reduced"]


def test_clear_returns_cached_blocks_unless_memory_mode_is_off(monkeypatch):
    calls = []
    monkeypatch.setattr(mem, "release_memory", lambda: calls.append(1))
    est = _estimator(_FakeModel())
    est.clear()
    assert calls == [1]
    est = _estimator(_FakeModel(), memory_mode="off")
    est.clear()
    assert calls == [1]


def test_estimate_moves_the_cache_between_host_and_device():
    dims = mem.ModelDims()
    kw = dict(elem_bytes=2, n_members=16, estimator_batch_size=1)
    host = mem.estimate_fit(30_000, 9, dims, **kw)
    dev = mem.estimate_fit(30_000, 9, dims, cache_on_device=True, **kw)
    assert host["host_bytes"] == 16 * host["cache_bytes_per_member"] and dev["host_bytes"] == 0
    assert dev["gpu_bytes"] - host["gpu_bytes"] == host["host_bytes"]


def test_short_host_memory_keeps_the_cache_on_the_device_instead_of_cutting_rows(monkeypatch):
    X, y = _data(n=20_000, d=12)
    model = _FakeModel()
    est = _estimator(model, n_estimators=8, memory_mode="auto")
    monkeypatch.setattr(mem, "host_available_bytes", lambda: 1 << 20)  # nearly none
    monkeypatch.setattr(mem, "gpu_free_bytes", lambda device: 1 << 40)  # plenty
    monkeypatch.setattr(mem, "release_memory", lambda: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(X, y)
    report = est.memory_report_
    assert report["kv_cache_on_device"] and report["rows_used"] == 20_000
    assert model.fits[-1][2].get("offload_cache") is False


def test_cache_goes_back_to_the_host_when_the_device_runs_out():
    est = _estimator(_FakeModel())
    state = {"cache_on_device": True, "est_bs": 1, "chunk_fraction": None, "rows": 100, "cols": 5}
    assert est._degrade_step(state) == "kv_cache=host" and state["cache_on_device"] is False


def test_context_rows_step_shrinks_by_0_8_down_to_the_floor():
    est = _estimator(_FakeModel(), min_context_rows=10_000)
    state = {"cache_on_device": False, "est_bs": 1, "chunk_fraction": 0.0125, "rows": 20_000, "cols": 5}
    steps = []
    while (step := est._degrade_step(state)) is not None:
        steps.append(step)
    assert steps == ["context_rows=16000", "context_rows=12800", "context_rows=10240", "context_rows=10000"]
    assert state["rows"] == 10_000


def test_the_default_context_floor_is_10240_rows():
    assert _estimator(_FakeModel()).min_context_rows == 10_240


def test_the_default_memory_mode_is_on_oom():
    assert _estimator(_FakeModel()).memory_mode == "on_oom"


def test_regressor_ignores_enhance():
    X, y = _data(n=50, d=3)
    model = _FakeModel()
    est = _estimator(model, enhance=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # silently ignored: no warning either
        est.fit(X, y)
    assert len(model.fits) == 1
    plain = _estimator(_FakeModel())
    plain.fit(X, y)
    assert np.array_equal(est.predict(X), plain.predict(X))
