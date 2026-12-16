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
"""Estimator construction shared by the TALENT evaluation scripts.

``infer_talent_cls.py`` and ``infer_talent_reg.py`` run the same harness (data
loading, TALENT preprocessing, metrics, result files) and differ only in the
estimator they build. The two model lines do not share a constructor:

* v1 takes the raw TALENT settings: ``norm_methods``, ``use_amp``, ``use_fa3``,
  ``offload_mode``, ``n_jobs`` and, for classification, ``categorical_indices``.
* v1.5 is in-context: it takes a recipe (``recipe_mode``), memory guards
  (``memory_mode``, ``amp_dtype``, ``kv_cache_dtype``) and context knobs
  (``feature_cap``, ``max_context_rows``), and it has no offloading or job pool.

Translating both here is what keeps the two scripts from drifting apart;
``tabldm.version`` stays the only place that decides which class a version maps to.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG_DIR = Path(os.environ.get("TABLDM_DIR", Path(__file__).resolve().parent.parent))
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import tabldm  # noqa: E402
from tabldm.version import resolve_version  # noqa: E402  (not re-exported at package level)

#: Accepted by ``--model-version``; ``auto`` reads the version from the checkpoint.
VERSION_CHOICES = ("auto", "v1", "v1.5")


def resolve_model_version(ckpt, requested: str = "auto") -> str:
    """``"v1"`` or ``"v1.5"``: ``requested`` itself, or the checkpoint's version for ``"auto"``."""
    if requested and requested != "auto":
        return resolve_version(requested).name
    if not Path(ckpt).is_file():
        raise SystemExit(
            f"--model-version auto needs the checkpoint to exist, but {str(ckpt)!r} is missing; "
            "pass --model-version v1 or v1.5 instead"
        )
    return tabldm.detect_version(str(ckpt)).name


def check_version_flags(
    version: str,
    *,
    recipe_mode: str = "official",
    memory_mode: str = "on_oom",
    feature_cap=None,
    max_context_rows: int = -1,
    amp_dtype: str = "auto",
    kv_cache_dtype: str = "off",
) -> None:
    """Reject v1.5-only knobs set for a v1 run, instead of silently ignoring them."""
    if version != "v1":
        return
    offenders = []
    if recipe_mode != "official":
        offenders.append("--recipe-mode")
    if memory_mode != "on_oom":
        offenders.append("--memory-mode")
    if feature_cap is not None:
        offenders.append("--feature-cap")
    if max_context_rows != -1:
        offenders.append("--max-context-rows")
    if amp_dtype != "auto":
        offenders.append("--amp-dtype")
    if kv_cache_dtype != "off":
        offenders.append("--kv-cache-dtype")
    if offenders:
        label = "these options are" if len(offenders) > 1 else "this option is"
        raise SystemExit(
            f"{label} v1.5-only: {', '.join(offenders)}; this run loads {version}. "
            "Drop them or pass --model-version v1.5."
        )


def build_estimator(
    task: str,
    *,
    ckpt,
    version: str,
    seed: int,
    n_estimators: int,
    device,
    verbose: bool,
    # shared
    cat_indices=None,
    cat_random_encode: bool = False,
    enhance: bool = True,
    # v1 only
    offload_mode: str = "auto",
    disk_offload_dir=None,
    # v1.5 only
    recipe_mode: str = "official",
    memory_mode: str = "on_oom",
    feature_cap=None,
    max_context_rows: int = -1,
    amp_dtype: str = "auto",
    kv_cache_dtype: str = "off",
):
    """One estimator for one seed, built with ``version``'s constructor.

    ``task`` is ``"classification"`` or ``"regression"``; the class comes from
    :func:`tabldm.get_estimator_class`, so a version added to the registry is
    picked up here without touching the scripts.
    """
    estimator_class = tabldm.get_estimator_class(task, version, model_path=str(ckpt))
    if version == "v1":
        kwargs = _v1_kwargs(
            task,
            ckpt=ckpt,
            seed=seed,
            n_estimators=n_estimators,
            device=device,
            verbose=verbose,
            cat_indices=cat_indices,
            cat_random_encode=cat_random_encode,
            enhance=enhance,
            offload_mode=offload_mode,
            disk_offload_dir=disk_offload_dir,
        )
    else:
        kwargs = _v15_kwargs(
            task,
            ckpt=ckpt,
            seed=seed,
            n_estimators=n_estimators,
            device=device,
            verbose=verbose,
            cat_indices=cat_indices,
            enhance=enhance,
            recipe_mode=recipe_mode,
            memory_mode=memory_mode,
            feature_cap=feature_cap,
            max_context_rows=max_context_rows,
            amp_dtype=amp_dtype,
            kv_cache_dtype=kv_cache_dtype,
        )
    return estimator_class(**kwargs)


def _v1_kwargs(
    task,
    *,
    ckpt,
    seed,
    n_estimators,
    device,
    verbose,
    cat_indices,
    cat_random_encode,
    enhance,
    offload_mode,
    disk_offload_dir,
) -> dict:
    cpu = str(device).startswith("cpu")
    kwargs = dict(
        n_estimators=n_estimators,
        norm_methods=["none", "power"],
        model_path=str(ckpt),
        allow_auto_download=False,
        device=device,
        use_amp=False if cpu else True,
        use_fa3=False if cpu else "auto",
        offload_mode="cpu" if cpu else offload_mode,
        n_jobs=None if task == "classification" else 1,
        verbose=verbose,
        random_state=seed,
        enhance_candidates=enhance,
    )
    if task == "classification":
        # v1 reads the TALENT column layout directly: ordinal codes after the numeric ones.
        kwargs["categorical_indices"] = list(cat_indices or [])
        kwargs["cat_random_encode"] = cat_random_encode
        kwargs["disk_offload_dir"] = None if cpu else disk_offload_dir
    return kwargs


def _v15_kwargs(
    task,
    *,
    ckpt,
    seed,
    n_estimators,
    device,
    verbose,
    cat_indices,
    enhance,
    recipe_mode,
    memory_mode,
    feature_cap,
    max_context_rows,
    amp_dtype,
    kv_cache_dtype,
) -> dict:
    kwargs = dict(
        model_path=str(ckpt),
        n_estimators=n_estimators,
        device=device,
        verbose=verbose,
        random_state=seed,
        recipe_mode=recipe_mode,
        memory_mode=memory_mode,
        amp_dtype=None if amp_dtype == "float32" else amp_dtype,
        enhance=enhance,
    )
    if feature_cap is not None:
        kwargs["feature_cap"] = int(feature_cap)
    if max_context_rows != -1:  # -1 keeps the recipe's value; 0 or None means the full context
        kwargs["max_context_rows"] = int(max_context_rows)
    if kv_cache_dtype not in (None, "", "off"):
        kwargs["kv_cache_dtype"] = kv_cache_dtype
    if task == "classification":
        # The classifier script hands over an all-numeric matrix whose categorical columns are
        # ordinal codes after the numeric ones. "auto" would re-infer the column types and lose
        # that contract, so keep the v1 pipeline and declare the codes explicitly.
        kwargs["preprocess"] = "off"
        kwargs["cat_indices"] = list(cat_indices or [])
    # Regression is handed a typed frame (num_* float columns, cat_* object columns), so the
    # default preprocess="auto" types and encodes it the way the recipe expects.
    return kwargs
