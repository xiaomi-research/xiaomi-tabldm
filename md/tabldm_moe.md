# 第一阶段的思考

记录日期：2026-12-01。分支：`tabldm_1_5_test`。

目标：为 `tabldm/v1_5` 增加避免 OOM 的处理方法。方法来自
`/mnt/ai-car-miks/wanghong17/model_submit/TALENT/opensource_model_large_input_inference.md`，
参考实现在 `/mnt/ai-car-miks/wanghong17/model_submit/TALENT/opensource_model`。

**本文只是方案，尚未改动任何代码，也没有运行验证。** 当前环境没装 `sdm`，也没有 GPU，下面所有结论都来自读代码。

## 1. 当前 v1_5 的现状

v1_5 是 sdm `KumoTabular` 外面的一层 sklearn 封装（`estimators.py`、`model/wrapper.py`、`model/recipe.py`、`model/config.py`），显存相关的行为大部分在 sdm 里。

| 能力 | 现状 |
|---|---|
| 分块 | sdm 的 cell/row embedding 按 `SDM_CHUNK_MEMORY_FRACTION`（默认 5% 显存）切块，每次调用读环境变量。封装层没暴露。 |
| KV cache | sdm `fit` 会把整个 context 前向一遍并录制 cache。CUDA 且成员数大于 1 时，cache 自动搬到 pinned CPU，`predict` 时按批预取。支持 `kv_cache_dtype="fp8_per_head"`，封装层没透传。 |
| 精度 | 工作区有未提交的 `amp_dtype`（None / bf16 / fp16），尚未提交。 |
| context 降采样 | `max_context_rows` 是均匀随机采样。`official` 配方不限，`matched` 配方限 1 万。分类可能丢掉稀有类，也不记录实际用了多少行。 |
| 特征 | 只有 `feature_cap`（official 500，matched 100）。 |
| 成员并行 | `estimator_batch_size=1`。 |
| query 分块 | `batch_size=4096`，固定值，结果用 `np.concatenate` 拼接。 |
| OOM 防护 | 没有估算、重试和报错建议。`fit` 和 `predict` 里 OOM 都会直接崩。 |
| 分配器 | 没设 `expandable_segments`。 |

**待核实的风险**：sdm 的 `recipe_execution.fit_transform` 会为所有成员各生成一份预处理后的 context，配方里有 `Cast(float64)`。按 20 万×500 算，float64 每份 800MB，16 个成员就是十几 GB，按我的读法都在 GPU 上。这可能是 `fit` 阶段的真正峰值，必须在 GPU 机器上实测。

## 2. 移植方案（按参考文档第 8 节 L0–L5 分层）

原则：
- 先做不影响精度的手段，再做有损的手段。
- 降采样、降成员数必须显式开启并记录（文档 L5）。
- 默认行为尽量不变，保持和训练配方一致。

### L0 事前估算
- 新增 `tabldm/v1_5/memory.py`，不依赖 sdm，可单独测试。
- cell 张量峰值 ≈ 行 × 列 × `cell_channels` × 字节数 × `estimator_batch_size`，`cell_channels` 来自 checkpoint config。
- 对比 `torch.cuda.mem_get_info` 的空闲显存和 cgroup 感知的 host 可用内存，乘安全系数 0.8。
- `verbose` 时打印估算，放不下提前给建议。
- 估算不含显存碎片，所以要配合 L4 重试。

### L1 缩小问题规模（有损，需显式开启）
- `max_context_rows="auto"`：按 L0 预算反推行数，参考 TabAbax 的 `plan_context`，先降行，行放不下才降列。
- 分层采样替换均匀随机：分类每类至少保留 1 行（参考 causilo），回归按目标分位数分层，种子固定。
- 显存不足时先降 `n_estimators`，再降 context。
- 新增 `fit_info_`，记录实际行数、列数、成员数和触发的降级；降过规模时发 warning。

### L2 分块（无损）
- 暴露 `chunk_memory_fraction`，写入 `SDM_CHUNK_MEMORY_FRACTION`。调小它是无精度损失的第一道保险。
- `predict` 的 query 分块自适应：起始为 `batch_size`，按 cell 预算封顶（参考 Lattice 的 `_default_test_chunk_cells=2_000_000`）。
- 输出写入预分配 numpy 数组，不再 `np.concatenate`。回归每行 999 个分位数，10 万行约 400MB，会受益。

### L3 offload 与 cache
- 透传 `kv_cache_dtype="fp8_per_head"`，能否使用取决于 GPU 和 sdm 版本，需 GPU 验证。
- `fit` 后统计 cache 实际字节数，和 host 可用内存比较，不够就报错并给建议（参考 causilo 的 `reserve_host_spill`）。

### L4 闭环重试（核心）
- 在 `fit` 和 `predict` 外包 `_run_with_oom_retry`，捕获 `torch.cuda.OutOfMemoryError`。
- 重试在 `except` 块外进行：退出 `except` 后再 `gc.collect()` 和 `empty_cache()`，避免 traceback 持有张量（文档 6.2）。最多 7 次。

| 阶段 | 步骤 | 是否有损 |
|---|---|---|
| `predict` | `batch_size` 对半，直到 64 | 无损 |
| `fit` | `estimator_batch_size` 降到 1 | 无损 |
| `fit` | `chunk_memory_fraction` 对半 | 无损 |
| `fit` | context 行数对半（分层采样） | 有损，需 `oom_policy="degrade"` |
| `fit` | 成员数对半 | 有损，需 `oom_policy="degrade"` |

- `oom_policy`：`"retry"`（只做无损步骤，建议默认）、`"degrade"`、`"raise"`。
- 最小单元仍 OOM 时，抛出带建议的异常，写明可调参数。

### L5 其他
- `amp_dtype` 增加 `"auto"`：硬件支持 bf16 就用 bf16，否则 fp32。不自动选 fp16，现有注释说它在 attention 里可能溢出。
- 分配器：`fit` 开头检查 `torch.cuda.is_initialized()`，没初始化就 `setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")`，已初始化只提示。不在 import 时设置，避免副作用。

## 3. 不移植的内容

- 磁盘 memmap offload、逐层 K/V 流式、重算路径：都在 sdm 内部，封装层没有钩子，要做得 patch sdm，留作第二阶段评估。
- torch.compile、多卡 context 切分：风险高，收益不确定。
- 相似度检索选 context：会改变推理语义，需单独评估。
- 预处理的 float64 Cast：属于训练配方，不能为省显存随意改。

## 4. 文件改动与验证计划

| 文件 | 改动 |
|---|---|
| `tabldm/v1_5/memory.py`（新） | 估算、cgroup 感知、OOM 重试、降级步骤、分层采样 |
| `tabldm/v1_5/estimators.py` | 新参数 `oom_policy`、`chunk_memory_fraction`、`kv_cache_dtype`、`max_context_rows="auto"`、`amp_dtype="auto"`；新属性 `fit_info_`；`predict` 预分配输出 |
| `tests/test_model_versions.py` | monkeypatch 抛假 OOM，测降级顺序、分层采样、预分配输出，不依赖 sdm 和 GPU |
| README 中英文 | 记录新参数、大数据集用法、哪些步骤有损 |

验证分两步：
1. 本地单测覆盖纯逻辑部分。
2. 在有 GPU 和 sdm 的机器上，用 20 万×500 实测 `fit` 和 `predict` 峰值显存，并确认第 1 节的 float64 风险。这一步完成前，不能说"不会 OOM"。

实施顺序：L2 → L4 → L1 → L0 → L3，先做无损部分。

## 5. 待确认

1. `oom_policy` 默认值：建议 `"retry"`（只做无损降级，到顶抛带建议的异常）。若默认 `"degrade"`，能跑完但会改变精度，只能靠 warning 和 `fit_info_` 提示。
2. 目标场景：GPU 型号与显存、数据规模、`n_estimators`，决定 L1 的预算系数和 `"auto"` 的默认值。尚未回答。
