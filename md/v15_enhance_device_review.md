# v1.5 增强路径下的设备查询问题评审

## 背景

评测中发现：增强路径（`enhance=True` 且多分类）下，评测代码通过
`self.model.model_.parameters()` 取设备会崩溃。评测侧已把取设备改为
`self.model._resolve_device().type`（普通路径与增强路径通用），`_set_device` 同样分流。
本文评审当前 `tabldm/v1_5/estimators.py` 的设计是否合理、有无其他影响。

> 说明：仓库内未搜到 `get_device` / `_set_device`，它们属于评测侧的包装代码，
> 以下按 `estimators.py` 的实际语义分析。

## 为什么旧写法必然崩

增强路径的 `fit`（`estimators.py:664-694`）不构建 `model_`，只做：

- 计算 `classes_`、`prior_`；
- `ViewBuilder(...).fit(X)`；
- 保存 `_X_context_`、`_y_context_`、`_views_`。

真正的模型 `fit` 发生在 `predict_proba` 内，每个 view 用一次性估计器，用完立即
`clear()`（`estimators.py:711-723`）。因此 `fit` 之后、`predict_proba` 之后都没有
`model_`，`model_.parameters()` 必然 `AttributeError`。

## 新写法的语义

`_resolve_device()`（`estimators.py:175-182`）只读 `self.device` 配置，不依赖模型，
任何时刻调用都安全。差异：

| 点 | 说明 | 影响 |
|---|---|---|
| 设备 index 丢失 | `.type` 只返回 `"cuda"`/`"cpu"`，`cuda:1` 变 `cuda` | 若下游用该字符串搬张量，多卡下会落到 0 号卡；仅做日志则无影响 |
| 配置目标 vs 实际所在 | 旧写法是参数真实所在，新写法是配置解析值 | v1_5 中模型本身就用 `_resolve_device()` 构建，二者一致；目前无"OOM 退回 CPU"类逻辑 |
| `device=None/"auto"` | 解析为 `cuda` 或 `cpu` | 与模型实际落点一致 |

## 结论：设计合理，符合常规

1. **sklearn 不要求 `model_` 存在。** 契约只有 `fit` 后可 `predict`、学到的属性以 `_` 结尾。
   增强路径有 `_views_`、`classes_`、`n_features_in_`，满足契约。消费方依赖私有 `model_` 才是
   评测 bug 的根源。
2. **设备解析集中在 `_resolve_device()`** 是正确做法；靠遍历 `parameters()` 反推设备在
   空模型、多卡分布时反而脆弱。
3. **`_set_device` 分流合理**：不依赖已加载模型，约束更松。

## 偏离 sklearn 常规的两处（设计取舍）

1. **`predict_proba` 内部训练（延迟/转导式）**
   - `predict_proba` 会写 `deploy_agg_`、`prior_match_info_`、`view_memory_reports_`，
     不可重入、非线程安全；
   - prior matching 是 transductive，结果依赖调用批次（已文档化）；
   - 序列化会携带整个训练集（float64）；
   - 成本为 3 倍 `fit` + `predict`。
   这是为避免三个 view 的 KV cache 同时驻留而做的显存取舍，可接受。
2. **没有公开的 `device_` 属性**：这是唯一不够规范之处。建议在 `_fit_core` 与增强分支
   的 `fit` 各加一行 `self.device_ = device`，给外部一个稳定接口，不改变行为。

## 另外两处现存影响（非本次改动引入）

1. **增强路径 `fit` 跳过参数校验**：`memory_mode`、`kv_cache_dtype` 的检查在
   `_fit_core`（`estimators.py:426-430`），增强分支不经过它，非法值要到 `predict_proba`
   里才报错。影响报错时机，不影响正确性。
2. **三个 view 各自做内存规划，可能用到不同的数据**：`_view_estimator` 没有关闭
   `memory_mode="auto"`，显存紧张时某个 view 可能被截断行/列而其他 view 没有，
   几何平均会基于不同特征子集。代码只检查 `classes_` 一致（`estimators.py:715-719`），
   列子集不一致不报错，只记录在 `view_memory_reports_`。大宽表 + 紧显存时最需留意。

## 建议（均未实施）

- 增加公开 `device_` 属性（或 `get_device()`），评测等外部代码不再猜内部结构；
  如需精确卡号，返回 `str(device)` 而非 `device.type`。
- 增强路径 `fit` 开头补做 `memory_mode` / `kv_cache_dtype` 校验。
- 增强路径下让各 view 共用同一份内存规划结果（行/列），保证视角一致。
