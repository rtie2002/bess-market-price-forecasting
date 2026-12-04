# 半小时时间编码与共享 TCN

模型为每个目标半小时预测 Energy、Primary、Contingency 和 Regulation 的出清价，并预测一个容量余量。新模式 `concat` 把目标时段和星期编码成 **6 维日历向量**，在共享 TCN 提取历史表示以后送入四个价格头。`film` 用同一编码调节 TCN 的历史表示。首轮 GPU 回测中原模型的 Energy 误差更低，因此默认配置保留 `baseline`。

## 1. 目标时间如何进入模型

先将目标交易时间 `period_sgt` 转成新加坡时间，再生成两个整数类别。时间编号来自目标半小时的开始时刻。

| 类别 | 计算方式 | 索引范围 | 默认查表参数 | 每个样本的输出 |
| --- | --- | --- | --- | --- |
| 一天中的半小时时段 | `slot_id = 2 * hour + minute // 30` | 0–47 | `Embedding(48, 4)` | 4 个浮点数 |
| 星期 | `weekday_id = dayofweek`，星期一为 0 | 0–6 | `Embedding(7, 2)` | 2 个浮点数 |

例如周一 18:30 的输入是 `[37, 0]`。模型分别取两张表的第 37 行和第 0 行，将结果拼成长度为 6 的向量。每个 batch 的编号张量是 `[B, 2]`，类型是 `torch.long`。编号用于查表，训练会通过价格损失更新查出的浮点向量。两张表共有 `48 × 4 + 7 × 2 = 206` 个可训练参数。

`48` 个日历类别覆盖一天中的各个目标时段，每个预测样本查一个类别。`48` 个历史时间步覆盖预测目标之前的 24 小时。例如预测周一 18:30，历史窗口的最后一个目标时段是周一 18:00，日历分支使用周一 18:30。目标时段相同的 3h、2h、1h、0.5h 预测版本共享同一组日历编号。

## 2. 共享 TCN 的输入和历史表示

| 张量 | 形状 | 内容 |
| --- | --- | --- |
| `history` | `[B, 48, 15]` | 48 个历史时段，每步 10 个供需特征和 5 个现有日历特征 |
| `current` | `[B, 15]` | 目标时段的 10 个供需特征和 5 个现有日历特征 |
| `latest` | `[B, 6]` | 0.5h 负荷、太阳能、已知停机量及各自相对 1h 的变化，送入 Energy 头 |
| `calendar_ids` | `[B, 2]` | 目标半小时的时段编号和星期编号 |
| `context` | `[B, 32]` | TCN 输出的最后一步历史表示 |
| 模型输出 | `[B, 5]` | Energy、Primary、Contingency、Regulation、容量余量 |

每个时段的 10 个供需特征是三个发布版本的负荷、太阳能和已知停机量，再加 1h 版本的净需求。五个现有日历特征是小时的 sin/cos、星期的 sin/cos 和周末标记。卷积之前将历史张量转置为 `[B, 15, 48]`，四个因果卷积块输出 `[B, 32, 48]`，最后取 `[:, :, -1]` 得到 `[B, 32]`。配置的 batch size 为 64，最后一个 batch 可以更短。

## 3. 改造前后的结构

### 原模型 · baseline

```mermaid
flowchart LR
    H["历史窗口 B × 48 × 15"] --> T["共享 TCN"] --> C["历史表示 B × 32"]
    C --> S["拼接 B × 47"]
    X["目标时段特征 B × 15"] --> S
    S --> E["Energy 头 · 输入 53"]
    L["0.5h 更新 B × 6"] --> E
    S --> P["Primary / Contingency / Regulation · 各 47"]
    S --> M["容量余量头 · 输入 47"]
```

### 日历 embedding 拼接 · concat

```mermaid
flowchart LR
    H["历史窗口 B × 48 × 15"] --> T["共享 TCN"] --> C["历史表示 B × 32"]
    I["目标时段、星期 B × 2"] --> W["两个 embedding 表"] --> Z["日历向量 B × 6"]
    X["目标时段供需 B × 10"] --> S["价格头共用向量 B × 48"]
    Z --> S
    C --> S
    S --> E["Energy 头 · 输入 54"]
    L["0.5h 更新 B × 6"] --> E
    S --> P["Primary / Contingency / Regulation · 各 48"]
    C --> M["容量余量头 · 输入 47"]
    A["现有目标时段特征 B × 15"] --> M
```

历史窗口继续保有日历特征。对四个价格头，目标时段的五个手工日历特征由新 embedding 表达。容量余量头继续使用现有的 32 维历史表示和 15 维目标时段特征。它和价格头仍然联合训练，价格梯度会改变共享 TCN 的参数，因此回测也需要记录容量余量和紧缺开关的命中情况。

### 日历条件调制 · film

FiLM 复用同一套 6 维日历编码。一个线性层生成 64 个数字并拆成 32 维的缩放量 `gamma` 和 32 维的偏移 `beta`。四个价格头都使用调节后的历史表示。

```text
calendar_embedding [B, 6] → Linear(6, 64) → gamma [B, 32], beta [B, 32]
modulated_context = (1 + gamma) * context + beta
price_context = concat(modulated_context [B, 32], current_market [B, 10])
```

条件线性层从全零权重和偏置开始，所以训练开始时 `modulated_context = context`。FiLM 模式下，非 Energy 价格头输入 42 维，Energy 拼入 6 维 0.5h 更新后是 48 维。FiLM 与 concat 的头部宽度不同，回测比较的是这两种完整的融合结构。

| 模式 | Energy 头 | 其他三个价格头 | 容量余量头 | 输出 |
| --- | ---: | ---: | ---: | --- |
| `baseline` | 53 | 47 | 47 | `[B, 5]` |
| `concat` | 54 | 48 | 47 | `[B, 5]` |
| `film` | 48 | 42 | 47 | `[B, 5]` |

## 4. 训练、回测和 11 月推理

[forecast_data.py](../forecast_data.py) 从时间戳生成日历编号。[shared_train.py](../shared_train.py) 将编号与相同目标行的滑窗、价格标签和余量标签配对。在 11 月推理中，同一个编码函数从 11 月目标时间产生编号。[models/tcn.py](../models/tcn.py) 完成查表、融合和输出。提交 CSV 仍包含目标时间及四个价格，容量余量和紧缺开关保存在诊断 CSV。

要用一键流程运行日历拼接版，在 `config.yaml` 把 `model.calendar_fusion` 改成 `concat`，再运行下方命令。也可以设成 `film`，或设回 `baseline` 恢复原结构。流程会完成训练、10 月回测、11 月重训和导出。

```powershell
python project_code/price_forecasting/run_forecast.py --device cuda
```

如需分别保存三种结构的 10 月回测，用相同种子、配置和日期分割。

```powershell
python project_code/price_forecasting/shared_train.py --device cuda --backtest-only --calendar-fusion baseline --run-name calendar_baseline
python project_code/price_forecasting/shared_train.py --device cuda --backtest-only --calendar-fusion concat --run-name calendar_concat
python project_code/price_forecasting/shared_train.py --device cuda --backtest-only --calendar-fusion film --run-name calendar_film
```

`settings.json` 和 11 月模型元数据保存了模型配置。`--refit-only` 读取对应回测记录里的架构。早期记录对应 `baseline`。更换分支后从头训练可以让新层及输出头在同一训练流程中学习。

比较时一起查看四市场的 MAE、训练 P99 以上的尖峰 MAE，以及容量余量开关的命中和误报。日历 embedding 让模型学习重复出现的分时段价格规律。例如工作日傍晚与周末傍晚的常态价格可能不同。孤立尖峰能否识别仍要看已发布的供需信息，以及余量模型能否识别紧缺。

## 5. 首轮 GPU 对照

在同一台 RTX 4090 上用种子 42，各训练一次。在同样的 1,488 个 10 月目标时段上评估，尖峰以每个市场在训练折的 P99 为阈值。下表的价格误差单位为 S$/MWh 或相应等价单位。

各单元格的顺序是 `baseline / concat / film`。普通时段指真实价格低于训练 P99 的时段。

| 市场 | 整体 MAE | 普通时段 MAE | 尖峰 MAE |
| --- | ---: | ---: | ---: |
| Energy | 17.04 / 18.14 / 18.97 | 8.983 / 9.687 / 9.035 | 332.92 / 349.67 / 408.38 |
| Primary | 3.15 / 3.15 / 4.64 | 0.149 / 0.152 / 0.146 | 114.53 / 114.54 / 171.62 |
| Contingency | 6.27 / 6.28 / 7.77 | 0.267 / 0.277 / 0.278 | 241.69 / 241.70 / 301.69 |
| Regulation | 6.81 / 6.81 / 8.29 | 0.407 / 0.405 / 0.405 | 257.96 / 257.90 / 317.64 |

容量余量开关在 26 个真实负余量时段中，`baseline` 命中 23 个、误报 3 个，`concat` 命中 21 个、误报 1 个，`film` 命中 17 个、误报 0 个。`concat` 已完成完整的一键 GPU 流程，导出从 11 月 1 日 00:00 到 11 月 30 日 23:30 的 1,440 行四市场预测。两种日历融合方式目前各只有一个种子的对照成绩。

## 6. 固定 TCN 的日历残差与开关校准

### 结构与时间切分

[calendar_residual.py](../experiments/calendar_residual.py) 在 RTX 4090 上训练小型残差分支。基础价格和容量余量来自已保存的 TCN 回测预测。两种残差分支从零修正开始，输出四维价格修正。修正幅度每个市场最多达到训练价格 IQR 的一半。只在 TCN 预测余量非负、基础价格低于该市场训练 P99 时应用修正。

| 残差输入 | 张量形状 | 参数量 |
| --- | --- | ---: |
| 半小时和星期 embedding | `[B, 2] → [B, 6] → [B, 4]` | 234 |
| 两阶日内 sin/cos、周末和周末交互 | `[B, 2] → [B, 7] → [B, 4]` | 32 |

8 月 24–31 日用于早期 TCN 检查点选择，9 月 1–15 日生成该 TCN 的样本外预测。第二个 TCN 的检查点在 9 月 16–22 日选择，随后预测 9 月 23 日至 10 月 31 日。残差配合早期预测及 9 月 23–26 日的样本外价格拟合，共 910 个时段。9 月 27 日起的 190 个可用时段用于选择残差强度。10 月 1 日之前的价格标签以一小时决策截止时间为界。

阈值实验单独用预测余量低于候选物理阈值作为开关。选择规则是校准段最多允许比 0 MW 多一次误报，在此条件下优先捕获更多真实紧缺。扩展实验加入 7 月 27 日至 8 月 2 日的独立前向回测，把历史校准中的真实紧缺时段从 1 个增加到 4 个。

### 结果

| 残差强度 | 日历 embedding 的 9 月验证误差 | 日内谐波的 9 月验证误差 |
| ---: | ---: | ---: |
| 0 | **0.118955** | **0.118955** |
| 0.25 | 0.119940 | 0.119497 |
| 0.50 | 0.121864 | 0.120820 |
| 1.00 | 0.127804 | 0.125784 |

表中误差是四个市场等权平均的普通时段 MAE，各市场先除以自身训练 IQR。谐波版本比相同强度的 embedding 更接近基线，两种分支最终都选了强度 0。7 月和 9 月合并校准中，0 MW 命中 0/4、误报 0 个，+25 MW 命中 0/4、误报 1 个，+100 MW 命中 1/4、误报 4 个。所选阈值为 0 MW。

因此，两项修改在 10 月的正式对照中都返回原 TCN 预测。四市场整体 MAE 分别为 **17.121、2.646、5.773、6.309**，尖峰 MAE 分别为 **311.683、95.469、221.605、237.948**。紧缺开关命中 23/26，误报 2 个。这里的原 TCN 使用独立的 9 月 16–22 日检查点选择区间，各候选均使用同一个检查点作对照。

### 复现

在 `price_forecasting` 目录用支持 CUDA 的 Python 执行。所有实验输出保存在 `outputs/calendar_residual/`。

```powershell
python shared_train.py --device cuda --backtest-only --calendar-fusion baseline --validation-start 2026-08-24 --test-start 2026-09-01 --test-end 2026-09-16 --run-name calendar_residual/early_base
python shared_train.py --device cuda --backtest-only --calendar-fusion baseline --validation-start 2026-09-16 --test-start 2026-09-23 --test-end 2026-11-01 --run-name calendar_residual/late_base
python shared_train.py --device cuda --backtest-only --calendar-fusion baseline --validation-start 2026-07-20 --test-start 2026-07-27 --test-end 2026-08-03 --run-name calendar_residual/july_margin
python -m experiments.calendar_residual --device cuda
python -m experiments.calendar_residual --device cuda --residual-encoding harmonic --include-july-margin
```

生成的波形包括 9 月验证期的完整候选残差、10 月普通时段，以及 10 月 12–13 日的紧缺尖峰。

## 7. 日历只用于条件调制

**10 月回测中，纯 AdaLN 的 Energy 整体 MAE 为 15.295，低于无日历 TCN 的 16.330，降幅为 6.3%。** 普通时段 MAE 降低 11.2%。纯 FiLM 的 Energy 尖峰 MAE 最低，为 302.379。三个辅助市场与无日历对照接近。

### 模型架构与张量维度

**先看一个目标半小时。** 模型读入历史和目标时段的供需预测、目标时钟、Energy 的临近更新，然后一次前向计算得到两类预测：**四个市场价格**和**一个系统容量余量**。第五个头对应 `raw_capacity_margin_mw` 的监督目标。负荷预测和净需求预测都属于 10 个供需输入。

下图是首轮 Energy 整体 MAE 最低的 **`adaln_only`** 完整架构。训练、回测和推理共用同一套网络结构。图中蓝线表示供需数据，紫线表示目标时间条件，橙线表示 Energy 的 0.5h 更新。当前一键默认配置仍为 `baseline`。

![AdaLN-only 共享 TCN 的完整架构，从预测版本对齐和日历条件到五个头、紧缺切换和输出](../figures/calendar_conditioning/adaln_shared_tcn_pipeline.png)

[可缩放矢量图 SVG](../figures/calendar_conditioning/adaln_shared_tcn_pipeline.svg) · [绘图源码](../figures/plot_adaln_pipeline.py)

| 步骤 | 张量形状 | 内容 |
| --- | --- | --- |
| 历史及目标时段供需 | `[B, 48, 10]` 和 `[B, 10]` | 每个时段用 3h、2h、1h 三版负荷、太阳能和已知停机量，再加 1h 净需求 |
| 共享 TCN | `[B, 48, 10] → [B, 32]` | 卷积前转置为 `[B, 10, 48]`，取 32 通道序列的最后一步 |
| 目标时间编码 | `[B, 2] → [B, 6]` | 48 个半小时时段各有 4 维 embedding，7 个星期类别各有 2 维 embedding |
| 条件投影 | `[B, 6] → [B, 64]` | 拆成 `gamma` 和 `beta`，各为 `[B, 32]`，对历史表示逐通道调节 |
| 拼接与输出 | `[B, 32] + [B, 10] → [B, 42]` | 各预测头共享该向量，Energy 再接 6 维 0.5h 更新。神经网络输出 `[B, 5]`，最终价格输出 `[B, 4]` |

#### 输入如何分路

供需主路的每一行都按下面的顺序组装。括号内编号和架构图一致，3h、2h、1h 是**同一个目标时段**的三个预测版本。

| 供需量 | 3h 发布版 | 2h 发布版 | 1h 发布版 |
| --- | --- | --- | --- |
| 负荷预测 | ① `forecast_load_mw_3h` | ② `forecast_load_mw_2h` | ③ `forecast_load_mw_1h` |
| 太阳能发电预测 | ④ `forecast_solar_mw_3h` | ⑤ `forecast_solar_mw_2h` | ⑥ `forecast_solar_mw_1h` |
| 已知停机量 | ⑦ `known_outage_mw_at_issue_3h` | ⑧ `known_outage_mw_at_issue_2h` | ⑨ `known_outage_mw_at_issue_1h` |
| 净需求预测 |  |  | ⑩ `forecast_net_demand_mw`，等于 ③ 减 ⑥ |

1. **供需主路。** 原始预测按新加坡时间的目标时段对齐。目标前的 48 行各含上述 10 列，组成 `[B, 48, 10]` 并进入 TCN。这 48 行存放的是各时段先前发布的预测和已知停机量。例如 18:30 的最后一个历史行对应 18:00，其 1h 版已经在 17:00 发布。目标行自己的 10 列组成 `[B, 10]`，从旁路直接送到拼接层。
2. **时间条件路。** 从目标时段取得整数编号 `slot = 2 × hour + minute // 30`，另取星期编号 `weekday`。例如周一 18:30 对应 `[37, 0]`。两张 embedding 表分别查出 4 维和 2 维向量，拼成 6 维，再由线性层生成各 32 维的 `gamma` 和 `beta`。日历只从这一处进入 AdaLN。
3. **Energy 更新路。** 取目标时段 0.5h 发布的负荷、太阳能、停机量，再计算三项相对 1h 版本的变化。六个数只接入 Energy 头。以 18:30 为例，供需主路用 15:30、16:30、17:30 发布的目标预测。Energy 额外接收 18:00 的更新。 [供需特征](../forecast_data.py#L75) · [日历编号](../forecast_data.py#L20) · [Energy 更新](../shared_train.py#L79)

#### 共享编码器、AdaLN 与五个输出头

TCN 将 `[B, 48, 10]` 转置为 `[B, 10, 48]`。四个残差块的 dilation 依次为 1、2、4、8，每个块有两次因果卷积。卷积核长 3，步幅 1，每次在左侧填充 `2 × dilation`，维持 48 步长度。第一次卷积将通道从 10 扩到 32，后续保持 32。每次卷积后使用 ReLU 和 0.1 dropout，再与残差路径相加并使用 ReLU。第一块的残差路径用 1×1 卷积对齐通道，后续块用恒等映射。

编码器取最后一个历史位置，得到 32 维表示 `h`。AdaLN 的数据流有两条。

1. **供需表示 → LayerNorm。** 对同一个样本的 32 个通道减去该样本的通道均值，再除以其通道标准差。结果仍是 32 维。
2. **目标时间 → 缩放和偏移。** 6 维时间向量通过 `Linear(6, 64)`，前 32 维是 `gamma`，后 32 维是 `beta`。对第 `j` 个通道，`h_cal[j] = (1 + gamma[j]) × LayerNorm(h)[j] + beta[j]`。因此同一组供需信号在不同时段可以有不同的表示。最终参与拼接的是调节后的 32 维供需表示。

调节后的 32 维与目标供需的 10 维拼接，得到所有输出头共享的 **42 维**表示。五个头都在同一次前向计算中预测相同的目标时段。

| 输出类型 | 头 | 输出形状和用途 |
| --- | --- | --- |
| **① 四个市场价格** | Energy 额外接收 6 个 0.5h 特征，走 **48 → 16 → 1**。Primary、Contingency、Regulation 各走 **42 → 16 → 1**。 | 四个头合成 `[B, 4]` 的基础价格，逆变换后供紧缺规则选择，最后导出四个市场价格。 |
| **② 一个系统容量余量** | 容量余量头走 **42 → 16 → 1**。 | `[B, 1]` 的辅助预测，逆变换回 **MW**。低于 0 MW 时触发紧缺价格规则。余量和触发标志同时保存在诊断表。 |

[残差块](../models/tcn.py#L12) · [条件层与前向计算](../models/tcn.py#L78)

#### 从训练输出到最终四个价格

- **数据变换。** 连续输入按训练折逐列做中位数和 IQR 缩放。四个价格分别缩放再做 `asinh`，容量余量只做中位数和 IQR 缩放。模型输出的四个价格通过 `sinh` 逆变换回市场单位。余量通过线性逆变换恢复为 MW。
- **联合训练。** 标签是四个实际出清价和 `raw_capacity_margin_mw`。AdamW 更新共享编码器、时间条件分支和五个预测头。损失是四个价格的平均 Huber 加上容量余量的 Huber。真实余量参与训练监督，推理时使用预测余量。
- **紧缺切换。** 预测余量达到或高于 0 MW 时，输出四个基础预测价。预测余量低于 0 MW 时，四个市场分别取训练折真实负余量时期的价格中位数。如果训练折没有负余量记录，规则保留基础预测价。固定中位数会产生波形中的平台，特别高的尖峰幅度可能被压低。
- **回测和导出。** 用 7 月至 9 月中旬训练、9 月后段验证选出的检查点预测 10 月。正式生成 11 月预测时用符合首个决策截止时间的 7–10 月历史标签重训同一架构，再读取 11 月预调度预测。导出 1,440 个半小时时段，每行含目标时间和四个最终价格。预测余量和触发标志写入诊断表。 [缩放实现](../forecast_data.py#L120) · [联合损失](../shared_train.py#L47) · [紧缺规则](../scarcity.py#L21) · [11 月流程](../shared_train.py#L139)

#### 与 FiLM 的区别和复现

| 模式 | 32 维历史表示如何进入拼接 | 日历入口 |
| --- | --- | --- |
| `market_only` | 直接使用 TCN 历史表示 `h` | 无 |
| `film_only` | `(1 + gamma) * h + beta` | 目标日历生成 `gamma` 和 `beta` |
| `adaln_only` | `(1 + gamma) * LayerNorm(h) + beta` | 目标日历生成 `gamma` 和 `beta` |

LayerNorm 在每个样本的 32 个通道上计算，内部的可训练仿射关闭。AdaLN 的缩放和偏移均来自时间分支。两个条件层的投影都从零初始化，所以 FiLM 起始时保留原历史表示，AdaLN 起始时给出标准化的历史表示。四市场价格与容量余量共用调制后的历史表示，最终都通过原有的输出流程生成。

可以把 `config.yaml` 的 `calendar_fusion` 改为 `film_only` 或 `adaln_only` 再运行 `run_forecast.py`。对照实验用独立结果目录。以下命令从 `price_forecasting` 运行。

```powershell
python -m figures.plot_adaln_pipeline
foreach ($mode in 'film_only','adaln_only','market_only','baseline') {
    python shared_train.py --device cuda --seed 42 --backtest-only --calendar-fusion $mode --run-name "calendar_only/$mode"
}
```

### GPU 回测结果

四组均用 RTX 4090、PyTorch 2.6.0+cu124 和种子 42 各训练一次。训练截至 9 月 15 日 22:30，验证从 9 月 16 日 00:00 至 9 月 30 日 22:30，回测覆盖 10 月全部 1,488 个半小时时段。普通时段为实际价格低于该市场训练 P99 的时段，尖峰为达到或超过 P99 的时段。误差均在逆变换后的原始价格单位计算，Energy 为 S$/MWh，辅助市场为 S$/MWh equivalent。 [回测指标 CSV](../outputs/calendar_only/metrics_comparison.csv)

| 市场 | 模式 | 整体 MAE | RMSE | 普通时段 MAE | 尖峰 MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Energy | 原 TCN | 18.052 | 73.490 | 9.579 | 350.344 |
| Energy | 无日历 TCN | 16.330 | 65.733 | 8.851 | 309.643 |
| Energy | 纯 FiLM | 16.085 | 65.130 | 8.785 | **302.379** |
| Energy | 纯 AdaLN | **15.295** | **63.379** | **7.857** | 306.982 |
| Primary | 原 TCN | 3.148 | 47.186 | 0.150 | 114.513 |
| Primary | 无日历 TCN | 2.644 | 43.082 | 0.146 | 95.451 |
| Primary | 纯 FiLM | 2.645 | 43.030 | 0.147 | 95.440 |
| Primary | 纯 AdaLN | 2.647 | 43.071 | 0.149 | 95.459 |
| Contingency | 原 TCN | 6.279 | 56.261 | 0.279 | 241.591 |
| Contingency | 无日历 TCN | 5.767 | 52.852 | 0.265 | 221.550 |
| Contingency | 纯 FiLM | 5.772 | 54.855 | 0.273 | 221.440 |
| Contingency | 纯 AdaLN | 5.770 | 52.875 | 0.269 | 221.526 |
| Regulation | 原 TCN | 6.829 | 58.453 | 0.427 | 257.874 |
| Regulation | 无日历 TCN | 6.291 | 55.251 | 0.390 | 237.698 |
| Regulation | 纯 FiLM | 6.297 | 57.130 | 0.401 | 237.515 |
| Regulation | 纯 AdaLN | 6.295 | 55.267 | 0.395 | 237.662 |

| 模式 | 负余量命中 | 误报时段 | GPU 训练用时 |
| --- | ---: | ---: | ---: |
| 原 TCN | 20/26 | 0 | 32.8 秒 |
| 无日历 TCN | 23/26 | 2 | 49.7 秒 |
| 纯 FiLM | 22/26 | 1 | 39.7 秒 |
| 纯 AdaLN | 21/26 | 0 | 40.3 秒 |

无日历 TCN、纯 FiLM 和纯 AdaLN 都使用相同的 10 个供需输入，因此这个对照能观察加入条件模块后的误差变化。AdaLN 同时加入了通道归一化和日历调制，本次单种子实验无法估计两者各自的贡献。两个条件版本均通过一次单轮 GPU 重训和 11 月 1,440 行导出检查。当前默认仍采用原 TCN。

### 四市场预测波形

**10 月 1–4 日普通时段。** 黑线为实际价格。灰色代表无日历对照，蓝绿色代表纯 FiLM，橙色代表纯 AdaLN，紫色代表原 TCN。普通 Energy 曲线的整体差异以表中的普通时段 MAE 为准，该指标覆盖整个 10 月。

![10 月 1–4 日普通时段的四市场实际价格与四组模型预测](../figures/calendar_conditioning/ordinary_waveforms.png)

**10 月 12–13 日尖峰放大图。** 图中 10 月 12 日约 14:00 的孤立尖峰在四组预测中都仍有漏报。持续紧缺时，开关使用训练折的紧缺价格中位数，因此预测曲线会出现固定平台。例如 Contingency 的预测平台约为 765，图中持续高位的实际价格一度达到约 1,000。

![10 月 12–13 日四市场尖峰，显示预测的漏报和紧缺价格平台](../figures/calendar_conditioning/spike_waveforms.png)

## 参考论文

Wagner 等在电价模型中把日历类别编码后与可再生能源预测拼接。这里将论文的小时类别扩展成 48 个半小时时段，并在共享 TCN 的价格头前融合。FiLM 的缩放和偏移取自 Perez 等的通用条件调制机制。 [Wagner 等，§3 和图 6](https://arxiv.org/pdf/2007.13530#page=11) · [Perez 等，FiLM](https://arxiv.org/abs/1709.07871)

AdaLN 借用了 DiT 中由条件向量生成 LayerNorm 缩放和偏移的做法。这里的条件是交易日历，调制对象是共享 TCN 的 32 维输出。 [Peebles 和 Xie，DiT，§3](https://arxiv.org/html/2212.09748#S3)
