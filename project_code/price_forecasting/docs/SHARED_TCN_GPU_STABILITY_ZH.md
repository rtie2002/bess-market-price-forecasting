# 共享 TCN 的 GPU 稳定性诊断

## 原有成绩基准

10 月共 1,488 个目标时段。下表是训练机上已保存的两次三模型合成结果，以及最新一次共享 CUDA 结果。

| 训练机 GPU 运行 | Energy 整体 / 尖峰 MAE | Primary 整体 MAE | Contingency 整体 MAE | Regulation 整体 MAE |
| --- | ---: | ---: | ---: | ---: |
| 旧三模型，较好的一轮 | 16.25 / 321.23 | 2.65 | 5.77 | 6.31 |
| 旧三模型，另一轮 | 17.17 / 360.90 | 3.65 | 6.77 | 7.30 |
| 共享模型，历史 GPU 运行 | 18.80 / 401.45 | 4.15 | 7.28 | 7.82 |

## 差异发生在训练或推理的哪一步？

本机 PyTorch 2.9.1 CPU 复跑得到同样的 **16.44124**。训练机使用 PyTorch 2.6.0+cu124，强制在这台机器重新用 CPU 训练，得到 **17.68164**。把原来 16.44 的权重加载到训练机的 CPU 和 GPU，两者都复现 **16.44124**，尖峰开关逐时段完全相同。差异出在重新训练产生的模型权重，不能归因于在 GPU 上应用同一套模型。

| 10 月 Energy 诊断 | 整体 MAE | 普通时段 MAE | 尖峰 MAE |
| --- | ---: | ---: | ---: |
| 原本机 CPU 权重 | 16.44 | 9.41 | 292.35 |
| 历史训练机 GPU 权重 | 18.80 | 9.04 | 401.45 |
| GPU 基础价格 + CPU 尖峰判断 | 16.42 | 9.04 | 305.73 |

最后一行是同一份 October 数据上的定位实验。它单独替换尖峰开关，同时保留 GPU 的基础价格，说明 **0 MW 开关解释了该次回测的大部分差距**。共享 CPU 权重触发了 23 个真实负余量时段，有 1 次误报；该 GPU 版本触发了 18 个且无误报。

训练折有 3,646 行，其中只有 **6 行负余量**，718 行的验证折有 **0 行负余量**，10 月有 **26 行**。当前验证按联合 Huber loss 选择 checkpoint，可以评估普通时段的平均误差，但验证集缺少真实尖峰事件，无法直接评估漏检。

## 同机 CUDA 重跑与损失函数对照

实验固定 RTX 4090、PyTorch 2.6.0+cu124、原有日期切分、特征和 0 MW 切换规则。近零加权只修改训练损失，权重为 `1 + exp(-abs(真实余量 MW) / 300)`。验证损失继续使用原来的未加权联合 Huber loss。所有新训练都在 CUDA 上完成。

| CUDA 运行 | Energy 整体 / 尖峰 MAE | Primary | Contingency | Regulation | 检出 / 误报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 种子 42，未加权复跑 | 16.24 / 299.98 | 2.15 | 5.28 | 5.83 | 22/26 / 0 |
| 种子 7，未加权 | 16.97 / 319.68 | 2.15 | 5.28 | 5.82 | 22/26 / 0 |
| 种子 42，近零加权 | 18.04 / 363.92 | 3.64 | 6.76 | 7.31 | 19/26 / 0 |
| 种子 7，近零加权 | 16.73 / 296.79 | 2.15 | 5.28 | 5.81 | 22/26 / 0 |

历史 GPU 运行和种子 42 复跑使用相同默认种子，都选到第 42 个 epoch，Energy MAE 依然从 18.80 变到 16.24。说明在这一环境中，固定种子与选中 epoch 仍不足以保证逐时段尖峰一致。确定性 CUDA 试跑执行明显更慢，在得到完整回测前停止，因而没有验证它的成绩或完整运行成本。

近零加权对两个种子的结果方向不一致，暂不进入默认训练。下一轮应先用整场事件留出的滚动折来选择 checkpoint，再测试单次训练的权重平均能否减少余量在 0 MW 附近抖动。这两步需要用相同划分和多个 GPU 种子比较，10 月只作展示。

## 新一轮配对比较：三模型与共享模型

在同一台 RTX 4090 上预先指定种子 **11、27、99**。每个种子从头训练一次三模型方案和一次共享方案，不加载既有模型。两边使用原来的训练和验证切分口径、相同的 1,488 个十月目标时段、相同的逐市场 P99 阈值和 0 MW 切换。三模型内部保留 0.5h 价格模型和 1h 模型原有的标签可用边界。计时包含该方案的训练、验证、导出回测预测与子进程启动，不包含 11 月重训或绘图。

在训练机的 `project_code/price_forecasting` 目录运行 `python -m experiments.paired_gpu_comparison`。脚本将结果写到 `outputs/paired_gpu_comparison`。运行 `python -m experiments.plot_paired_gpu_comparison` 生成比较图和每个种子的 10 月 13 日波形。

| 市场 | 分开：整体 MAE | 共享：整体 MAE | 分开：尖峰 MAE | 共享：尖峰 MAE |
| --- | ---: | ---: | ---: | ---: |
| Energy | **16.00** | 16.11 | 313.12 | **288.68** |
| Primary | 2.65 | **2.15** | 95.49 | **76.43** |
| Contingency | 5.78 | **5.27** | 221.64 | **201.60** |
| Regulation | 6.31 | **5.81** | 237.89 | **217.93** |

Energy 的分开 / 共享 MAE 在种子 11 为 **15.915 / 15.770**，种子 27 为 **16.663 / 16.659**，种子 99 为 **15.412 / 15.912**。因此分开版在 Energy 的三轮平均上领先 **0.12 S$/MWh**，但逐种子并非一致。共享版的四个市场尖峰 MAE 都更低。三轮共 78 个负余量判断机会，分开版检出 67 次、误报 4 次，共享版检出 69 次、误报 3 次；这是对同一批 26 个 10 月时段的重复预测。

分开版平均用时 **101.9 秒**，共享版 **47.2 秒**，共享版约少用 **54%** 时间。在这三组配对回测中，共享版更适合同时重视四市场、尖峰与训练成本的目标。只优化 Energy 整体 MAE 时，分开版的平均值略低。三个种子共用同一个 10 月，不能用于证明跨月份泛化。

[配对分数](../outputs/paired_gpu_comparison/paired_metrics.csv) · [均值和标准差](../outputs/paired_gpu_comparison/mean_and_std.csv) · [配对图](../outputs/paired_gpu_comparison/paired_mae.png) · [种子 11 波形](../outputs/paired_gpu_comparison/seed_11_october_13.png) · [种子 27 波形](../outputs/paired_gpu_comparison/seed_27_october_13.png) · [种子 99 波形](../outputs/paired_gpu_comparison/seed_99_october_13.png)

## 训练稳定性：初始化、权重平均与 checkpoint 选择

需要分别评估三件事：相同设置能否复现一次训练，不同种子能否得到接近的尖峰表现，以及整场未见事件能否预测。原 CPU 权重在训练机 CUDA 推理时复现了 16.44，支持将本次差异定位到训练产生的权重。确定性模式用于复现排查。固定 PyTorch、CUDA、cuDNN、设备、种子和数据顺序有助于比较，但固定 seed 并不保证默认 CUDA 算法可复现，也不保证模型能泛化。部署时保存和复用已经过评估的 checkpoint、缩放参数、输入列顺序和尖峰阈值。 [PyTorch 2.6 可复现性说明](https://docs.pytorch.org/docs/2.6/notes/randomness.html)

### Kaiming 是对照项

当前 TCN 中的 `Conv1d` 和 `Linear` 使用 PyTorch 自带的初始化。2.6.0 源码确实调用 `kaiming_uniform_`，但用的是 `a=sqrt(5)`。这个默认调用相当于从 `[-1/sqrt(fan_in), +1/sqrt(fan_in)]` 采样，和显式为 ReLU 配置的 He 初始化有区别。Kaiming 控制训练开始时各层信号的尺度，现有回测未显示训练发散。它是否改善最终尖峰表现仍需实测。较干净的对照是只对紧接 ReLU 的卷积和隐藏线性层应用 `kaiming_normal_(..., mode="fan_in", nonlinearity="relu")`，回归输出层保留原初始化。 [He 等人的 ICCV 论文](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html) · [PyTorch 2.6 卷积源码](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/conv.py) · [线性层源码](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/linear.py)

### 优先验证的变化

1. **先补时间验证。** 用历史事件建立按时间向前的整场留出折，checkpoint、阈值和任何超参数都只从更早的数据确定。完整事件作为验证单位，普通时段误报也单独记录。9 月验证折没有负余量，当前的联合 Huber 最小值主要衡量普通时段误差。10 月已经反复用于诊断，不能再视为一次从未看过的最终评估。 [Lago 等人，Applied Energy 电价预测基准](https://research.tudelft.nl/en/publications/forecasting-day-ahead-electricity-prices-a-review-of-state-of-the)
2. **先在同一条 GPU 训练轨迹里比较 EMA。** 保留当前 AdamW、初始化和损失。在训练更新后维护一套指数平均权重，与普通 checkpoint 在相同种子、相同留出事件上比较。EMA 只导出一套权重，推理仍用一个 TCN。初始对照可预定每次 optimizer update 用 `beta=0.99`，充分预热后开始；0.99 在此只是实验设置，按 epoch 更新时不能沿用相同含义。SWA 是另一种权重平均方案，可以晚一步单独测试。 [EMA 研究，TMLR](https://mlanthology.org/tmlr/2024/moralesbrotons2024tmlr-exponential/) · [SWA 原论文](https://proceedings.mlr.press/r16/izmailov18a.html) · [PyTorch AveragedModel](https://docs.pytorch.org/docs/main/generated/torch.optim.swa_utils.AveragedModel.html)
3. **再看两个任务是否拉扯共享层。** 当前用四价的平均 Huber 与余量 Huber 等权相加。损失等权并不保证共享层的两组梯度幅度相等。记录这两组梯度的范数与余弦相似度。如果幅度长期失衡，再试 GradNorm；如果在关键训练批次里经常方向相反，再试 PCGrad。单次或少量负余弦不能证明梯度冲突是本项目漏检的原因。 [GradNorm 原论文](https://proceedings.mlr.press/v80/chen18a.html) · [PCGrad 原论文](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
4. **单独处理 0 MW 附近的不确定性。** 如果 EMA 仍在接近 0 MW 时反复翻转，可以加入余量分位数头或单独输出紧缺风险，先用历史留出事件验证校准与误报。一旦需要把风险变成实际点价格或投标决策，按评价指标和错判成本选择策略。简单概率加权平均可能把极端尖峰压成中间价格。 [澳大利亚电价尖峰概率预测研究](https://doi.org/10.1016/j.ijforecast.2023.12.003)

每轮以相同 GPU 种子成对比较，记录市场 MAE、尖峰 MAE、负余量检出、误报、训练时间和种子间波动。先验证 EMA 能否降低波动或减少漏报，再改 Kaiming、损失权重或门控。显式 He 初始化和梯度修正在这套 BESS 模型上仍未测试。

## GPU 实测：同一条训练轨迹上的普通权重与 EMA

固定种子 11、27、99，在 RTX 4090 上每个种子训练一次共享 TCN。普通权重沿用原训练路径，EMA 在 5 个 epoch 预热后以 `beta=0.99` 每次优化器更新取一个平均。普通和 EMA 分别按原验证损失选 checkpoint；训练停止规则沿用普通权重，因此两者面对同一训练预算，没有使用 10 月选择 checkpoint。没有更改初始化、损失或 0 MW 切换规则。

| 市场 | 普通权重整体 MAE | EMA 整体 MAE | 普通权重尖峰 MAE | EMA 尖峰 MAE |
| --- | ---: | ---: | ---: | ---: |
| Energy | 17.14 | **16.64** | 331.86 | **315.96** |
| Primary | 2.98 | **2.65** | 108.18 | **95.47** |
| Contingency | 6.10 | **5.77** | 234.97 | **221.59** |
| Regulation | 6.64 | **6.30** | 251.24 | **237.85** |

Energy MAE 分别为种子 11 的 **17.60 → 17.70**、种子 27 的 **17.94 → 16.33**、种子 99 的 **15.89 → 15.89**。三次共 78 个负余量判断机会，检出从 **63/78** 上升到 **65/78**，误报两边均为 **2** 次。Energy 整体 MAE 的跨种子样本标准差从 **1.09 降到 0.94**，三个辅助服务的标准差均略升。平均改进主要来自种子 27，这批结果仍使用同一批 10 月样本。

保留 EMA 为实验选项，默认生产训练仍沿用普通权重。后续优先在按时间推进、整场紧缺事件留出的折上复测 EMA，而后再考虑调整默认设置。

```powershell
python project_code/price_forecasting/shared_train.py --backtest-only --device cuda --seed 27 --ema-decay 0.99 --run-name shared_gpu_ema_27
```

[指标表](../outputs/shared_gpu_ema_comparison/all_metrics.csv) · [三组对比图](../outputs/shared_gpu_ema_comparison/raw_vs_ema.png) · [种子 27 峰值日波形](../outputs/shared_gpu_ema_comparison/seed_27_october_13.png)
