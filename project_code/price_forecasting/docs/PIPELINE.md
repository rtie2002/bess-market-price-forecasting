# 四市场价格预测管线（历史方案）

> Historical experiment. The separate-model training scripts were removed from the active project. To reproduce the old commands, use Git revision `a8688ec`. The current entry point is [run_forecast.py](../run_forecast.py).

**当前可运行的 TCN 管线请看 [TCN_PIPELINE.md](TCN_PIPELINE.md)。** 本页记录先前的传统模型实验设计；其中部分脚本已被清理，下面的旧命令不再适用。

本轮实现按交易时段提前 2 小时预测 Energy、Primary、Contingency 和 Regulation 的四个价格。每个时段同时输出四个超越训练期 P99 的概率估计。点预测供 bidding 模块使用，预警指标衡量极端事件发生的可能性。

## 代码入口

| 文件 | 职责 |
|---|---|
| [data.py](../data.py) | 读取预调度和价格 CSV，验证 SGT 时区、半小时时间轴、预测发行时点和训练标签截止时间。 |
| [features.py](../features.py) | 构造日历、净需求、历史预测窗口和稀缺度特征。审计历史报价快照并按发布时间向后匹配。 |
| [models.py](../models.py) | 季节性中位数、Ridge、HGB、共享与独立 MLP、P99 事件分类。 |
| [train.py](https://github.com/rtie2002/bess-market-price-forecasting/blob/a8688ec/project_code/price_forecasting/train.py) | 回测、锁定模型选择、重训、导出预测和模型。 |
| [evaluate.py](../evaluate.py) | 按市场计算 MAE、RMSE、偏差、高价幅度误差、事件误报与漏报、AP 和 Brier 分数。 |
| [predict.py](../predict.py) | 从保存的模型与预调度输入重新生成 11 月文件。 |

在项目根目录运行。训练机可将命令中的 `python` 换成 `& .\.venv\Scripts\python.exe`。训练输出目录应使用一个新名称。

```powershell
python project_code/price_forecasting/train.py --output project_code/price_forecasting/outputs/my_run
python project_code/price_forecasting/predict.py --model project_code/price_forecasting/outputs/my_run/model.joblib --output project_code/price_forecasting/outputs/my_run/november_replay.csv
```

### 特征与消融

| 组别 | 输入 | 对照 |
|---|---|---|
| 当前目标时段 | 官方负荷、太阳能、已知停机预测，净需求（负荷减太阳能），半小时编号、周末和周期编码 | `ridge_current` |
| 历史预调度窗口 | 净需求的 1、4、48 时段滞后，以及过去 4、48 点均值。每一项取该历史时段自身的同提前量预测版本 | `ridge_lags` 与 `ridge_current` |
| 稀缺代理 | 净需求加已知停机、停机占净需求比例、停机标志、净需求 1 与 4 时段变化 | `ridge_scarcity` 与 `ridge_lags` |
| 已发布报价 | 最近一个已发布的完整历史快照，按四类产品求报出 MW 与 MW 加权报价，计算按单机去重后的历史可用 MW，另带覆盖标记 | `hgb_offers` 与 `hgb_scarcity` |

共享 MLP 用同一行稀缺特征，结构为输入 → 64 ReLU → 32 ReLU → 四个线性输出。独立 MLP 为每个市场各拟合同样的 64/32 隐藏层和一个线性输出。两者统一用 Adam、80 epoch、batch 128 和训练折目标的中位数/IQR/asinh 变换。验证损失仅用于绘图。HGB 每市场一组直方图提升树，最多 15 叶、220 轮。HGB 和 Ridge 使用同一目标变换，评价时逆变换为价格原单位。

P99 风险由四个逻辑回归估计。每个市场用对应训练折的 P99 给历史样本打标签，使用同一组稀缺特征。预警概率门槛预设为 0.15。比较模型 `p99_mixture` 用风险概率混合 HGB 点值与该市场训练折尖峰的中位数，检验抬高价格预测是否值得。概率估计的可信度由 AP、Brier、精确率和召回率约束，样本稀少时应保留不确定性。

### 预测时点与泄漏审计

- 训练和 11 月预测的输入均从白名单读取。实际负荷、实际出清价、容量裕度、评估期标签和未来预测版本都在输入白名单之外。
- 时间轴排序后才生成滞后和滚动项，并断言历史预测的发行时间不迟于本行的决策时间。训练入口实测反转输入顺序，以及截去 9 月某一决策时间之后的数据，对此前特征的输出应完全一致。
- 报价按文件的原始发布时间向后匹配。时段编号错位或重复键冲突整组剔除，数量不完整的快照也剔除。报价审计保留发布与历史交割时段，统计覆盖量。
- 以每折第一笔预测的 `asof` 为模型拟合截止。默认假设价格标签在交易结束时可用，原始文件没有标签发布时间。可用 `--label-delay-minutes 60` 加做延迟情景。历史真实价格也没有被用作逐行特征。
- 8 月、9 月是开发折。每市场 MAE 除以同折季节中位数 MAE 后等权平均并锁定模型，再报告已经在前轮诊断中查看过的 10 月。11 月无标签。

### 文献与本项目的对应

| 来源 | 论文方法与本项目实现 |
|---|---|
| [Lago et al., 2021, Applied Energy](https://arxiv.org/abs/2008.08004) | 公平评估、强基线和较长样本。此处用相同时间折、统一的相对 MAE 和完整预测文件，回测长度受竞赛数据限制。 |
| [Lago, De Ridder & De Schutter, 2018, Applied Energy](https://repository.tudelft.nl/record/uuid%3A801b15f0-41e0-4209-be51-f09bc1a4ce93) | 用前馈网络与传统方法比较。此处以小型共享 MLP 和独立 MLP 检验四个产品共享表示的价值。层宽、半小时粒度和四价输出是本项目选择。 |
| [Olivares et al., 2023, IJF](https://arxiv.org/abs/2104.05522) | 将外生预测用于电价预测。此处借鉴预测负荷与可再生能源的输入口径，使用本地可见版本与因果窗口。实现的网络是 MLP。 |
| [Sai et al., 2023, Applied Energy](https://www.sciencedirect.com/science/article/pii/S0306261923013533) | 研究新加坡短期 Energy、Regulation 和提升树。此处用 sklearn HGB 做树模型对照并扩大到四价。论文采用 XGBoost。 |
| [Kraft, Keles & Fichtner, 2020, Journal of Forecasting](https://publikationen.bibliothek.kit.edu/1000118467) | 以供给条件与负荷相关变量预测欧洲 FCR。此处以滞后报价与历史机组可用量作消融，市场产品和定价机制不同。 |
| [Mascarenhas et al., 2026, Applied Energy](https://www.sciencedirect.com/science/article/pii/S0306261925018070) | 按市场数据的可见时间构建跨市场输入并检查极端价格。本项目将同一原则用于延迟报价的发布时间。 |
| [Forecasting the occurrence of extreme electricity prices, Energy 2022](https://www.sciencedirect.com/science/article/pii/S0360544222003206) | 用负荷和容量相关变量构造极端价的逻辑回归。此处按各市场训练 P99 定义事件，净需求加已知停机是竞赛数据可构造的代理。 |

每次运行生成 `training.log`、`audit.json`、模型选择表、逐时段预测、四市场指标、训练曲线及 10 月和尖峰日价格曲线。定量结论见 [实验日志](../../../EXPERIMENT_LOG.md)。
