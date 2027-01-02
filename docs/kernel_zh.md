# 六城 Kernel Field 实验

本页介绍分开预训练的入口 `kernel_experiment.py`。联合微调见[联合训练说明](joint_zh.md)。

各城市先训练 PPT-17 并保存验证集选出的本地模型。随后单独优化共享的 Kernel Field。两者没有联合反向传播。PPT-17 和 Kernel Field 的原始分数在验证和测试时融合。原来的 `main.py train`、十五城 Field 权重和参考分数保持原样。使用原项目 Python 环境、C++17 编译器和原始 Parquet 文件，无需安装新的运行依赖。

## 先选择评估设置

| 配置 | 用于推断的地点和用户统计 | 训练方式 |
|---|---|---|
| `configs/kernel_past.yaml` | 每 42 天更新一次全局统计。只用严格早于当前时间桶起点的观测，个人记忆另补到当前前缀最后一次签到之前 | 12 轮共享模型，所有城市融合 PPT-17 |
| `configs/kernel_offline.yaml` | 用完整 Train 建立离线索引，允许 Train 中的时间晚于待预测样本。其他轨迹的非训练记录限于已发生的个人历史和已发布的 SURD 快照 | 25 轮共享模型，所有城市融合 PPT-17 |

**两者的结果需分开汇报。** Massive-STEPS 的训练和测试轨迹在日历时间上交错。离线索引可以访问用户在较晚训练轨迹上的偏好和转移，不适用于模拟当时上线时的可见信息。两套配置还使用不同的训练抽样步长和轮数，分数差异不能单独归因于时间范围。两者均使用固定 Train 词表和仅在 Train 上优化的权重。时间对照约束的是推断时的动态统计，并未按每个历史时点重新训练权重。

## 融合公式

Kernel 实验直接调用 `surdpoi/evaluation.py` 中原有的 `mix()`。使用同一份 PPT-17 分数和新 Kernel Field 的基础质量及残差。原来的 Field 不会再次叠加。

```text
score(q, p) = α × PPT17(q, p) + β × log mass_kernel(p) + delta_kernel(q, p)
α > 0, β = 1, γ = 0
```

β 仅作用于对数基础质量。Kernel 分支沿用初版的固定 β。原版 `main.py` 仍可搜索不同的 β，原有的 Field Only 对照单独标注，不参与完整模型的参数选择。PPT-17 内部的神经分数标准化与 16 项统计权重照常使用。

## 运行与复核

从项目根目录执行。两种设置各自有独立的配置。未指定配置时使用历史对照。

```bash
python kernel_experiment.py --config configs/kernel_offline.yaml --device cpu --out results
python kernel_experiment.py --config configs/kernel_past.yaml --device cpu --out results
```

- 训练参数和各城抽样步长写在上述 YAML。每个城市的 PPT-17 沿用 `configs/base.yaml` 和 `configs/cities/`。每个 `stride` 中的城市必须显式配置非空 `ppt_grid`。新增或删除城市时同步修改这两处。默认网格为 [0.1, 0.2, 0.35, 0.5, 1.0]。零、负数、非有限数和重复值均会触发错误。
- `--fit-only` 完成训练、验证和权重选择后停止。原项目的数据下载器会校验各分区文件，但训练和验证的事件缓存分别只使用 Train 和 Train + Validation。
- `--cities istanbul` 限定测试输出，不改变共享训练群体。已有权重时只需加载该城市的数据。`--data` 可以指定已有的原始数据目录，默认是 `replay_data`。可指定单卡 `--device cuda:0`，原生统计在 CPU 上执行。复现实验建议使用 CPU。
- 把下面的 `RUN` 换成命令打印的共享目录。复查现有预测不需要 GPU、原始数据和重训。重新推断需要原始数据。只加载可信的模型权重。

```bash
python kernel_experiment.py --audit results/_shared/RUN
python kernel_experiment.py --checkpoint results/_shared/RUN/kernel.pt --cities istanbul --out results
```

## 迁移上次的 Kernel 权重

旧的 `kernel.pt` 有的城市没有 PPT-17，直接重放会被拒绝。可以锁定原先按验证集选好的 Kernel 轮次，复用原有 PPT-17，并从原仓库的训练目录为缺失的城市加载 PPT-17。迁移只在验证集重选正的 α，不读取旧的测试排名。原来的结果目录不会被改写。

例如上次离线版本缺少三个大城市的 PPT-17，可从服务器训练目录加载。该目录下各城应保留 `best.pt`、`effective.json` 和 `epochs.json`。若用的是迁移前的 past 版本，需要补齐全部六城。

```bash
python kernel_experiment.py --recalibrate kernel_runs/offline \
  --ppt-from runs/gpu-extra-20261227-170219 --out results
```

迁移后的 `epochs.csv` 保留各训练轮次的损失，Kernel 验证指标只显示重新评估的固定轮次。新训练的完整验证记录按 YAML 中的 `validate_at` 输出。PPT-17 打分矩阵可达数 GiB，临时文件放在运行缓存中，推断结束后释放。验证和测试均对全词表打分。

## 看哪些结果

在 `results/summary.md` 或 `results/summary.csv` 找到城市和 run ID，按 `kernel_offline` 与 `kernel_past` 区分。每座城市的 `metrics.csv` 包含测试百分数及相对论文 STHGCN 的百分点差。查看 `report.json` 可获得命中数、分母、选择的轮次和融合权重。`epochs.csv` 中 kernel 行的 loss 和 train_n 是共享训练的统计，验证指标属于本城。未验证的轮次保留空值。`epochs.json` 包含完整的验证网格。`predictions.npz` 保存 Top-5、标签、查询索引及词表。共享目录的 `kernel.pt` 包含已选权重、完整训练记录和配置。老的四分支审计器只适用于原模型。

## 评分与选择

每个可用 POI 的基础质量为 `0.025 + stops + 0.12 × arrivals + 0.015 × visits`。全词表分数由对数基础质量、稀疏残差和严格为正的系数乘以 PPT-17 分数 相加。残差网络使用 160 个地点、个人历史、转移和时空统计量，26 个已发布的 SURD 分量及对数基础质量。没有激活残差的 POI 仍参与归一化和排名。全量排序遇到相同分数时，优先选择更小的训练 POI ID。

离线训练按完整轨迹分五折，计算某条训练查询的离线索引时整折排除。已知前缀仍作为输入，当前目标的地点、时间和坐标不会传给核函数。对其他未纳入索引的轨迹，只使用严格早于前缀末尾的个人记录。历史对照中的终点要在至少一天没有观测到后续签到后才确认。Kernel 的 SURD 按前缀末尾时刻选取更早释放的快照。PPT-17 沿用原仓库的目标时间之前可见的动态历史，两个分支的历史截止点存在差异。

`stride` 只作用于按前缀时间排列的训练查询，训练索引不按此步长删减。各城按训练进度交错分批，按完整 softmax 优化。离线训练在第 16 轮开始前重置 AdamW 动量。仅在 `validate_at` 列出的轮次验证，按 Acc@1、NDCG@5、Acc@5 顺序比较。完全相同时保留先出现的配置。每个城市可选择不同的共享权重轮次。测试前冻结选择，测试结果不回传给选模逻辑。禁止将这里的六城结果与旧九城直接拼成同一次十五城运行。
