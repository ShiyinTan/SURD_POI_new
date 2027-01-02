# SURD-POI 十五城实验

统一使用 PPT-17 + Kernel + Joint 时，请运行 `python main.py unified`。详见[统一十五城实验](unified_zh.md)。本页其余部分介绍原版 Field。

## 先把已有结果放入新目录

在项目根目录激活原有 Python 环境。下面的命令只核对、复制和汇总已有预测与日志，不训练模型，不移动旧文件。若服务器原目录有未提交的修改，可在新工作目录执行，将 `RUN` 改为旧目录的绝对路径。

```bash
RUN=runs/field15-eval-20261228-0038
python main.py import-run "$RUN" --name field15 --out results
```

打开 `results/summary.md`，或用表格软件打开 `results/summary.csv`。同一路径、实验名和预测内容再次导入时会沿用已有记录。论文基线、导入结果、新训练及重评结果在 `source` 列区分。导入只使用能从原始文件恢复的参数和训练日志，缺失项留空。保留原训练目录中的权重，以便续训或复用 Field。

## 配置和运行

Linux 环境需要 Python 3.12、C++17 编译器和 curl。初次安装可以运行 `bash setup.sh cuda`，然后 `source .venv-paper-cu126/bin/activate`。CPU 环境对应 `bash setup.sh cpu` 和 `source .venv-paper-cpu/bin/activate`。仓库包含原八城数据，其他文件缺失时自动按固定版本下载并校验。已有数据可通过 `--data` 指定。

| 操作 | 命令 |
|---|---|
| 预览东京最终参数，不训练 | `python main.py config --config configs/cities/tokyo.yaml` |
| 使用默认配置跑十五城 | `python main.py train --config configs/base.yaml` |
| 只训练东京本地模型 | `python main.py train --config configs/cities/tokyo.yaml` |
| 运行独立的东京调参实验 | `python main.py train --config configs/experiments/tokyo_lr.yaml` |
| 临时选择城市和设备 | `python main.py train --cities beijing tokyo --device cuda:0` |
| 从归档记录重建汇总 | `python main.py summary --out results` |

`configs/base.yaml` 设置运行目录、计算设备、种子、共享 Field、验证网格和本地模型默认参数。`configs/cities/<城市>.yaml` 只写该城的差异。城市文件单独传给 `--config` 时自动选中该城市。也可在 `configs/experiments/` 建立独立的实验文件。以下示例同时训练东京和北京，复用已完成的十五城 Field。

```yaml
run:
  name: lr-study
  output: results
  device: cuda:0
  cities: [tokyo, beijing]
  field_from: runs/gpu-extra-20261227-170219
  checkpoints: best_last
cities:
  tokyo:
    lr: 0.0005
    epochs: 12
  beijing:
    lambda_surd: 0.1
```

- 合并时，实验文件的 `defaults` 先更新全局默认值，其次应用逐城文件，最后应用实验文件的 `cities.<城市>`。命令行的运行参数优先级最高。`run.cities` 选择本地训练范围，`cities` 中的超参数不会自动筛选城市。
- YAML 中的相对路径以项目根目录为准，命令行路径以当前工作目录为准。`--out` 指向可反复使用的结果根目录。仅 `main.py report --out` 指向一个新的独立报告目录。
- 默认 `field_from: null`，即使指定一个本地城市，仍用十五城训练共享 Field。需要节约调参时间时，再指定一个完成训练的目录。会检查城市范围、种子、Field 轮数、每轮样本量及最后一轮权重。原八城 Field 无法替代十五城 Field。
- 若在新的 Git 工作目录操作，`field_from` 和 `data` 可设为原目录下对应的绝对路径。`eval` 从 checkpoint 读取模型参数和验证网格。`resume` 从原训练记录恢复配置。

## 数据目录和训练日志

新实验写入 `results/<城市>/<实验名>-<配置编号>/<运行编号>/`。同一配置每次运行都分配新编号。改变东京的局部学习率不会改变北京的配置编号。命令行会打印本次运行的共享目录。对新版十五城训练产生的单城配置，可将该目录下的 `config.yaml` 再传给 `python main.py train --config`，自动重跑该城并分配新的运行编号。更改超参数时建议另建实验文件，保留原配置快照。

| 文件 | 保存内容 |
|---|---|
| `config.yaml` | 该城实际使用的参数、Field 训练城市、验证网格和配置编号 |
| `epochs.csv` | 每轮立即更新。含阶段、训练损失、学习率、样本数、验证 Acc@1、Acc@5、NDCG@5、MRR、平均排名、耗时、峰值显存和选中轮次 |
| `metrics.csv` | 各分支的测试成绩、选中轮次及融合系数 |
| `validation.json`、`ablation_validation.json` | 完整验证网格与选参结果 |
| `predictions.npz`、`report.json` | 测试标签、查询编号、词表、四组 Top-5 及校验摘要 |
| `best.pt`、`checkpoints/` | 本地训练的最佳模型、最近一轮和恢复状态 |
| `record.json` | 通过评估后写入，供汇总表重建 |

共享目录为 `results/_shared/<运行编号>/`。其中 `shared/epochs.csv` 保存共享 Field 的逐轮训练损失。原协议仅在本地模型每轮评估验证集，所以 Field 的验证列留空。测试集仅用于最终评估。`field.pt`、`refit.pt`、运行环境和交互报告保存在共享目录。指向各城市的相对符号链接方便旧版工具读取。移动归档时请保留整个 `results` 目录和链接。

- `best_last` 是默认存储策略，每个训练阶段仅保留最佳和最新两份编号权重及用于恢复的 `last.pt`，逐轮指标全部保留。Field 取最后一轮。需要所有轮权重时指定 `checkpoints: all`。旧训练目录的权重保持不变。
- `summary.md` 和 `summary.csv` 位于城市目录同级。每完成一个城市就刷新，未完成结果不会提前加入。CSV 提供参数、运行编号、Field 标识和相对 STHGCN 的三项百分点差值。配置列和运行链接便于定位该次实验。
- 论文对照来自 [Massive-STEPS 表 10 和 11](https://arxiv.org/pdf/2505.11239#page=14)，在 `surdpoi/reference/baselines.csv` 中以百分数保存。原八城、新七城、十五城宏平均各自要求同一运行、同一分支和同一 Field 标识下的完整覆盖，每城等权。不会跨实验按测试集最优值拼表。

## 恢复训练和重评

将下列 `ID` 替换为命令行打印的运行编号。续训仅适用于未完成的训练。重评和审计可直接读取已完成的旧运行。

```bash
python main.py resume results/_shared/ID
python main.py eval results/_shared/ID --cities tokyo
python main.py report results/_shared/ID
python audit_surd15.py results/_shared/ID --scope found
```

针对已有的十五城复评存档，可以执行 `python audit_surd15.py "$RUN" --scope all --require-reference`。此选项还要求四组结果与存档的逐城三位小数一致，独立重训时省略。旧七城 `sthgcn` 缺失时按论文分数进行对照。

要使用旧八城和新七城各自的 `best.pt` 再次执行统一 Field 推理，可运行以下命令。它会核对十五城 Field 的 15 轮记录、每轮 665,555 个样本和最终权重。

```bash
python reeval_field15.py --old8 runs/gpu-20261227-163830 \
  --extra runs/gpu-extra-20261227-170219 --device cuda:0 --name reeval15
```

## 四组结果与对照

按验证集三项指标之和选择轮次及融合系数，同分先看 Acc@1，再保留最早的候选。先固定系数，再读取测试结果。训练、验证和测试分别使用对应阶段允许看到的历史，预测时只统计严格早于目标的事件，保留全部符合协议的 POI。

| 方法 | 计算方式 |
|---|---|
| PPT-17 | 仅使用城市模型得分 |
| Field 固定 β | α 为 0，β 取本城 Full 在验证集选出的值 |
| Field 独立选 β | α 为 0，在验证集从 0.8、1.0、1.2 中选择 β |
| Full | 仍从原 21 个正 α 组合中选择，两组 α 为 0 的对照不参与竞争 |

`surdpoi/reference/results.json` 保存十五城数据指纹、论文 STHGCN 分数以及用户报告的三位小数结果。实际报告用预测重算，宏平均以城市为单位。`legacy8.json` 单独保存原八城 CPU 记录，便于比较 Top-5 是否逐条相同。

## 可选的 Field 消融

两种 Field Only 都仍然包含 SURD。要单独检验这 26 维输入的作用，可另跑以下命令。它只重训共享 Field，训练、验证和测试都将第 104 到 129 列（从 0 计）置零，其他输入、背景分数和模型维度不变。验证集独立选 β，单独保存新权重与排名，不训练 PPT-17。

```bash
python ablate_field.py --device cuda:0 --compare runs/field15-eval-20261228-0038 \
  --name field-no-surd
```

`--compare` 可以省略。指定后，共享目录中的 `metrics.csv` 和 `summary.json` 中的差值为保留 SURD 的 Field 独立选 β 分数减去屏蔽 SURD 后的分数，单位为百分点。
