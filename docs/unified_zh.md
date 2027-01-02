# 统一十五城的 PPT-17 + Kernel + Joint 实验

## 一条命令运行

使用已安装项目依赖的环境，从仓库根目录运行。首次安装可执行 `bash setup.sh cuda`，随后执行 `source .venv-paper-cu126/bin/activate`。

```bash
CUDA_VISIBLE_DEVICES=0 python main.py unified --device cuda:0
```

默认加载 [configs/unified.yaml](../configs/unified.yaml)，使用数据源清单中的全部 15 城。无需六城权重、原版 Field 权重或旧的结果目录。指定 `--data /path/to/parquet` 可复用已有数据文件，缺失文件会自动下载并检查指纹。数据目录默认是 `replay_data`。

```bash
# 只检查训练方案和城市名单，不下载、不训练、不创建结果目录
python main.py unified --plan

# 如果要比较完整 Train 索引，单独运行同一结构的 offline 实验
CUDA_VISIBLE_DEVICES=0 python main.py unified --protocol offline --device cuda:0

# 小规模代码检查。共享预训练和本地训练都只用这两个城市
python main.py unified --cities beijing tokyo --device cpu --out results-smoke
```

`main.py train` 保留原版 Field 流程。`kernel_experiment.py` 和 `joint_kernel.py` 保留早先实验的入口。运行统一版时只调用 `main.py unified`，不要先运行旧入口。若用了 `--cities`，共享 Kernel 的训练范围也随之改变，多个子集的分数不能拼成一轮十五城实验。

## 每城执行同一规则

1. **共享 Kernel 预训练。** 缺省用 15 城合计 665,555 个有效训练查询，按前缀时间生成特征并交错读取城市批次。训练 12 轮，所有城市都从第 12 轮同一个检查点出发。没有逐城挑选共享模型轮次。
2. **本地 PPT-17。** 每城从头训练 Dynamic PPT-17 两轮。采用双侧 SURD 路由与相同的训练超参数。保留各城市词表、历史和数据元信息，忽略旧版城市 YAML 中的 Warm 模式及超参数覆盖。PPT 预训练按原有规则取验证集三项指标之和最高的轮次，同分优先 Acc@1。
3. **校准正系数。** 只在本城验证集上从相同的正数网格中选择 α，β 固定为 1。按 Acc@1、NDCG@5、Acc@5 顺序比较。所有评估均使用完整词表。
4. **强制联合微调。** 每城独立复制共享 Kernel，和本城 PPT-17 一同训练 3 轮。两个网络必须都发生参数变化。每城只在第 1 到第 3 个联合轮次中按同一验证规则择优。完全相同时取较早轮次。即使联合模型低于初始化的验证分数，最终仍使用联合模型。各城共享初始化和训练规则，微调后权重可不同。
5. **锁定后测试。** 所有城市完成选择并写入 `frozen.json` 后才开始测试推断。通过查询、标签、词表、Top-5、损失和模型权重核对后发布成绩。默认全量测试共 171,568 条查询。按城市等权计算宏平均。

完整分数为 `α × PPT17 + log(mass) + KernelMLP(x)`。保留原版 `mix()`，没有稀疏修正的地点也参加全词表 softmax。联合损失为 `CE(融合分数) + 0.2 × CE(PPT17) + 0.1 × (US + Red)`。条件统计、SURD 快照和 α 在微调阶段固定。两支的可训练参数都接受融合分数的梯度。

**时间范围。** 默认 `past` 的 Kernel 每 42 天更新一次历史快照，个人历史随前缀更新。PPT-17 依照原实现使用目标时间之前的历史，两支的历史截止点不同。可选的 `offline` 在预训练和联合训练时按完整轨迹做五折交叉拟合，验证与测试时使用完整 Train 索引，可能包含晚于查询的训练事件。不得按城市挑选两个协议。两种协议分别记录和汇总。

**资源。** 训练顺序为单设备串行。共享训练特征分批暂存到磁盘，联合训练的 int8 特征使用磁盘映射。临时目录位于输出根目录的 `_shared/cache` 中。请在本地 SSD 预留空间。默认两个 stride 都为 1。调大 stride 只对相应阶段的训练查询等距抽样，PPT 单独预训练、验证和测试均保持全量。所有城市使用同一设置。

## 输出与恢复

先看 `results/summary.md` 或 `results/summary.csv` 的 `all15` 行，按运行编号和 `kernel_unified_past` 或 `kernel_unified_offline` 筛选。确认 15 个城市来自同一轮、同一协议和同一个 `shared_kernel_id`。单个城市的 `field_id` 是该城联合微调后的 Kernel 摘要。单城结果保存在 `results/<city>/<实验名和配置编号>/<运行编号>/`，同名城市链接也在共享目录下。

| 文件 | 用途 |
|---|---|
| `config.yaml`、`calibration.json` | 训练参数、正 α 网格、验证分数、实际选中的 α 和两支初始权重摘要 |
| `epochs.csv`、`epochs.json` | 共享 Kernel、Dynamic PPT、联合微调的逐轮损失与可用的验证指标。共享 Kernel 使用固定末轮，未做逐轮验证。JSON 中含三项联合损失 |
| `selection.json` | `selected_model` 固定为 joint，`improved_on_validation` 仅作诊断 |
| `joint.pt`、`predictions.npz` | 最佳联合轮次的两支权重及该模型的完整测试 Top-5 |
| `report.json`、`metrics.csv` | 最终成绩、样本量、论文 STHGCN 及百分点差 |

运行开始时打印的 `results/_shared/<运行编号>` 目录中，`unified.json` 保存统一方案，`shared/kernel.pt` 保存共享初始化，`frozen.json` 保存测试前的选择，`complete.json` 在全部城市通过核对后生成。移动目录时保留相对链接。将下面的 ID 替换为打印的运行编号。

```bash
CUDA_VISIBLE_DEVICES=0 python main.py unified --resume results/_shared/ID --device cuda:0
python audit_joint.py results/_shared/ID
python audit_joint.py results/_shared/ID --cities beijing --replay --device cpu
```

恢复沿用原目录、原设备和保存的方案。若数据不在默认位置，恢复时传入相同的 `--data`。共享预训练和 PPT-17 从已保存的轮次继续，未完成的城市联合阶段从原始初始化重跑。已完成的城市不会重新训练。第二条命令从预测重算指标，第三条命令还会重放指定城市的模型并比较 Top-5 摘要。跨设备重放可能有数值差异。
