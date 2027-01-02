# 统一模型，按城市选择训练超参

本实验以已完成的十五城 `past` 统一版为对照。训练和评估都使用相同的 PPT-17 Dynamic、双侧 SURD、Kernel、联合损失形式、时间策略、完整词表和测试样本。所有城市共用一份共享 Kernel 初始化，每个候选都会联合更新 PPT-17 和 Kernel 两支。β 固定为 1，α 始终为正。

## 单卡复用原实验

在仓库根目录激活原训练环境，选择一张空闲卡。以下命令以物理卡 2 为例。未传参数时，脚本只在 `results/unified15_past/_shared/` 下恰好有一个满足条件的已完成十五城实验时自动选择。

```bash
CUDA_VISIBLE_DEVICES=2 bash tools/tune_unified15.sh
```

若有多次旧实验，把下面的 ID 替换为本次对照的实际运行编号。若续跑，把 NEW_ID 替换为首次启动时打印的 Run 目录编号，保持设备和数据目录不变。以下命令分别用于开始和恢复，按需选一条。

```bash
BASE="$PWD/results/unified15_past/_shared/ID"
CUDA_VISIBLE_DEVICES=2 bash tools/tune_unified15.sh "$BASE"
CUDA_VISIBLE_DEVICES=2 RESUME="$PWD/results/unified15_tuned/_shared/NEW_ID" bash tools/tune_unified15.sh "$BASE"
```

可通过 DATA 和 OUT 环境变量指定 parquet 目录和新结果根目录。旧目录仅作读取。训练阶段只导入已核验的共享训练权重和方案，跳过 12 轮共享训练。三份候选各自重训本地 PPT 和 Joint，需要比一次本地训练更多的时间和空间。每个城市各有三组完整日志和检查点。已完成的候选断点恢复时跳过，未完成的 PPT 可按轮次恢复，未完成的 Joint 从相应初始化重跑。

## 选择规则

基础配置为 `configs/unified.yaml`，候选配置为 `configs/unified_search.yaml`。原有命令不加 `--search` 时保留原流程。原始 schedule 始终存在，以便在同一次训练内提供验证对照。

| 名称 | PPT 轮数 | Joint 轮数 | λ SURD | Joint LR | Kernel LR | PPT 辅助损失权重 |
|---|---:|---:|---:|---:|---:|---:|
| base | 2 | 3 | 0.10 | 0.000030 | 0.0002 | 0.20 |
| steady | 2 | 4 | 0.05 | 0.000015 | 0.0001 | 0.10 |
| longer | 6 | 6 | 0.10 | 0.000060 | 0.0003 | 0.25 |
| adapt | 2 | 4 | 0.20 | 0.000050 | 0.0004 | 0.35 |

每城默认包含 base 和 steady。7 个有效训练查询数不超过 12,000 的城市使用 longer 作为第三个候选，其余 8 城用 adapt。城市名单写在配置中。可在 profiles 中另设局部超参，在 cities 里填写该城的候选名称列表。只允许局部 PPT、Joint、batch_size、lambda_surd、alpha_grid 变化，禁止修改抽样步长、模型、历史协议、种子和共享训练设置。

1. 训练前按本城验证集选择正 α。base 沿用原始 5 点网格。新候选默认使用 13 点正值网格。
2. 每轮 Joint 训练都使用该候选固定的 train_alpha。每轮结束后，用一次验证前向计算 13 个 α 的全词表排名。相对该轮训练 α，替换 α 须在验证集上至少多命中 2 条 Top-1，且 NDCG@5 下降不超过 0.2 个百分点。满足条件者按 Acc@1、NDCG@5、Acc@5 依次择优。没有满足条件者沿用训练 α。
3. 每个方案按上述指标顺序选择联合轮次，同分取较早者。用相同门槛将其他方案与经校准的 base 比较。没有符合条件的候选就保留 base 的联合模型。门槛用于减少小样本波动，无法保证测试集提升。不同轮次之间仍按验证指标排序。
4. 所有城市写入 frozen.json 后，只测试每城选定的一组权重和系数。禁止从旧模型和新模型中按测试结果挑选城市。

## 查看结果

- `results/unified15_tuned/_shared/NEW_ID/comparison.md` 和同名 CSV 含 STHGCN、旧统一版、调参版、两组差值、胜平负及宏平均。CSV 还给出相对旧模型由错变对和由对变错的 Top-1 数量。
- `results/unified15_tuned/summary.md` 和同名 CSV 可对照全部论文基线，按 run_id 筛选。
- 运行目录内 `search.csv` 含 45 行验证结果。base_val_acc1_pct 使用 base 训练 α 和原始选轮规则。base 行的 val_acc1_pct 允许重新校准，二者可以不同。
- 运行目录下每个城市链接指向该城市的实际结果。查看 `report.json`、`epochs.csv`、`search.json` 和 `trials/<候选名>/epochs.json`。后者包含每轮验证集的全部 α。请保留相对链接和各候选文件以便审计。

如需从头预训练共享 Kernel，省略 --reuse-shared。不同的共享初始化无法用配对脚本直接比较。以下是手动运行复用版本的等价命令。

```bash
python main.py unified --search configs/unified_search.yaml --reuse-shared "$BASE" --plan
CUDA_VISIBLE_DEVICES=2 python main.py unified --search configs/unified_search.yaml --reuse-shared "$BASE" --device cuda:0 --out results/unified15_tuned
RUN="$PWD/results/unified15_tuned/_shared/NEW_ID"
python audit_joint.py "$RUN"
python -m surdpoi.compare_search "$BASE" "$RUN"
```
