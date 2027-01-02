# V5 · Istanbul 优先优化 Acc@1

基准为 ShiyinTan/SURD_POI_new 的提交 `1f1e9e8b2a44650178c5b508c3e6fe9bbeaf1318`。这份累计补丁包含 V3 的低秩校正、V4 的时空特征和 V5 的前列重排器。在该提交的干净工作树上只应用一次。保留已有 V2 训练产物、相对符号链接和各城 trials。无需 V3 或 V4 权重。

## 单城运行

使用 V2 原 Linux 环境、Python 3.12、C++17、原项目依赖和一张空闲 GPU。在打好补丁的工作树根目录运行。示例用物理卡 2。若 V2 的原始 parquet 保存在其他位置，替换 RAW。单城模式需要全部十五城的 Train，以及 Istanbul 的 Validation 和 Test。程序核对原始文件摘要。

```bash
python -m pip install -r requirements-top1.txt
ROOT=/home/shiyintan/Code/SURD_POI_new
export V2_RUN="$ROOT/results/unified15_tuned_v2/_shared/20270102-154453-3ed77d37"
RAW="$ROOT/replay_data"
OUT="$ROOT/results/factor_v5_istanbul"
export CUDA_VISIBLE_DEVICES=2
bash tools/tune_unified15_v5.sh --cities istanbul --raw "$RAW" --out "$OUT"
```

启动时记录 `V5 run` 后面的绝对路径为 RUN。审计在 CPU 上核对来源、冻结决策、权重摘要、保存的 Top-5、指标和汇总，不重新推断。

```bash
python -m surdpoi.factor_run "$V2_RUN" --raw "$RAW" --audit "$RUN"
```

意外中断后，在原工作树按原配置和环境运行下方命令。共享校正权重尚未保存时该阶段会从头开始。已冻结的选择不能更改。

```bash
bash tools/tune_unified15_v5.sh --raw "$RAW" --resume "$RUN"
```

如需完整评估十五城，单独执行下方命令。全部城市使用同一架构、共享校正层和搜索规则，每城独立训练一个重排器。各城选择允许不同，十五城的选择都冻结后才进入测试。根目录汇总对应最近完成的一次运行。

```bash
bash tools/tune_unified15_v5.sh --raw "$RAW" --out "$ROOT/results/unified15_factor_v5"
```

## 模型与选择规则

1. 加载 V2 已联合训练的 PPT-17 Dynamic 与本城 Kernel，核对原始超参、训练记录和获选 checkpoint。V5 固定这两支，在其上训练共享校正网络及本城重排器。此前的联合训练不重复进行。PPT-17 的 α 始终为正，Kernel 基础项的 β 固定为 1。
2. 保留 V3 的两组加权低秩分解，分别表示用户到目的地、出发地到目的地的偏好。秩为 192，交替最小二乘两轮。另加四组岭回归，按用户或出发地建模训练集中的正向与反向相邻转移。输入包括已观测前缀末站的日内时间、星期、日历周期、趋势和轨迹位置。四组共输出 32 个特征。
3. 对每个目的地汇总训练转移的出发区域中心、离散程度、类别、出发时段和频度等。计算当前前缀与这些统计的匹配度，新增 17 个特征。两个新模块在推断时使用当前前缀末站及训练所得参数，无需目标行的时间、类别、经纬度或真实 POI。
4. 每组低秩分解最多额外提供 12 个地点，每组岭回归最多 8 个，和原 Kernel 覆盖地点去重。新增地点的原 Kernel 增量置零。扩展范围仅控制校正量的计算，全词表仍参与交叉熵与最终排名。Istanbul 的词表有 29,082 个地点，同分时优先较小的训练 ID。
5. 按各城 Train 目标时间排序后每四条选一条，共 166,391 条校正训练查询。拟合低秩向量、岭回归及目的地统计时排除入选查询所在的整条轨迹。原共享 Kernel 已在 Train 上训练过，轨迹留出仅针对以上三组参数。共享校正层以原共享 Kernel 的日快照为基础，固定训练 10 轮。部署时三组参数用完整 Train 重新估计，使用各城 V2 的联合模型和快照周期。
6. V5 按每条查询的基础分数 `B = log_mass + ΔKernel + correction`，在能计算校正的地点中取最高的至多 6 个。这个步骤只决定哪些地点得到额外的分数调整。正确地点没有进入这组时，训练也不会强制加入。所有地点均保留最终打分和进入 Top-5 的资格。
7. 本城使用同一批 Train 校正查询学习一棵棵提升树，组成一个二分类器。正例为正确目的地，负例为竞争地点。分类器使用原特征、相对其他地点的优势、用户和出发地的时段偏好、地理距离、访问者多样性及相邻转移统计。时段权重和出行统计拟合时同样排除这批查询所在的整条轨迹。上游共享校正网络已用过这些训练查询，重排器没有使用与上游完全独立的训练折。使用 scikit-learn 1.8.0 的 HistGradientBoostingClassifier，默认 180 轮、学习率 0.09、最多 13 个叶节点。保存树的数值张量并与原分类器预测核对。
8. 在上述至多 6 个地点上，将树的原始分数 H 和 B 分别对齐到各自最高分。最终分数为 `α × PPT17 + B + ρ × [(H − max H) − (B − max B)]`。其他地点的分数为 `α × PPT17 + B`。PPT-17 独立于重排器，α 不会被重排抵消。ρ 是重排权重，配置里的 strength 表示 ρ。程序用 strength=0 单独标记原 V2 对照，对照不含共享校正和重排。
9. `configs/factor_v5.yaml` 默认比较原 α 的 1、0.5、2、3 倍与 5 个正 ρ 的 20 个组合。只按 Validation 上的 Top-1 命中数选优。命中数相同时先取较小 ρ，再取最接近 V2 的 α。Acc@5、NDCG@5、是否三项均保持不降只用于报告，不设置下限，也不参与平局选择。STHGCN 的测试参考值不参与选择。
10. 将所有请求评估的城市写入 `frozen.json` 后，才评估 Test。只运行原 V2 对照和唯一选中的 V5。对照组的查询、词表、标签及 Top-5 必须与原 V2 文件逐项一致。若复现失败，保留日志并核查软件版本、数据和 GPU 环境，不修改原预测或放松校验。

## 评估口径

动态历史沿用 V2 的 past 规则。Kernel 使用前缀末站所在时间桶之前的快照，PPT 的既有统计以目标时间之前为界。新增的时间基函数按 Train 里的转移出发时刻和反向转移时刻估计，覆盖从 36 分钟到 90 天的多个尺度。查询时仅使用已观测前缀末站的时钟。静态参数按固定 Train 拟合，验证和测试不参与拟合。不同 split 的日期有重叠，Train 可能包含晚于某次评估查询的记录。特别是短时间尺度的日期权重可能受到同一时间段内较晚发生的 Train 转移影响。因此不能将结果解释为在每个预测时刻都仅用过去数据重训的严格在线实验。

参考分数来自 `surdpoi/reference/results.json`。Istanbul 的验证集为 20,107 条，测试集为 40,522 条。按公开表中一位小数的 STHGCN 24.1 / 38.5 / 31.8 比较，Acc@1 严格高于 24.1% 至少需要 9,766 次命中。比较使用未四舍五入的模型分数。仅超过这条基线不足以认定全面 SOTA。

## 查看结果

| 文件 | 内容 |
|---|---|
| `$OUT/summary.md`、`$OUT/summary.csv` | 最近一次完成的 V5、V2 与 STHGCN 对照。单城的汇总行是 subset_1 |
| `$RUN/summary.md`、`$RUN/summary.csv` | 本次固定汇总、百分点差、Top-1 新增与丢失数 |
| `$RUN/epochs.csv`、`$RUN/search.csv` | 校正层逐轮训练损失、全部验证设置及获选标记 |
| `$RUN/frozen.json`、`$RUN/audit.log` | 决策、权重和配置摘要、审计结论 |
| `$RUN/istanbul/ranker.csv`、`ranker.pt` | 本城重排器逐轮训练损失和数值权重 |
| `$RUN/istanbul/report.json` | 本城原始命中数、同批对照、测试指标、获选参数 |
| `$OUT/istanbul/kernel_factor_v5/<运行编号>/` | 本城实体目录，保存 report.json、validation.csv、selection.json、factors.pt、predictions.npz |
| `$V2_RUN/istanbul/epochs.csv` | 原 V2 联合训练曲线，V5 直接读取同目录的 joint.pt |
