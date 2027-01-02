# 第二轮城市调参

使用原十五城 `past` 实验作为对照。原目录、验证记录、预测和检查点全部保留。统一使用原 12 轮共享 Kernel 初始化、Dynamic PPT-17、双侧 SURD、全词表、正 α、β=1 和 Joint。每次候选都必须更新两个分支的参数。只用验证集选方案、联合轮次和 α。

## 开始与恢复

在仓库根目录激活原 CUDA 环境，确认 C++17 编译器可用。选一张空闲 GPU。以下命令举例使用物理卡 2。

```bash
CUDA_VISIBLE_DEVICES=2 bash tools/tune_unified15_v2.sh
```

脚本会在 `results/unified15_past/_shared` 中查找唯一符合条件的已完成十五城原版实验。若原实验位于别处，或者存在多个合格实验，可显式指定对照运行目录。用真实编号替换 ID 和 NEW_ID。下面两条命令分别用于新建和中断恢复，按需选一条。

```bash
BASE="$PWD/results/unified15_past/_shared/ID"
CUDA_VISIBLE_DEVICES=2 bash tools/tune_unified15_v2.sh "$BASE"
CUDA_VISIBLE_DEVICES=2 RESUME="$PWD/results/unified15_tuned_v2/_shared/NEW_ID" bash tools/tune_unified15_v2.sh "$BASE"
```

若原始数据不在 replay_data，设置 DATA 为 parquet 所在的绝对路径。首次运行时可设置 OUT 更改输出根目录。恢复时沿用原设备、数据、代码与运行编号。检查磁盘空间，程序保留所有候选的训练日志及 checkpoint。每个城市的临时验证特征会在该城搜索完成后释放。

## 配置与选择

基础参数在 `configs/unified.yaml`，搜索参数在 `configs/unified_search_v2.yaml`。下表为默认值。局部快照间隔只影响本地候选的 Kernel 索引，训练、验证和测试保持一致。所有城市共用 42 天间隔预训练得到的同一个初始化。每次索引截止在查询前缀所属时间桶的起点，严格使用截止点之前的观察。个人上下文继续沿用原有时间约束。PPT-17 保持原始历史规则。

| 候选 | 历史快照间隔（天） | 批量 | PPT / Joint 轮数 | λ SURD | Joint LR | Kernel LR |
|---|---:|---:|---:|---:|---:|---:|
| base | 42 | 128 | 2 / 3 | 0.10 | 0.000030 | 0.000200 |
| steady | 42 | 128 | 2 / 4 | 0.05 | 0.000015 | 0.000100 |
| weekly | 7 | 128 | 2 / 2 | 0.10 | 0.000015 | 0.000100 |
| daily | 1 | 128 | 2 / 3 | 0.05 | 0.000010 | 0.000080 |
| gentle | 42 | 128 | 2 / 2 | 0.10 | 0.000005 | 0.000025 |
| compact | 42 | 64 | 2 / 2 | 0.20 | 0.000010 | 0.000050 |
| smooth | 42 | 256 | 3 / 2 | 0.05 | 0.000020 | 0.000080 |

- 有效训练查询数不超过 12,000 的七城各跑 base、steady、weekly、gentle、compact、smooth。
- 其余八城各跑 base、steady、weekly、daily。合计 74 个本地候选，两个 stride 均为 1。
- 同轮切换 α 时，以训练 α 为参照。换方案时，以本轮搜索中经校准的 base 为参照。两种切换均要求验证集 Top-1 至少多命中 2 条、Acc@5 和 NDCG@5 不下降。符合条件者按 Acc@1、NDCG@5、Acc@5 依次排序。各方案的联合轮次沿用原验证排序。该规则不保证测试集一定提升。
- 所有城市决策写入 frozen.json 后才计算测试分数。禁止按测试结果选城市或回退历史模型。

## 查看结果

优先看 `results/unified15_tuned_v2/_shared/NEW_ID/comparison.md` 和 `comparison.csv`，其中含原模型、STHGCN、调参模型、三项差值、逐城胜负、快照间隔、α 和联合轮次。查看 `search.csv` 核对 74 行验证结果，其中 selected=1 有 15 行。各城的 `trials/<候选>/epochs.json` 包含每轮损失和验证网格。全量基线汇总见输出根目录下的 `summary.md` 和 `summary.csv`。测试合计应为 171,568 条。对比脚本要求相同城市、协议、基础配置及相同的共享 Kernel 初始化。
