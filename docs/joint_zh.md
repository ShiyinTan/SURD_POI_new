# PPT-17 与 Kernel Field 联合微调

## 入口和数据范围

| 入口 | 使用的模型 | 默认评估范围 |
|---|---|---|
| `main.py train` | PPT-17 + 原版 Field | 15 城 |
| `main.py train --config configs/experiments/field9.yaml` | PPT-17 + 原版 Field | 9 城。共享 Field 仍在 15 城 Train 上训练 |
| `kernel_experiment.py` | 分别训练 PPT-17、共享 Kernel，在验证集选择正 α | 北京、上海、Palembang、Kuwait City、Istanbul、Petaling Jaya |
| `joint_kernel.py` | 从每城对应的两套权重出发，对该城同时更新两个网络 | 同上，也可用 `--cities` 选子集 |

第三、四行沿用 [Kernel 的可见历史定义](kernel_zh.md)。`past` 对 Kernel 使用历史快照。PPT 的统计截止于目标时间，Kernel 的历史统计依据前缀末次签到，两个时点可能不同。`offline` 在训练阶段按轨迹交叉拟合，验证和测试阶段的 Kernel 索引使用完整 Train，可能含查询时间之后的训练事件。两种协议分别报告。历史上六城是根据已有基准结果挑选的，不能把不同实验的城市成绩拼成一轮统一的十五城盲测。

## 训练

对完整词表中的每个地点计算

```text
s = α × PPT17 + log(mass) + KernelMLP(x)
L = CE(s, y) + 0.2 × CE(PPT17, y) + λ_surd × (L_US + L_Red)
```

沿用 `surdpoi.evaluation.mix`。β 固定为 1，重复项系数为 0。没有稀疏修正的地点仍进入完整 softmax，Kernel 残差视为 0。α 继承分开训练时用本城验证集选出的有限正数，在这一阶段固定。零或负数会触发错误。λ_surd 沿用预训练参数。

同一次反向传播更新 PPT-17 编码器、路由、输出层、动态控制器、统计权重和 Kernel MLP。地理、历史统计、基础质量与 SURD 快照保持固定。每个城市从原先选择的共享 Kernel 轮次单独复制参数，城市之间的联合更新互不传递。每个训练批次只使用一个 SURD 快照，按目标时间递增。优化器对两支分别裁剪梯度范数到 1。

[实验配置](../configs/joint_kernel.yaml) 默认只微调一轮。三个小城市使用全部有效训练查询。Kuwait City、Istanbul、Petaling Jaya 每隔 8、20、16 条训练查询取一条，仍从原始可见历史构造特征。把相应的 `stride` 改为 1 可全量训练，内存占用和运行时间会增加。验证和测试不抽样。数据缓存和临时全词表打分文件存到结果根目录下的 `_shared/cache`，大城市请预留足够磁盘空间。

## 命令

在已配置好的项目根目录运行。预训练包中 `PPT17_positive/past/kernel.pt` 与 `PPT17_positive/offline/kernel.pt` 都包含两支初始权重。原版 `field.pt` 不能用于这个入口。

```bash
# 单卡跑一座城市。也可改为 --device cpu
CUDA_VISIBLE_DEVICES=0 python joint_kernel.py \
  --checkpoint PPT17_positive/past/kernel.pt \
  --config configs/joint_kernel.yaml --cities kuwait-city --device cuda --out results

# 省略 --cities 即按联合训练配置运行六城。此处重现离线索引方案
python joint_kernel.py --checkpoint PPT17_positive/offline/kernel.pt --device cpu --out results

# 可选的其余九城独立实验
python main.py train --config configs/experiments/field9.yaml --device cuda:0 --out results
```

如无预训练包，可先运行 `python kernel_experiment.py --config configs/kernel_past.yaml --fit-only --out results`，用打印出的共享目录里的 `kernel.pt` 替换上面的路径。自行预训练可能得到不同权重。仅拟合的目录没有原始测试预测，可独立审计联合结果。若要配对比较，需提供有完整预测的分开训练目录，可使用 `kernel_experiment.py --checkpoint` 生成。

## 读取与复核

在 `results/summary.md` 或 `results/summary.csv` 搜索城市和 `kernel_joint_past` 或 `kernel_joint_offline`。实际文件位于 `results/<city>/<配置名与编号>/<运行编号>/`。打印出的 `results/_shared/<运行编号>/<city>` 指向同一目录。保留这些相对链接。

| 文件 | 作用 |
|---|---|
| `config.yaml` | 实际使用的比例、学习率、α、λ_surd、初始权重摘要和验证分数 |
| `epochs.csv` 和 `epochs.json` | 每轮训练样本、总损失、验证表现。JSON 另含融合 CE、PPT CE、SURD 正则 |
| `selection.json` | 测试前记录验证选择。按 Acc@1、NDCG@5、Acc@5 依次比较，同分保留较早轮次 |
| `joint.pt` | 验证集最好的联合微调轮次，含两套模型参数和推断配置 |
| `report.json` 和 `metrics.csv` | 联合候选的完整测试结果、计数以及与 STHGCN 的差值 |
| `predictions.npz` | 测试集查询索引、标签、词表、Top-5 |

验证选择分两步。先在第 1 到第 E 轮中选联合候选，再和预训练模型的验证指标比较。只有严格胜出才记录 `prefer_joint=true`，完全打平时保留原权重。为展示所有尝试，表中固定报告联合候选，即使 `prefer_joint=false`。脚本不会覆盖初始权重，也不会按测试集自动挑选城市。

```bash
# 把 ID 替换为联合运行时打印的编号
python audit_joint.py results/_shared/ID
python audit_joint.py results/_shared/ID --cities kuwait-city --replay --device cpu
python audit_joint.py results/_shared/ID --baseline PPT17_positive/past --csv paired_past.csv
```

第一条从保存的预测重新计算测试分数，核对查询顺序、标签、词表、训练样本数、损失、模型摘要及验证选择。第二条从 Parquet 和 `joint.pt` 重新推断并比较 Top-5 摘要。第三条要求原始目录有相同的协议、权重、轮次及 α。输出逐城市配对变化，`gained`、`lost` 分别表示 Top-1 从错变对和从对变错的数量。`pct` 表示百分数，`pp` 表示百分点。
