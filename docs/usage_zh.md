# SURD-POI 八城复现实验

日常只需要 `main.py`。默认跑八城完整模型，自动拟合共享 Field、逐城训练 PPT-17、在验证集选轮次和系数，最后保存组合与主干两套测试结果。

## 第一次运行

在解压后的 `SURD_POI` 根目录运行。Linux 需要 Python 3.12、Python 开发头文件和 C++17 编译器。已有兼容的 `.venv-ppt17-cu126` 可以直接激活，跳过安装。

```bash
bash setup.sh cuda
source .venv-paper-cu126/bin/activate
CUDA_VISIBLE_DEVICES=1 python main.py train --device cuda:0 --out runs/paper
```

上面的命令使用物理 1 号卡。若作业系统已分配 GPU，保留它设置的可见设备，去掉命令开头的 `CUDA_VISIBLE_DEVICES=1`。显式写 `--device cuda:0` 可以让程序在 CUDA 不可用时直接报错。默认设备为 auto，优先使用第一张可见卡，也可在 CPU 上运行。

独立压缩包带有八城的 24 个 Parquet 文件。Git 补丁版沿用原仓库的数据目录，缺失时通过 curl 拉取固定版本，已有文件校验失败会停止。可加 `--data /path/to/replay_data` 指向已有目录。不要混用不同版本的北京文件。

## 四个命令

| 要做什么 | 命令 |
|---|---|
| 从零训练，自动建立新目录 | `python main.py train` |
| 从上一次完整轮次继续 | `python main.py resume runs/paper` |
| 加载训练权重，生成新评估目录 | `python main.py eval runs/paper` |
| 根据已保存的预测重新生成报告 | `python main.py report runs/paper` |

续训需要新版训练目录、原设备和可访问的数据路径。输出目录已存在时，新的训练会停止。每次训练和评估均可省略 `--out` 自动分配目录。查看训练进度可执行 `tail -f runs/paper/run.log`。日志中的星号表示本阶段验证成绩刷新了最佳记录。

仅查看旧版八城训练时，目录应当指向含有各城市子目录的 `fit`。旧目录有逐城 `report.json`、`validation.json` 和 `predictions.npz` 时，可以直接生成新报告。只保留了 `refit.pt` 时，重新评估即可。旧训练目录不能用新版续训。

```bash
python main.py report /path/to/old_run/fit
python main.py eval /path/to/old_run/fit/refit.pt --device cuda:0
```

## 参数与结果

只需调整 [configs/paper.yaml](../configs/paper.yaml)。上方是公共超参数，`defaults` 是所有城市的默认值，`cities` 每行只覆盖该城的差异。复现实验时保持默认。参考目录只保存数据指纹、原权重兼容信息和历史成绩。

- `--cities beijing tokyo` 限制本地训练和评估城市。共享 Field 依然使用全部八城训练集。只评估指定城市时可直接用 `python main.py eval runs/paper --cities beijing`。
- 默认共享训练 15 轮，本地实际训练 56 轮，其中 Static 21 轮、Controller 8 轮、Dynamic 联合训练 27 轮。Warm 的选中轮次如 `6 + 1` 分别表示两个阶段的验证集最优轮次。
- 主结果为 `test.validation`，即验证集选系数后的测试集成绩。`test.ppt17` 为神经主干。保留 21 组验证结果，固定 γ 为 0。STHGCN 沿用原实验记录。
- 打开 `report/index.html` 可以切换组合和主干，查看逐城指标、训练曲线与历史差异。相对提升按两组宏平均的比值计算。各城市等权，每城按自身测试样本数计算指标。
- `report/metrics.csv` 中以 `_pct` 结尾的列是百分数。`report/epochs.csv` 的验证指标为 0 到 1 的原始比例。共享阶段没有验证分数。论文可使用 `report/results.tex` 或 `report/results.md`。
- 每个阶段保留编号权重和 `last.pt`。后者保存优化器、随机状态及记录，用记录中的轮次定位对应模型文件。续训需保留整个目录。单独重新评估只需 `refit.pt`、代码与数据。

## 如何判断效果有无变化

原发布权重在 CPU 上重放的八城宏平均为 27.470%、45.459%、37.018%。重训可能受硬件、数值计算和验证集选轮次影响。比较代码变动时，把两版代码放在相同软硬件下，用同一份数据、相同种子和相同训练设置运行。

```bash
python tests/paper/check_parity.py /path/to/old_run/fit runs/paper
```

脚本严格检查逐城验证搜索结果、主干和组合测试排序。两边均有 `refit.pt` 时也会核对权重和逐轮训练记录。若仅需与发布权重比较，HTML 末尾会报告每城两条分支的 Top-5 排序是否完全一致。
