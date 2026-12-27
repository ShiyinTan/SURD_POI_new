# SURD-POI

**Next-POI prediction with information decomposition and a shared neural field**

[中文指南](docs/usage_zh.md) · [Experiment settings](configs/paper.yaml) · [Data sources](replay_data/DATA_SOURCES.txt) · [Regression tests](tests/paper)

Predict a user's next check-in from place, category, time and location sequences. A city-specific PPT-17 model scores the full training vocabulary. A neural field shared across eight cities adds a history-dependent correction. One training command fits both components, selects the model on validation and exports the test results.

![SURD-POI scoring architecture](docs/architecture.svg)

## Quick start

Use Python 3.12 on Linux with Python development headers and a C++17 compiler. The full standalone distribution includes 24 Parquet files covering eight Massive-STEPS cities. A Git checkout includes Beijing and uses `curl` to fetch missing files. Every file is verified before training.

```bash
bash setup.sh cuda
source .venv-paper-cu126/bin/activate
python main.py train --device cuda:0 --out runs/paper
```

The default device is the first visible CUDA device, with CPU fallback. An explicit CUDA request fails if unavailable. For CPU use `bash setup.sh cpu` and `source .venv-paper-cpu/bin/activate`. For an existing compatible environment, skip setup.

**Open `runs/paper/report/index.html`** for the interactive results and training curves. This file works offline. All commands below run from the project root.

| Task | Command |
|---|---|
| Train all eight cities in a new directory | `python main.py train` |
| Resume an interrupted run | `python main.py resume runs/paper` |
| Re-evaluate a trained model | `python main.py eval runs/paper` |
| Evaluate an existing checkpoint | `python main.py eval /path/to/refit.pt --cities beijing tokyo` |
| Rebuild tables from saved predictions | `python main.py report runs/paper` |

Training and evaluation accept only four options. Use `--cities` to limit local models, `--data` for an existing Parquet directory, `--device` for hardware and `--out` for a **new** output directory. The training subset still fits the shared field on all eight training splits. Evaluation needs only the selected cities. See `python main.py train -h`.

## Reference results

These CPU scores come from the original eight-city checkpoint on 17,201 test queries. Each city has equal weight. All values are percentages. STHGCN values come from the recorded baseline.

| Method | Acc@1 ↑ | Acc@5 ↑ | NDCG@5 ↑ |
|:--|--:|--:|--:|
| STHGCN | 25.613 | 42.388 | 34.538 |
| PPT-17 backbone | 24.523 | 42.086 | 33.754 |
| **PPT-17 + Field** | **27.470** | **45.459** | **37.018** |

**Refactor check.** On the same CPU environment (Python 3.12, PyTorch 2.14.1, seed 0), the original and refactored fits both reached **27.475 / 45.459 / 37.019**. The comparison found exact agreement for all 1,970 selected state tensors, 71 epoch losses, 168 validation settings and 16 test Top-5 arrays. This check covers CPU execution. GPU training can select different epochs.

Fresh fits can differ from published weights. The report compares the actual Top-5 predictions against the reference for each branch and city. It highlights changes in the validation choices and never forces the published coefficients. Reference checks use [the recorded digests](surdpoi/reference/results.json). A full data or vocabulary mismatch stops evaluation.

## Model and protocol

1. **Prepare chronological histories.** Fix the STHGCN user and POI vocabulary from Train. Use only Train for fitting, Train plus validation for validation, and all splits for testing. Historical counts require timestamps strictly earlier than the target. Eligible trajectory terminals form the evaluation cohort.
2. **Fit a shared Field.** Interleave chronological batches from the eight training splits for 15 epochs. The compressed normalization retains all background mass in the full softmax.
3. **Fit local models.** Encode the four input streams, their eleven interactions and a base block. The router uses 26 SURD components. PPT-17 combines the standardized neural score with sixteen statistics. Warm cities first fit Static and then train a controller on the frozen selected model. Dynamic cities train jointly.
4. **Select and evaluate.** Select epochs and then mixture coefficients by validation Acc@1 + Acc@5 + NDCG@5. Break ties by Acc@1 and finally by original order. For POI $j$ the combined logit is $s_j = \alpha s_j^{\mathrm{PPT}} + \beta \log m_j + \delta_j$. Here $m_j$ is background mass and $\delta_j$ is the field correction. Test uses the validation winner and the backbone alone. No test-time tuning is performed.

## Code map

| Path | Responsibility |
|:--|:--|
| [configs/paper.yaml](configs/paper.yaml) | Shared settings and concise per-city overrides |
| [surdpoi/data](surdpoi/data) | Split isolation, chronological event index, SURD snapshots and features |
| [surdpoi/model](surdpoi/model) | Sequence encoder, routing, PPT-17 scoring and Field |
| [training.py](surdpoi/training.py) · [io.py](surdpoi/io.py) | Optimization, best epoch, atomic snapshots and restart |
| [evaluation.py](surdpoi/evaluation.py) · [metrics.py](surdpoi/metrics.py) | Full ranking, validation selection and test scoring |
| [report.py](surdpoi/report.py) | Prediction checks, offline report, CSV, Markdown and LaTeX |
| [surdpoi/reference](surdpoi/reference) | Fixed data revisions, field column order, compatibility metadata and CPU results |

## Saved experiments

Each new run gets a timestamped folder under `runs/` unless you specify `--out`. Training saves a portable `refit.pt`, per-stage checkpoints and the best state per city. Keep each stage's numbered weights **together with** `last.pt` for recovery. A restart uses the recorded recipe, data directory and device. Keep the same source and environment. A partially finished epoch runs again.

| Output | Contents |
|:--|:--|
| `run.json`, `run.log`, `environment.json`, `source.zip` | Commands, effective recipe, versions, fingerprints and runnable source |
| `shared/checkpoints/field/`, `<city>/checkpoints/<stage>/` | Numbered weights, optimizer and random states, epoch history |
| `<city>/validation.json`, `<city>/report.json` | Full validation grid and selected test scores |
| `<city>/predictions.npz` | Test labels, query and POI IDs, Top-5 predictions for both branches |
| `report/` | Offline HTML, JSON, metrics CSV, training CSV when available, Markdown and a LaTeX table requiring booktabs |

## Reproducibility

```bash
python -m pip install pytest
python -m pytest -q tests/paper
python tests/paper/check_parity.py /path/to/original/fit runs/paper
```

The comparison checks query IDs through their ledger hashes, labels, complete validation grids, selected epochs, test scores and actual Top-5 arrays. For two fits it also checks all selected model tensors and local epoch losses and validation scores.

The standalone archive is a focused export of the eight-city implementation based on [c942fc3](https://github.com/ShiyinTan/SURD_POI/tree/c942fc3ee8c83bd0fa0cf647b16f8051477bc26a). The patch keeps the existing research scripts available in the original checkout. Use `python tools/export_paper.py` to create an archive containing only the public implementation and verified local datasets.
