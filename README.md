# SURD-POI

**Next-POI prediction with information decomposition and a shared neural field**

[中文指南](docs/usage_zh.md) · [Experiment settings](configs/base.yaml) · [Data sources](replay_data/DATA_SOURCES.txt) · [Regression tests](tests/paper)

Predict a user's next check-in from place, category, time and location sequences. A city-specific PPT-17 model scores the full training vocabulary. A neural field shared across fifteen cities adds a history-dependent correction. One training command fits both components, selects the model on validation and exports the test results.

![SURD-POI scoring architecture](docs/architecture.svg)

## Second validation search

Run `CUDA_VISIBLE_DEVICES=2 bash tools/tune_unified15_v2.sh` on one available GPU. See [the updated protocol](docs/unified_search_v2_zh.md) for the candidate schedules, checks and comparison files. The earlier commands remain available.

## Per-city tuning under the unified architecture

See the [validation-only tuning guide](docs/unified_search_zh.md). To reuse a completed 15-city past run, set `CUDA_VISIBLE_DEVICES` to one free card and run `bash tools/tune_unified15.sh`. This produces an independent comparison against that run and STHGCN. The ordinary unified command remains unchanged.

## Unified PPT-17 + Kernel + Joint

Use the [15-city guide (中文)](docs/unified_zh.md) and [unified configuration](configs/unified.yaml) for a single training policy across cities. After environment setup, run

```bash
python main.py unified --plan
CUDA_VISIBLE_DEVICES=0 python main.py unified --device cuda:0
```

Every city uses Dynamic PPT-17, the same pretrained Kernel initialization and mandatory joint fine-tuning. Validation selects a positive PPT coefficient and a joint epoch. The default uses historical Kernel snapshots. `--protocol offline` selects a complete Train index for the entire run. Check the `all15` rows in `results/summary.md` and `results/summary.csv`. Existing Field and six-city commands remain available for comparison.

## Original Field quick start

Use Python 3.12 on Linux with Python development headers and a C++17 compiler. The Git checkout includes 24 Parquet files for the original eight cities. The downloader uses `curl` to fetch the other seven cities at fixed revisions. Every file is verified before training.

```bash
bash setup.sh cuda
source .venv-paper-cu126/bin/activate
python main.py train --device cuda:0 --config configs/base.yaml
```

The default device is the first visible CUDA device, with CPU fallback. An explicit CUDA request fails if unavailable. For CPU use `bash setup.sh cpu` and `source .venv-paper-cpu/bin/activate`. For an existing compatible environment, skip setup.

## Dataset-first experiment catalog

Start with [base.yaml](configs/base.yaml). Every supported city has a [local YAML file](configs/cities). The optional [experiment overlay](configs/experiments/tokyo_lr.yaml) can adjust global defaults, select a subset and override individual cities. Local files override defaults, explicit experiment city settings override local files and CLI options win for device, paths and selection. Relative YAML paths are rooted at the project directory.

```bash
python main.py config --config configs/cities/tokyo.yaml
python main.py train --config configs/experiments/tokyo_lr.yaml
python main.py import-run runs/field15-eval-20261228-0038 --name field15
python main.py summary --out results
```

`results/summary.md` and `results/summary.csv` list every completed configuration alongside 11 supervised [paper baselines](surdpoi/reference/baselines.csv) from Massive-STEPS Tables 10 and 11. Scores are percentages. Differences from STHGCN use percentage points. Full group macros require one run and one branch. For unified runs the shared identity is the initial Kernel checkpoint, while each city has its own final Kernel. Test scores never select runs. Importing existing predictions verifies and copies lightweight results without changing the source. Repeating an import with the same source path, name and predictions reuses the entry.

| Location under the results root | Contents |
|---|---|
| `<city>/<name>-<config-id>/<run-id>/` | Resolved `config.yaml`, live `epochs.csv`, `metrics.csv`, validation searches, predictions and local training checkpoints |
| `_shared/<run-id>/` | Run manifest, Field, training bundle, source snapshot and `report/index.html` |
| `_shared/<run-id>/shared/epochs.csv` | Field training loss and learning rates. The Field has no per-epoch validation pass |
| `_shared/cache/` | Content-addressed preprocessing caches shared across experiments |

Pass the saved local training `config.yaml` to `main.py train --config` to repeat a fifteen-city setup for that city. Every training invocation gets a fresh run ID. The same configuration stays together across repetitions. The training subset controls local fits. By default all 15 training splits fit the Field. To tune a local model against an existing Field, set `run.field_from` to a completed training directory. Reuse checks cohort, seed, epoch count, training counts and final weights. Evaluation uses the recipe saved in the checkpoint.

Use the printed shared directory in place of `results/_shared/ID` in the following examples. Keep the relative links and city folders together when moving the catalog. Training and evaluation now accept an existing results root via `--out`. The report-only command accepts a fresh destination.

```bash
python main.py resume results/_shared/ID
python main.py eval results/_shared/ID --cities beijing tokyo
python main.py report results/_shared/ID
```

## Optional six-city Kernel Field

[Run settings and protocol limits (中文)](docs/kernel_zh.md). The separate `kernel_experiment.py` entry point requires a trained PPT-17 and a positive fusion weight for every city. It uses the original `mix()` with β fixed at 1 and supports a past-only feature index and an offline Train index. Train timestamps can postdate queries in the offline setting. Keep the two protocols separate when reporting results. The original fifteen-city training command is unchanged.

### Joint fine-tuning

[Joint training and audit guide (中文)](docs/joint_zh.md). Run `joint_kernel.py` on an existing positive-alpha `kernel.pt`. One fused full-vocabulary loss updates the city PPT-17 and a private copy of the pretrained Kernel MLP. The checkpoint fixes the feature protocol, alpha and beta. An optional [nine-city selection](configs/experiments/field9.yaml) keeps the original fifteen-city Field training cohort. These experiments have independent run IDs. There is no automatic switch based on city or test performance.

## Reuse an existing run

Use the active project environment. The first two commands read saved predictions on CPU. No Parquet files, weights or training are needed. Choose a fresh export directory.

```bash
python main.py report runs/field15-eval-20261228-0038 --out runs/report15
python audit_surd15.py runs/field15-eval-20261228-0038 --scope all --require-reference
```

The audit verifies query order, labels, vocabulary, unique predictions, validation choices, hashes and recomputed scores. Add `--require-reference` only for the archived four-branch run. It additionally requires agreement with every reported score to three decimal places. Omit this flag for independent fits. For a historical two-branch run, `--scope found` checks the available cities. A missing or null STHGCN entry uses the paper baseline in memory.

To repeat inference with one shared Field and the two sets of city checkpoints, run

```bash
python reeval_field15.py --old8 runs/gpu-20261227-163830   --extra runs/gpu-extra-20261227-170219 --device cuda:0 --name reeval15
```

The script checks the 15-epoch Field history, compares `field.pt` with epoch 015 tensor by tensor and reads each local `best.pt`. It uses the extra run’s data directory by default. Pass `--data` if you moved the files. Local models are reused. The original eight-city `refit.pt` remains compatible with `main.py eval` and retains its own Field.

## Reference results

The archived evaluation used a single fifteen-city Field and the existing local models. Below are the reported percentages, macro-averaged over 15 cities with 171,568 test queries. The [paper](https://arxiv.org/abs/2505.11239) provides the STHGCN baseline in Tables 10 and 11.

| Method | Acc@1 | Acc@5 | NDCG@5 |
|:---|---:|---:|---:|
| STHGCN | 23.367 | 39.140 | 31.767 |
| PPT-17 | 20.220 | 37.046 | 29.072 |
| Field, full model’s β | 23.463 | 41.724 | 33.130 |
| Field, independently tuned β | 23.569 | 41.941 | 33.271 |
| **PPT-17 + Field** | **24.283** | **42.233** | **33.766** |

[Field15 references](surdpoi/reference/results.json) store reported scores rounded to 0.001 percentage point. These values are for comparison only. The report recomputes metrics from actual predictions. Rounding individual cities before averaging can change the last decimal. [Original CPU references](surdpoi/reference/legacy8.json) preserve the eight-city Top-5 hashes for exact comparisons. Fresh training may select different epochs.

## Model and protocol

1. **Prepare chronological histories.** Fix the STHGCN user and POI vocabulary from Train. Use only Train for fitting, Train plus validation for validation, and all splits for testing. Historical counts require timestamps strictly earlier than the target. Eligible trajectory terminals form the evaluation cohort.
2. **Fit a shared Field.** Interleave chronological batches from the fifteen training splits (665,555 eligible targets) for 15 epochs. The compressed normalization retains all background mass in the full softmax.
3. **Fit local models.** Encode the four input streams, their eleven interactions and a base block. The router uses 26 SURD components. PPT-17 combines the standardized neural score with sixteen statistics. Warm cities first fit Static and then train a controller on the frozen selected model. Dynamic cities train jointly.
4. **Select and evaluate.** Select epochs and then mixture coefficients by validation Acc@1 + Acc@5 + NDCG@5. Break ties by Acc@1 and finally by original order. For POI $j$ the combined logit is $s_j = \alpha s_j^{\mathrm{PPT}} + \beta \log m_j + \delta_j$. Here $m_j$ is background mass and $\delta_j$ is the field correction. The 21 positive-α settings determine the full model. Three α = 0 settings determine the independently tuned Field. The fixed Field takes β from the full model. Both Field controls retain the 26 SURD inputs. The test split is scored only after selection.

### Optional Field ablation

```bash
python ablate_field.py --device cuda:0 --compare runs/field15-eval-20261228-0038 --name field-no-surd
```

This separate experiment fits one fresh shared Field on all 15 training splits, with channels `104:130` zeroed during training, validation and testing. It preserves background mass, all other features and the model dimensions. It selects β on validation, skips PPT-17 training and writes a separate `field_no_surd.pt`, validation grids, predictions, `metrics.csv` and `summary.json`. The optional comparison reports the tuned Field score with SURD minus its score without SURD, in percentage points.

## Code map

| Path | Responsibility |
|:--|:--|
| [configs/base.yaml](configs/base.yaml) | Shared defaults and run settings |
| [surdpoi/data](surdpoi/data) | Split isolation, chronological event index, SURD snapshots and features |
| [surdpoi/model](surdpoi/model) | Sequence encoder, routing, PPT-17 scoring and Field |
| [training.py](surdpoi/training.py) · [io.py](surdpoi/io.py) | Optimization, best epoch, atomic snapshots and restart |
| [evaluation.py](surdpoi/evaluation.py) · [metrics.py](surdpoi/metrics.py) | Full ranking, validation selection and test scoring |
| [report.py](surdpoi/report.py) | Prediction checks, offline report, CSV, Markdown and LaTeX |
| [surdpoi/reference](surdpoi/reference) | Fixed data revisions, field column order, compatibility metadata and both sets of results |

## Storage and recovery

Default `run.checkpoints: best_last` retains selected and latest numbered checkpoints plus the optimizer and RNG state in `last.pt`. All epoch metrics remain available. Use `all` to retain every checkpoint. Resume with the same environment. An interrupted epoch runs again. Legacy run directories retain their previous layout.

## Reproducibility

```bash
python -m pip install pytest
python -m pytest -q tests/paper
python tests/paper/check_parity.py /path/to/original/fit /path/to/replay-of-same-weights
```

The comparison checks query IDs through their ledger hashes, labels, complete validation grids, selected epochs, test scores and actual Top-5 arrays. For two fits it also checks all selected model tensors and local epoch losses and validation scores.

The existing `SURD_POI_paper.zip` is the historical eight-city archive. Use the checked-out source for this version. Run `python tools/export_paper.py SURD_POI_15city.zip` to create a fresh export that includes verified local datasets.
