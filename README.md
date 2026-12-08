# Study 1: Knowledge Tracing Benchmark

How well can a model predict whether a student will answer their next item correctly? This Python benchmark compares nine lightweight knowledge tracing (KT) baselines on item-level responses from DigiArvi/EQTd and ASSISTments 2009-2010. It holds out students rather than individual responses, then exports model scores, per-response probabilities, and figures.

## View the saved results

| Dataset | Results | Figures |
| --- | --- | --- |
| DigiArvi/EQTd | [Model summary](kt_benchmark/output/digiarvi_25_itemwise/metrics_summary.md) | [Metric bars](kt_benchmark/output/digiarvi_25_itemwise/plots/summary/metric_bars.png) |
| ASSISTments 2009-2010 | [Model summary](kt_benchmark/output/assistments_09_10_itemwise/metrics_summary.md) | [Metric bars](kt_benchmark/output/assistments_09_10_itemwise/plots/summary/metric_bars.png) |
| Both datasets | [Combined CSV](kt_benchmark/output/compare_assistments_09_10_itemwise_vs_digiarvi_25_itemwise/metrics_summary_both.csv) | [Comparison chart](kt_benchmark/output/compare_assistments_09_10_itemwise_vs_digiarvi_25_itemwise/comparative_grouped_bars.png) |

These are checked-in run artifacts, not guaranteed results of a fresh run. See [Interpreting the results](#interpreting-the-results) before comparing model scores.

## Quick start

Run these commands from the directory containing `data/` and `kt_benchmark/`. Use a recent Python 3 release (for example, 3.13); dependency versions are not pinned.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn matplotlib seaborn
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m kt_benchmark.run_benchmark
.\.venv\Scripts\python.exe -m kt_benchmark.plot_results
```

macOS/Linux (shell):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy pandas scipy scikit-learn matplotlib seaborn
.venv/bin/python -m pip install torch
.venv/bin/python -m kt_benchmark.run_benchmark
.venv/bin/python -m kt_benchmark.plot_results
```

The default input is DigiArvi. The benchmark writes metrics and predictions to `kt_benchmark/output/`; plotting reads those artifacts and writes to `kt_benchmark/output/plots/`. CPU is sufficient. You can omit the `torch` install: DKT, FKT, and CLKT will report missing PyTorch while the other models can run. `tabulate` is optional for Markdown table formatting. The remaining examples use `python` to mean your environment's interpreter.

## Compare two datasets

Default comparison:

```sh
python -m kt_benchmark.run_multi_benchmark
```

Explicit dataset paths:

```sh
python -m kt_benchmark.run_multi_benchmark --datasets "data/assistments_09_10_itemwise.csv" "data/DigiArvi_25_itemwise.csv"
```

Reuse existing per-dataset results:

```sh
python -m kt_benchmark.run_multi_benchmark --reuse
```

The first two commands train each dataset independently and generate per-dataset plots; the default selects bundled ASSISTments then DigiArvi. `--reuse` skips training, requires both per-dataset `metrics_summary.csv` files, and regenerates per-dataset and comparative plots. Keep the associated prediction files and matching input CSVs for full plots. `--reuse` can be combined with `--datasets`.

Results land in `kt_benchmark/output/<tag>/` and `kt_benchmark/output/compare_<tag1>_vs_<tag2>/`; tags are derived from filenames. The comparison directory contains `metrics_summary_both.csv` and `comparative_grouped_bars.png`/`.pdf`. Reruns can overwrite tracked outputs. The multi runner uses `BASE_DIR/kt_benchmark/output` directly, so changing `OUTPUT_DIR` alone only redirects single-run and standalone plotting. Use distinct dataset basenames.

## Data and configuration

Use [`data/DigiArvi_25_itemwise.csv`](data/DigiArvi_25_itemwise.csv) as the default DigiArvi input and [`data/assistments_09_10_itemwise.csv`](data/assistments_09_10_itemwise.csv) as the ASSISTments comparison dataset. The EQTd workbook `data/EQTd_DAi_25_cleaned 3_1 for Prince.xlsx` is included as a reference and is not read by the runner; no conversion workflow is supplied.

Each CSV has one row per event.

| Column | Meaning |
| --- | --- |
| `IDCode` | Stable learner identifier, needed for the student-level split. |
| `orig_order` | Chronological order within learner; reconstructed from CSV order if absent. |
| `item` | Item identifier; `item_index` is a fallback in some models. |
| `group` | Skill, knowledge component (KC), or dataset-specific grouping; needed for BKT, GKT, and AdaptKT. |
| `response` | Numeric 0/1 target. |
| `response_time_sec` | Optional numeric seconds used by applicable models. |
| `sex` | Optional value normalized to `M`/`F`/`U` and used as a feature by some models. |

Use the full schema for comparability. Supply complete IDs and unambiguous within-learner order.

For a single run, change `INPUT_CSV` and optionally `OUTPUT_DIR` in [`kt_benchmark/config.py`](kt_benchmark/config.py); use the matching config and input when plotting.

The default reproducibility settings are `MIN_STUDENT_EVENTS = 5`, `TEST_SIZE = 0.2` by student, `RANDOM_STATE = 42` for the split, and `TRAIN_TIME_BUDGET_S = 120` where respected (not a hard timeout). Record the data revision and row order, config, environment (`python -m pip freeze`), and hardware. Exact reproduction is not guaranteed.

## Models at a glance

| Result identifier | Implementation | Description |
| --- | --- | --- |
| Rasch1PL | [`rasch.py`](kt_benchmark/models/rasch.py) | 1PL item difficulty and student ability. |
| BKT | [`bkt.py`](kt_benchmark/models/bkt.py) | Bayesian mastery via grid-fitted parameters; global fit by default, with evaluation within student/group. |
| LogisticRegression | [`logreg.py`](kt_benchmark/models/logreg.py) | Sparse next-step tabular features. |
| DKT | [`dkt.py`](kt_benchmark/models/dkt.py) | Minimal LSTM (PyTorch). |
| GKT | [`gkt.py`](kt_benchmark/models/gkt.py) | Mastery smoothing on a group co-occurrence graph. |
| TIRT | [`tirt.py`](kt_benchmark/models/tirt.py) | Temporal logistic baseline. |
| FKT | [`mtl.py`](kt_benchmark/models/mtl.py) | Shared MLP for correctness and auxiliary response time (PyTorch). |
| CLKT | [`contrastive.py`](kt_benchmark/models/contrastive.py) | Contrastive item embedding pretraining with a supervised classifier (PyTorch). |
| AdaptKT | [`adapt.py`](kt_benchmark/models/adapt.py) | CORAL alignment between group-defined domains within one dataset. |

These are lightweight representatives, not full paper replications.

## Interpreting the results

- Most models score events after the first response in each learner sequence, using different available context. BKT drops the first valid response per learner/group, and AdaptKT scores only target-group rows; missing labels, filtering, and model-specific behavior also affect coverage. Check `n`, `error`, and align on identical `df_row_index` values within the same run before making head-to-head claims.
- AdaptKT uses unlabeled target features from test rows for alignment (and can use target-event response time when present). The two-dataset runner is two independent benchmarks, not transfer learning from one dataset to the other. Report these results as offline benchmarks; feature availability and demographics matter for deployment, and this is not a fairness evaluation.
- ROC AUC and average precision assess ranking; accuracy, precision, recall, and F1 use 0.5; lower is better for log loss and Brier. Some metrics are unavailable on a single-class subset. Compare AP and thresholded metrics in the context of cohort/class mix. One split is not a significance or uncertainty estimate.

## Output reference

| Artifact | Contents |
| --- | --- |
| `metrics_summary.csv` / `metrics_summary.md` | One row per attempted model. Start with `n` and any `error` when interpreting a row. |
| `preds_<model>.csv` | `y_true`, `y_prob`, and `df_row_index` when provided. `df_row_index` is the index in the processed frame, not the raw physical CSV line. |
| `preds_<model>__viz.csv` | Optional plotting-only predictions; these may cover extra rows. |
| `details.json` | Model-specific details and runtime, not a complete run manifest. |
| `_columns_present.json` | Recognized input columns. |
| `plots/summary/` and `plots/per_model/` | Examples include ROC/PR curves, calibration plots, confusion matrices, and trajectories where available. |

Troubleshooting:

- Root/module import errors: run commands from the directory containing `data/` and `kt_benchmark/`, using the `python -m` forms shown above.
- Missing PyTorch rows: install `torch` to run DKT, FKT, and CLKT, or use the non-PyTorch models.
- Reuse errors about missing summaries: train both datasets first or make sure both per-dataset `metrics_summary.csv` files exist at the paths expected from their filename tags.
- If high cardinality slows sparse linear runs, note that `LINEAR_USE_GROUP = False` changes the feature set; record it when using that setting.
