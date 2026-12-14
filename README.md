# TempoAnno

Semi-supervised automatic annotation of temporal dependencies in industrial time series.

TempoAnno learns candidate-conditioned temporal relations from a small set of reference labels and unlabeled observations. A shared candidate decision mapping and explicit decomposition of immediate feedback and continuation value produce a sequence of delay labels.

## Setup

Python 3.11+ is recommended. Install PyTorch for the intended device and the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python code/dataset.py --check
```

Run the commands below from the repository root. The main TempoAnno and baseline experiments use CPU. CUDA is supported, but exact numerical agreement across devices and library versions is not guaranteed.

The experiments were run on a Windows 11 (64-bit) laptop with an Intel Core i7-10750H (6 cores, 12 threads), 16 GB RAM and an NVIDIA GeForce RTX 2070 Max-Q. E7 used Python 3.11.18 and PyTorch 2.6.0+cpu. The original E1–E6 environment used Python 3.12.7 and PyTorch 2.6.0+cu126; device-specific settings are given in the experiment instructions. The reported NumPy, SciPy, pandas and Matplotlib versions are identical in both environments. See [environment notes](ENVIRONMENT.md) for the CPU setup and recorded package versions.

## Data

`data/` contains the processed TEP-derived ARX, SOPDT and Wiener–Hammerstein (W–H) semi-synthetic datasets and the Batch Distillation dataset for E7, not the original process datasets or simulators. The TEP main split uses 20 reference labels, 1,065 unlabeled training windows and 426 test windows. Each label corresponds to a 100-sample output window; the candidate range is 0–25 sampling steps (0–15 min).

See [data documentation](data/README.md) for construction, splits and sources, and [Batch Distillation](data/Batch-Distillation/README.md) for the E7 dataset, including its source download and construction scripts. Observations, reference labels and evaluation truth are stored separately in each dataset. All evaluation labels are included in this repository; UL truth is not a training input to TempoAnno. Check the datasets with:

```bash
python code/dataset.py --require-truth
```

## TempoAnno (E1, E5)

Train and annotate without evaluation truth:

```bash
python code/main.py --mechanism ARX --seed 1 --device cpu --skip-test
```

Run training, evaluation and annotation:

```bash
python code/main.py --mechanism ARX --seed 1 --device cpu
python code/main.py --mechanism SOPDT --seed 1 --device cpu
python code/main.py --mechanism Wiener-Hammerstein --seed 1 --device cpu
```

Repeat for seeds `1, 11, 101, 1001, 2026`. Each mechanism is trained independently. The default settings are those of the main TempoAnno protocol:

| Setting | Value |
|---|---:|
| Few-shot epochs (three models, seeds s, s+1, s+2) | 100 |
| Warm-start updates | 174 |
| Decision updates | 1200 |
| Relation update interval / updates per refresh | 100 / 174 |
| Reference labels for few-shot / direct supervision / calibration | 20 / 16 / 4 |
| Candidate classification / supplementary score weights | 0.01 / 0.25 |
| Score calibration scale | 0.05 |
| History length / decision horizon / discount | 3 / 6 / 0.95 |
| Maximum within-bin shift / Gaussian scale | 0.25 / 0.18 |
| Quadrature nodes per candidate | 5 |
| Local relation / anchor feedback weights | 0.35 / 0.25 |
| First-/second-order path coefficients | 2.058996 / 3.055138 |
| Value regularization scale | 0.005 |
| Few-shot AdamW learning rate / weight decay | 0.001 / 0.0001 |
| Relation AdamW learning rate / weight decay | 0.0002 / 0.00001 |
| Critic / value / actor / weight / temporal Adam learning rates | 0.001 / 0.001 / 0.0005 / 0.003 / 0.0005 |

Anchor selection uses three-model agreement and the primary model's 90th-percentile candidate margin. Anchors are used only in the decision reward. Teacher embeddings are used only during warm start. UL evaluation truth is not used in TempoAnno training, reward construction or checkpoint selection.

Runs are saved under `results/<mechanism>/<seed>/<timestamp>/`. The final checkpoint is `1200_pre.pt`. For a run trained with `--skip-test`, evaluate it separately:

```bash
python code/main.py --phase test --run-dir results/ARX/1/TIMESTAMP
python code/summary.py --device cpu
```

The summary averages repeats within each seed, then reports means and sample standard deviations across seeds. Use the fixed final checkpoint and one completed run per seed for the main CPU protocol. Delay errors use integer steps; consecutive differences are evaluated within records.

For independent annotation, provide an NPZ with finite one-dimensional `x` and `y` arrays of equal length (at least 125 samples), using the same sampling and scaling as the training data:

```bash
python code/conlabel.py --run-dir results/ARX/1/TIMESTAMP --input observations.npz --output labels
```

The output includes integer labels, continuous actions and candidate supports. Candidate supports are not calibrated probabilities of label correctness.

## Baselines (E1)

The default runs use fixed training budgets, not test-based checkpoint selection during the run:

```bash
python run_baselines.py --method all --device cpu
python run_baselines.py --method timesiam --device cpu --seeds 1
```

| Argument | Model | Default budget |
|---|---|---|
| `tcn` | Supervised TCN | 1200 updates |
| `mt` | Mean Teacher | 600 updates |
| `hpl` | Heteroscedastic-PL | 10 epochs |
| `rcus` | SSR-RCUS | 100 epochs |
| `timesiam` | TimeSiam + delay head | 100 pretraining / 50 fine-tuning epochs |
| `uws` | UWS | Gaussian graph estimation |
| `dugong` | Dugong-Ordinal | Two-scale inference |

The five learning baselines use the five main seeds; UWS and Dugong are evaluated once. These implementations adapt the published methods to the delay-labeling task, with approximate UWS and Dugong adaptations. Test-set diagnostics were used in baseline development, so this is not a strictly blind benchmark. Outputs are stored under `results/baselines/`. Use `--smoke` only for an integration test.

## Ablation (E2)

The paired ablations use the same initial HyRSM++ output as the preselected full ARX run for each seed. Run each of `A1`, `A2`, `A3`, `B`, `C`, for example:

```bash
python experiments/ablation/main.py --ablation A1 --seed 1 --device cpu --fewshot-source results/ARX/1/TIMESTAMP
```

| Option | Relation learning | Actor | Value | Anchors |
|---|---|---|---|---|
| full | Dynamic + relation | Shared | R + continuation | Yes |
| A1 | Dynamic + relation | Whole-set | R + continuation | Yes |
| A2 | Dynamic + relation | Shared | Full Q | Yes |
| A3 | Dynamic + relation | Whole-set | Full Q | Yes |
| B | Relation only | Shared | R + continuation | Yes |
| C | Dynamic + relation | Shared | R + continuation | No |

A2/A3 retain reward information as critic input. B replaces unlabeled dynamic updates with draws from the same references after warm start; it retains embedding distillation during warm start. C removes anchor reward only. See [experiment notes](experiments/README.md) for the paired protocol and summary command.

## Label reuse (E3)

The five fixed TempoAnno label CSVs used in E3 are included in `downstream/labels/`. Run:

```bash
python downstream/code/main.py --task 3.1 --seed 1 --device cpu
python downstream/code/main.py --task 3.2 --seed 1 --device cpu
python downstream/code/summarize.py
```

Repeat training for all five seeds before generating the formal summary. E3.1 uses MLP and random forest. E3.2 uses LSTM and a TSMixer-style model for offline response modeling with precomputed alignments. See [downstream/README.md](downstream/README.md) for the fixed-label protocol, original device default and label regeneration. Oracle alignment and simulated human supervision use designated truth only within E3.

## Operating conditions (E4)

```bash
python experiments/holdout/main.py --held-mode 1 --seed 1 --device cpu
```

Repeat for held modes 1–6 and all five seeds. Mode 6 can reuse the main ARX run. The fold-specific split excludes the held mode from fitting, calibration and anchor selection; all six R04 records are tested. See [experiment notes](experiments/README.md).

## Candidate evidence (E6)

```bash
python experiments/evidence/main.py --run-dir results/ARX/1/TIMESTAMP --mechanism ARX
```

Run on each preselected main ARX, SOPDT and W–H endpoint. This is post-training analysis. NCC and OE use local observations only, with no reference labels or true response parameters. The final figure uses NCC, OE(1), OE(2) and TempoAnno; sLSTM ranks and actual rounded actions are used for the correction table. See [experiment notes](experiments/README.md) for aggregation.

## Cross-process evaluation (E7)

Train TempoAnno, Supervised TCN and TimeSiam independently on the processed Batch Distillation dataset. The sample interval is 1 s, the window length is 240 samples, and the candidate range is 0–90 s. All methods use the same 20 reference labels and evaluate 454 windows; methods using unlabeled training observations access 1,716 windows. The label denotes the peak of a distributed response kernel rather than a pure input shift.

Run all five seeds with three concurrent CPU tasks (each uses one thread):

```bash
python experiments/cross_process/run.py --jobs 3 --seeds 1 11 101 1001 2026
python experiments/cross_process/summary.py --run-dir results/E7/TIMESTAMP --plots
```

Use `--dry-run` to list the tasks. All training starts independently; the fixed budgets match E1. The default run saves numeric outputs without plotting. See [experiment notes](experiments/README.md#e7-cross-process-evaluation) for individual runs, data verification and aggregation.

## Repository layout

```text
code/                  TempoAnno
baselines/             Adapted labeling baselines
run_baselines.py       Baseline entry point
downstream/            Label reuse and response modeling
experiments/           Ablation, held-mode, evidence and cross-process evaluation
data/                  Processed semi-synthetic datasets
requirements.txt       Dependencies
REFERENCES.md          Method and model references
```

This repository includes the main TempoAnno implementation and experiment entry points for E1–E7. The dedicated summaries cover the fixed endpoints and the final E4, E6 and E7 comparisons; intermediate outputs are available from the individual runs. No checkpoints, training logs, performance tables or historical experiments are distributed here. Evaluation truth and fixed downstream labels are included as separate inputs. The latter are used only for E3 label reuse.

## Citation

Cite the accompanying TempoAnno manuscript and identify the repository version used. See [REFERENCES.md](REFERENCES.md) for the methods on which the implementations are based. For the TEP-derived datasets, cite Liu, Li and He (2024) and Downs and Vogel (1993); for Batch Distillation, cite Arweiler et al. (2026). See [data sources](data/README.md#sources).
