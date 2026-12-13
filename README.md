# SCDL

Semi-supervised continuous delay labeling for industrial input–output sequences.

SCDL learns candidate-conditioned temporal relations from a small set of reference labels and unlabeled observations. A shared candidate decision mapping and explicit decomposition of immediate feedback and continuation value produce a sequence of delay labels.

## Setup

Python 3.11+ is recommended. Install PyTorch for the intended device and the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python code/dataset.py --check
```

Run the commands below from the repository root. SCDL and the baseline experiments use CPU. CUDA is supported, but results can differ across devices and library versions. Dependency ranges are provided instead of a lockfile.

## Data

`data/` contains the processed ARX, SOPDT and Wiener–Hammerstein (W–H) semi-synthetic datasets, not the raw TEP data or simulator. The default split uses 20 reference labels, 1,065 unlabeled training windows and 426 test windows. Each label covers a 100-sample output window; the candidate range is 0–25 sampling steps (0–15 min).

See [data documentation](data/README.md) for construction, splits and sources. Observations, reference labels and evaluation labels are included. UL truth is never used to train SCDL; E3 uses designated truth only for its label-reuse protocol. Check the datasets with:

```bash
python code/dataset.py --require-truth
```

## SCDL (E1, E5)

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

Repeat for seeds `1, 11, 101, 1001, 2026`. Each mechanism is trained independently. Default training settings:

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

Anchor selection uses three-model agreement and the primary model's 90th-percentile candidate margin. Anchors are used only in the decision reward. Teacher embeddings are used only during warm start. UL evaluation truth is not used in SCDL training, reward construction or checkpoint selection.

Runs are saved under `results/<mechanism>/<seed>/<timestamp>/`. The final checkpoint is `1200_pre.pt`. For a run trained with `--skip-test`, evaluate it separately:

```bash
python code/main.py --phase test --run-dir results/ARX/1/TIMESTAMP
python code/summary.py --device cpu
```

The summary averages repeats within each seed, then reports means and sample standard deviations across seeds. Use the fixed final checkpoint and one completed run per seed for the CPU protocol. Delay errors use integer steps; consecutive differences are evaluated within records.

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

The five learning baselines use the five seeds; UWS and Dugong are evaluated once. These implementations adapt the published methods to delay labeling; the UWS and Dugong adaptations are approximate. Baseline development used test-set diagnostics, so this is not a blind benchmark. Outputs are stored under `results/baselines/`. Use `--smoke` only for an integration test.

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

The five fixed SCDL label CSVs used in E3 are included in `downstream/labels/`. Run:

```bash
python downstream/code/main.py --task 3.1 --seed 1 --device cpu
python downstream/code/main.py --task 3.2 --seed 1 --device cpu
python downstream/code/summarize.py
```

Repeat training for all five seeds before generating the formal summary. E3.1 uses MLP and random forest. E3.2 uses LSTM and a TSMixer-style model for offline response modeling with precomputed alignments. See [downstream/README.md](downstream/README.md) for the fixed-label protocol, device default and label regeneration. Oracle alignment and simulated human supervision use designated truth only within E3.

## Operating conditions (E4)

```bash
python experiments/holdout/main.py --held-mode 1 --seed 1 --device cpu
```

Repeat for held modes 1–6 and all five seeds. Mode 6 can reuse the ARX run. The fold-specific split excludes the held mode from fitting, calibration and anchor selection; all six R04 records are tested. See [experiment notes](experiments/README.md).

## Candidate evidence (E6)

```bash
python experiments/evidence/main.py --run-dir results/ARX/1/TIMESTAMP --mechanism ARX
```

Run on one ARX, SOPDT and W–H endpoint per seed. This is post-training analysis. NCC and OE use local observations only, with no reference labels or true response parameters. The final figure uses NCC, OE(1), OE(2) and SCDL; sLSTM ranks and actual rounded actions are used for the correction table. See [experiment notes](experiments/README.md) for aggregation.

## Repository layout

```text
code/                  SCDL
baselines/             Adapted labeling baselines
run_baselines.py       Baseline entry point
downstream/            Label reuse and response modeling
experiments/           Ablation, held-mode evaluation and evidence analysis
data/                  Processed semi-synthetic datasets
requirements.txt       Dependencies
REFERENCES.md          Method and model references
```

The repository contains the SCDL implementation and entry points for E1–E6. Summary scripts cover the fixed endpoints and the final E4/E6 comparisons; intermediate outputs remain in each run directory. Checkpoints, logs, performance tables and experiment outputs are not included. UL truth is not used to train SCDL; the fixed E3 label files are used only in E3.

## Citation

If you use this code, please cite the SCDL paper. [REFERENCES.md](REFERENCES.md) lists the methods on which the implementations are based. For the TEP-derived datasets, cite Liu, Li and He (2024) and Downs and Vogel (1993); see [data sources](data/README.md#sources).
