# Experiment protocols

Run commands from the repository root. The five primary seeds are `1 11 101 1001 2026`. Replace `RUN`, `TIMESTAMP` and lists of runs with actual paths. Standard runs do not generate figures; summaries with `--plots` are optional.

## 5.2 Overall annotation performance

```bash
python experiments/tep/main.py --mechanism ARX --seed 1 --device cpu
python experiments/run_baselines.py --method all --seeds 1 11 101 1001 2026 --device cpu
python experiments/tep/summary.py --runs RUN1 RUN2 RUN3 RUN4 RUN5
python experiments/main_analysis.py --tano-runs RUN1 RUN2 RUN3 RUN4 RUN5 --baseline-runs BASELINE1 BASELINE2
```

Pass all selected baseline run folders to `main_analysis.py` for the trajectory, change distribution, RSA, Top-K and aligned support analysis. UWS and Dugong use single inference runs. Baseline default `--phase train` fits the final model with the fixed budget. Baseline budgets: TCN 1200 updates; Mean Teacher 600; HPL 10 epochs; SSR-RCUS 100 epochs; TimeSiam 100 pretraining and 50 fine-tuning epochs (fine-tuning LR 0.001). Other settings reside in the baseline code. UWS uses Gaussian moment estimation and Dugong uses two-scale ordinal estimation.

BD uses the same framework and independently fitted baselines:

```bash
python experiments/cross_process/run.py --methods TANO tcn mt timesiam uws dugong --seeds 1 11 101 1001 2026 --device cpu --jobs 1
python experiments/cross_process/run.py --methods hpl rcus --seeds 1 11 101 1001 2026 --device cuda --jobs 1
```

The queues create separate `outputs/BD/TIMESTAMP/` folders. Copy the two GPU method folders under `baselines/` into the selected CPU queue's `baselines/` directory for a combined summary (do not overwrite a completed method). Then run:

```bash
python experiments/cross_process/summary.py --run-dir outputs/BD/TIMESTAMP
```

The BD UWS covariance uses fixed diagonal loading if the minimum eigenvalue is nonpositive. Its raw covariance and loading are retained in the checkpoint. Use `--dry-run` to inspect the queue. Device and CUDA determinism options are documented in `--help`.

### TANO optimization

| Setting | TEP | BD |
|---|---:|---:|
| Few-shot models / epochs each | 3 / 100 | 3 / 100 |
| Prior transfer updates | 174 | 174 |
| Independent updates before RL | 0 | 1218 |
| Encoder LR | 2e-4 | 2e-4 |
| Independent AdamW epsilon / CE weight | 1e-8 / 0.01 | 1e-6 / 0.02 |
| Refresh interval (RL updates) | 100 | 100 |
| Refresh updates | 174 | 87 |
| RL updates | 1200 | 200 |
| Fixed endpoint | 1200_pre | 200_pre |

BD warm-up and refresh use AdamW epsilon 1e-8 and CE weight 0.01; refresh LR 5e-5, clipping 0.5; independent LR 2e-4, clipping 1.0. TEP retains the original implementation. The final endpoint precedes any further refresh. Both models use history length 3, horizon 6, discount 0.95, maximum interval shift 0.25, Gaussian scale 0.18 and five quadrature nodes. Remaining constants are defined alongside the corresponding model and training code.

## 5.3 Paired ablation

A1 replaces the shared candidate-conditioned Actor; A2 replaces explicit value decomposition; A3 applies both replacements; B removes dynamic response learning; C removes anchor rewards. `full` is the intact framework with ablation diagnostics enabled. Repeat for five seeds:

```bash
python experiments/ablation/main.py --ablation full --seed 1 --device cpu --fewshot-source RUN
python experiments/ablation/main.py --ablation A1 --seed 1 --device cpu --fewshot-source RUN
```

Repeat A1 for A2, A3, B and C. `RUN` is the matching seed's completed main ARX run, or the corresponding full ablation run. Reuse checks training-data digests, seed group and epoch count. Supply all 30 ablation runs (including `full`) to:

```bash
python experiments/ablation/summary.py --runs RUN1 RUN2 RUN3
```

The summary reports final metrics, COR/DAM/NC and paired interactions. Checkpoint-wise predictions, scores and correction statistics are retained only in these ablation runs for Figs. 9–11 and Table 7.

## 5.4 Label reuse

The fixed automatic labels used in the paper are included as experimental inputs at `data/annotation_labels/<seed>/TANO.csv`. The reader checks their manifest and all 1491 window identities. They are not used by the annotation model. Alternatively, export labels from each newly trained main ARX run:

```bash
python experiments/downstream/prepare_labels.py --run-dir RUN
```

Repeat for the five seeds, then use `--labels outputs/annotation_labels` to use the regenerated labels. These need not be bitwise identical to the fixed inputs.

### 5.4.1 Supervision reuse

MLP and RF use candidate correlation, squared-difference and first-difference features. Human-only uses selected true labels; Human + TANO fills other positions with automatic labels. Nested ratios: 0, 10, 25, 50, 75, 100%. The original 20 references are not counted in this downstream budget.

```bash
python experiments/downstream/code/main.py --task supervision --model mlp --seeds 1 11 101 1001 2026 --device cuda
python experiments/downstream/code/main.py --task supervision --model rf --seeds 1 11 101 1001 2026 --device cpu
```

### 5.4.2 Offline response modeling

LSTM, TSMixer-style, DLinear, PatchTST, TiDE and TimeMixer use the same 25-sample input history, stride 1 and target indices. Raw, TANO and Oracle (Ground Truth) alignment differ only in the time correspondence. This is offline response modeling, not online forecasting.

```bash
python experiments/downstream/code/main.py --task response --seeds 1 11 101 1001 2026 --device cuda --steps 1200 --batch 32
python experiments/downstream/code/summarize.py --task all
```

Add `--plots` to the summary only if figures are needed.

## 5.5 Unseen operating conditions

```bash
python experiments/holdout/main.py --held-mode 1 --seed 1 --device cpu
python experiments/holdout/compare_modes.py --runs RUN1 RUN2 RUN3
```

Run each held mode (1–6) for each seed; the main ARX run can supply Mode 6. Pass all 30 selected runs to the comparison. The original split is not overwritten: fold records are prepared under the new run directory. Seen accuracy averages the five folds in which the same mode is seen before seed-level aggregation.

## 5.6 Annotation analysis

Train the full TANO independently on ARX, SOPDT and Wiener–Hammerstein:

```bash
python experiments/tep/main.py --mechanism SOPDT --seed 1 --device cpu
python experiments/tep/main.py --mechanism Wiener-Hammerstein --seed 1 --device cpu
python experiments/evidence/main.py --run-dir RUN --mechanism SOPDT
python experiments/evidence/summary.py --inputs ANALYSIS1 ANALYSIS2 ANALYSIS3 --plots
```

Pass all 15 analysis folders (one for each mechanism and seed) to the summary. NCC, OE(1), OE(2) and final TANO support are compared. OE uses least-squares fitting with bias and homogeneous response terms and poles 0.2–0.9 (step 0.1) and 0.95. Relative support is min–max normalized within each window, with constant scores set to zero; invalid offsets are excluded. Truth is used for evaluation/alignment only.

## Output conventions

`--phase fewshot`, `--phase train --run-dir RUN` and `--phase test --run-dir RUN` allow stages to be run separately. Completed stages are not overwritten. Interrupted training is not resumable mid-stage. TANO final metrics use accuracy as a fraction; aggregate scripts may report percentages. Errors are in delay steps (36 s for TEP, 1 s for BD); adjacent differences never cross records. All random-run summaries use sample SD. Model weights and final distributions remain available for inference.
