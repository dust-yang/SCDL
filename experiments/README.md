# Experiment protocols

Run from the repository root. Use seeds `1, 11, 101, 1001, 2026`, CPU for the main protocol, and the fixed final `1200_pre` checkpoint. Replace `TIMESTAMP` and the example paths with the actual run directories. Select runs before inspecting test accuracy.

## E2: paired ablation

Use `experiments/ablation/main.py` with `--ablation {full,A1,A2,A3,B,C}`. The default data are ARX. Provide `--fewshot-source` to reuse the same seed's preselected full run. This copies only the few-shot stage after checking training-data digests, seed group and epoch count. A1/A2/A3/B/C keep the original training budgets. For B, the original response head remains in the model for initialization compatibility, but its dynamic readout is disabled. For A2/A3, `continuation_value` in saved diagnostics means Q minus R.

Outputs: `results/ablation/<ablation>/<seed>/<timestamp>/`. Summarize by explicitly passing one full and five ablated run directories per seed (30 total):

```bash
python experiments/ablation/summary.py --runs RUN1 RUN2 ... RUN30
```

The summary reports means and sample standard deviations, COR/DAM/NC, and the paired net-correction interaction. The original evaluation also saves checkpoint-wise metrics and predictions for mechanism analysis.

## E4: leave one mode out

Use `experiments/holdout/main.py --held-mode MODE --seed SEED --device cpu`. The original record order is preserved by swapping Mode 6 with the selected held mode. Each fold has 20 DL labels, 15 training records and 6 test records. Fold data and `split.json` are generated under the run directory; the shared datasets are not changed. Mode 6 uses the main ARX split.

Outputs: `results/holdout/Mode<mode>/<seed>/<timestamp>/`. For the per-fold endpoint summary:

```bash
python experiments/holdout/summary.py
```

For the seen/unseen comparison in the paper, explicitly pass one run per mode and seed (including the main ARX runs if used for Mode 6):

```bash
python experiments/holdout/compare_modes.py --runs RUN1 RUN2 ... RUN30
```

For each seed, seen accuracy is averaged across the five folds in which a mode is seen, then summarized across seeds. Unseen accuracy and error metrics are summarized across seeds; the Average row first averages modes within each seed. Outputs are `seen_unseen.csv` and `unseen_metrics.csv`.

## E6: candidate evidence

Use `experiments/evidence/main.py --run-dir RUN --mechanism ARX` (or `SOPDT`, `Wiener-Hammerstein`). Each run must include its fixed final test NPZ and the primary few-shot checkpoint. `--no-teacher` is sufficient if only the final four-curve figure and correction table are needed. No retraining is performed.

The original local identification uses NCC and output-error fitting; OE searches poles `(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)`. The first- and second-order models use the corresponding filtered input, offset and homogeneous response terms, with least-squares fitting within each window. The additional ARX-LS and teacher diagnostics remain in the raw output. Per-window relative support is min-max normalized; equal scores become zero. The aligned means exclude invalid candidate offsets. True labels are used only for evaluation and alignment. The TempoAnno label is the rounded action, not a replacement by policy argmax.

Outputs: `results/evidence/<mechanism>/<seed>/<timestamp>/`. For Fig. 17 and Table 13, provide one analysis directory (or its `candidate_evidence.npz`) for each mechanism and seed (15 total):

```bash
python experiments/evidence/summary.py --inputs ANALYSIS1 ANALYSIS2 ... ANALYSIS15
```

The summary writes `aligned.csv`, `decision_by_seed.csv`, `decision.csv`, and a four-curve figure (PDF and PNG). Rank ties use mean rank. Top-1, Top-3 and mean rank are seed means; counts are accumulated across the five seeds. These aggregation scripts read predictions and do not change training.


## E7: cross-process evaluation

E7 compares TempoAnno with the two strongest E1 learning baselines, Supervised TCN and TimeSiam, on `data/Batch-Distillation`. All three methods are trained independently on this dataset, not transferred from TEP. The same 20 fixed references are used by every seed. The UL training and test splits contain 1,716 and 454 windows respectively. Evaluation truth is separate from training observations. Delay errors are in seconds; the 431 adjacent test pairs are computed within records.

```bash
python experiments/cross_process/code/dataset.py --require-truth
python experiments/cross_process/run.py --jobs 3 --seeds 1 11 101 1001 2026
```

The queue starts the three methods for seed 1, then dispatches the next task as a slot becomes free. Each run uses one CPU thread and a fresh model. TempoAnno uses three 100-epoch few-shot models, 174 warm-start updates, a 100-update refresh interval with 174 relation updates per refresh, and 1,200 decision updates. TCN uses 1,200 updates; TimeSiam uses 100 pretraining epochs and 50 fine-tuning epochs (learning rate 0.001). The fixed endpoint is evaluated; test labels do not select checkpoints.

Individual runs:

```bash
python experiments/cross_process/code/main.py --seed 1
python experiments/cross_process/run_baselines.py --method tcn --seed 1
python experiments/cross_process/run_baselines.py --method timesiam --seed 1
```

The queue writes `results/E7/<timestamp>/tempo/<seed>/<timestamp>/`, `baselines/<method>/<seed>/`, `logs/` and `queue_status.json`. Aggregate a complete queue:

```bash
python experiments/cross_process/summary.py --run-dir results/E7/TIMESTAMP
python experiments/cross_process/summary.py --run-dir results/E7/TIMESTAMP --plots
```

The summary requires all five seeds and reports the sample standard deviation across seeds in `aggregate.csv`; `seed_summary.csv` contains individual results. The optional figure displays seed-level variation. Internal candidate scores, anchors, local labels and decision corrections remain available in the TempoAnno run outputs. The main comparison includes only the three complete methods. Plotting is optional (`--plots` for individual runs or the summary) so the default training/evaluation path does not import a plotting backend. No previously fitted models or numerical results are bundled with E7.
