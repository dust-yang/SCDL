# Experiment protocols

Run from the repository root. Use seeds `1, 11, 101, 1001, 2026`, CPU for the default protocol, and the fixed final `1200_pre` checkpoint. Replace `TIMESTAMP` and the example paths with the actual run directories. Select runs before inspecting test accuracy.

## E2: paired ablation

Use `experiments/ablation/main.py` with `--ablation {full,A1,A2,A3,B,C}`. The default data are ARX. Provide `--fewshot-source` to reuse the same seed's full run. This copies only the few-shot stage after checking training-data digests, seed group and epoch count. A1/A2/A3/B/C keep the same training budgets. For B, the response head remains in the model for initialization compatibility, but its dynamic readout is disabled. For A2/A3, `continuation_value` in saved diagnostics means Q minus R.

Outputs: `results/ablation/<ablation>/<seed>/<timestamp>/`. Summarize by explicitly passing one full and five ablated run directories per seed (30 total):

```bash
python experiments/ablation/summary.py --runs RUN1 RUN2 ... RUN30
```

The summary reports means and sample standard deviations, COR/DAM/NC, and the paired net-correction interaction. The evaluation also saves checkpoint-wise metrics and predictions for mechanism analysis.

## E4: leave one mode out

Use `experiments/holdout/main.py --held-mode MODE --seed SEED --device cpu`. The record order is preserved by swapping Mode 6 with the selected held mode. Each fold has 20 DL labels, 15 training records and 6 test records. Fold data and `split.json` are generated under the run directory; the shared datasets are not changed. Mode 6 uses the ARX split.

Outputs: `results/holdout/Mode<mode>/<seed>/<timestamp>/`. For the per-fold endpoint summary:

```bash
python experiments/holdout/summary.py
```

For the seen/unseen comparison, explicitly pass one run per mode and seed (including the ARX runs if used for Mode 6):

```bash
python experiments/holdout/compare_modes.py --runs RUN1 RUN2 ... RUN30
```

For each seed, seen accuracy is averaged across the five folds in which a mode is seen, then summarized across seeds. Unseen accuracy and error metrics are summarized across seeds; the Average row first averages modes within each seed. Outputs are `seen_unseen.csv` and `unseen_metrics.csv`.

## E6: candidate evidence

Use `experiments/evidence/main.py --run-dir RUN --mechanism ARX` (or `SOPDT`, `Wiener-Hammerstein`). Each run must include its fixed final test NPZ and the primary few-shot checkpoint. `--no-teacher` is sufficient if only the final four-curve figure and correction table are needed. No retraining is performed.

Local identification uses NCC and output-error fitting; OE searches poles `(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)`. The first- and second-order models use the corresponding filtered input, offset and homogeneous response terms, with least-squares fitting within each window. The additional ARX-LS and teacher diagnostics remain in the raw output. Per-window relative support is min-max normalized; equal scores become zero. The aligned means exclude invalid candidate offsets. True labels are used only for evaluation and alignment. The SCDL label is the rounded action, not a replacement by policy argmax.

Outputs: `results/evidence/<mechanism>/<seed>/<timestamp>/`. For the summary figure and table, provide one analysis directory (or its `candidate_evidence.npz`) for each mechanism and seed (15 total):

```bash
python experiments/evidence/summary.py --inputs ANALYSIS1 ANALYSIS2 ... ANALYSIS15
```

The summary writes `aligned.csv`, `decision_by_seed.csv`, `decision.csv`, and a four-curve figure (PDF and PNG). Rank ties use mean rank. Top-1, Top-3 and mean rank are seed means; counts are accumulated across the five seeds. These aggregation scripts read predictions and do not change training.
