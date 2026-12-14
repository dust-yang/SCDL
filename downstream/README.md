# Label reuse

E3.1 evaluates automatic delays as supervisory information for independent MLP and RF models. Human-only uses the selected true labels; Human + TempoAnno fills the remaining positions with fixed automatic labels. Ratios are 0, 10, 25, 50, 75 and 100%; 0% has only automatic labels and 100% is shared. Nested label subsets are identical across models. The simulated human-label budget excludes the 20 original TempoAnno references.

E3.2 evaluates Raw, TempoAnno and Oracle I/O alignment with LSTM and TSMixer-style networks. Each model predicts the response at the last index of a 25-sample input history, with stride one and identical target indices. This is offline response modeling using previously annotated records, not online forecasting with unknown response observations. The reference labels are used only for Oracle alignment and evaluation in E3.2.

## Inputs and execution

The shared ARX dataset is read from `data/ARX` at the repository root. UL train/test truth is included in the dataset, together with five fixed automatic-label CSVs at `downstream/labels/<seed>/tempo.csv`. The label manifest checks the SHA-256 digest and the reader verifies all 1,491 window IDs (1,065 train and 426 test). Alternatively regenerate the fixed labels using a completed ARX run:

```bash
python downstream/prepare_labels.py --run-dir results/ARX/1/<timestamp>
```

Repeat for all five seeds. Newly generated labels need not be numerically identical to the archived paper inputs; use the archived inputs for fixed-label replication. The export script never reads truth.

Run from the repository root:

```bash
python downstream/code/main.py --task 3.1 --seed 1 --device cpu
python downstream/code/main.py --task 3.2 --seed 1 --device cpu
python downstream/code/summarize.py
```

Neural training uses 1,200 updates, batch size 32, AdamW. RF uses 100 trees and four jobs by default. Use `--device cuda` for GPU training and `--smoke` only for a short integration test. The original E3 entry point defaults to CUDA for neural models. MLP estimates continuous delay from the expected value of its 26 candidate probabilities; RF uses scalar regression. E3.1 MAE/RMSE/R² use continuous predictions, accuracy rounds to integer steps. Normalization uses training observations only.

The five seeds produce 130 runs (100 in E3.1, 30 in E3.2). Output is stored under `downstream/results/`; formal summaries require one complete non-smoke run per combination.

## References

See [downstream model references](../REFERENCES.md#downstream-models-e3) for MLP, random forest, LSTM and TSMixer. The TSMixer-style network is a task-specific implementation, not the complete original forecasting model.
