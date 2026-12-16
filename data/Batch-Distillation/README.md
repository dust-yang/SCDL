# Batch Distillation

This processed semi-synthetic dataset is used in the main comparison (Section 5.2). It is derived from 119 experimental batch distillation runs (Arweiler et al., 2026). The input is constructed from the reflux-pump command P701 with a fixed platform excitation; the operating-condition mapping uses reboiler liquid temperature T703 and reflux flow FT704. The output is synthesized, not a measured plant response.

## Data layout

```text
Batch-Distillation/
  manifest.json
  semi-synthetic/{DL,UL_train,UL_test}/
  labels/DL/
  evaluation/window_labels/{UL_train,UL_test}/
  construction/
```

| Split | Records | Windows | Reference labels |
|---|---:|---:|---:|
| DL | 20 reference excerpts | 20 | 20 |
| UL_train | 75 | 1716 | 0 |
| UL_test | 23 | 454 | 0 |

The upstream split contains 20 DL runs, 75 training runs and 24 test runs, grouped by material system and operating point. Run002 has no complete test window and is excluded. The 20 DL excerpts are selected once from the 37 published reference windows using `numpy.random.default_rng(1).choice(37, 20, replace=False)` (sorted indices in record/window order). Multiple excerpts can come from one run. Their order is fixed in `manifest.json` and shared by all methods and seeds.

Each observation NPZ contains one-dimensional float32 arrays `x` and `y`. Reference and evaluation NPZs contain `window_tau_steps`. The sample interval is 1 s. For zero-based window k, the input history is `x[240*k:240*k+330]` and the output is `y[240*k+90:240*k+330]`; candidate j selects 240 input samples starting at `240*k+90-j`. The range is 0–90 steps (0–90 s), with 91 candidates. Variable-length records are preserved; the test set contains 431 within-record adjacent window pairs.

## Construction

The delay label is the unique peak of a window-specific discrete Erlang response kernel, not an additional pure input shift. The original construction uses eleven cascaded first-order stages. For an integer delay d:

```text
T = (d + 0.5) / 10
alpha = T / (1 + T)
q[0] = (1 - alpha)**11
q[l] = q[l-1] * alpha * (l + 10) / l
q = q / sum(q)                 # l = 0, ..., 320
y[t] = sum(q[l] * x[t-l] for l in range(321))
```

The kernel stays fixed within each 240-s output window and changes between windows. The source generator constructs a condition-dependent mean target from window medians of T703 and FT704, relative to the initial temperature and active reflux-flow reference. It uses a baseline mean of 45.63 s, temperature and flow adjustments of 15 and 4 s, and a 30–90 s bound; the peak candidate is `floor(10*m/11)`, bounded to 30–90 s with a six-second adjacent-change limit and boundary checks. The normalized P701 input includes a fixed-seed platform excitation of amplitude 0.14 and duration 130–260 s; no additional output noise is injected. These are semi-synthetic construction settings, not parameters identified from the plant. The 320-s kernel support is distinct from the 90-s model candidate history.

The first valid response window starts at sample 410 in the source records. The processed files retain the 90-s candidate history and all complete windows. The fixed arrays suffice to reproduce the BD experiment. Full kernels and the original raw archives are not distributed. Construction settings and UL truth are not training inputs. See the [BD protocol](../../experiments/README.md#bd-main-comparison).

## Rebuild from source

Original data: https://doi.org/10.5281/zenodo.17395543 (Arweiler et al.; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The supplied observations are modified and the responses and delay labels are synthesized.

Download the three ZIP archives with prefixes `01_Batch_` (sensors), `02_Batch_` (actuators) and `14_Batch_` (simulation configuration) into `raw/`. The source checksums and fixed operating-point allocation are in `construction/source_sha256.json` and `construction/group_split.json`. Use the source release matching these checksums; the archive names need not include local download suffixes. `construction/parameters.json` records the construction parameters. The scripts require NumPy and pandas (see the repository environment notes).

From the repository root, build and check the full dataset in a separate output directory, then export the fixed BD format:

```bash
python data/Batch-Distillation/construction/build_dataset.py --raw raw --out outputs/BD-construction
python data/Batch-Distillation/construction/verify_dataset.py --dataset outputs/BD-construction
python data/Batch-Distillation/construction/prepare_dataset.py outputs/BD-construction outputs/BD-export --compare data/Batch-Distillation
```

Use fresh output directories. The verifier checks kernel peaks, normalization, response reconstruction, window boundaries and group isolation. The export reproduces the fixed reference selection and separates observations from evaluation labels. `--compare` checks all saved arrays against the distributed dataset; these commands do not overwrite the distributed data or train a model.

## Sources

- Arweiler et al. (2026). *Batch Distillation Data for Developing Machine Learning Anomaly Detection Methods*. Scientific Data, 13, 513. https://doi.org/10.1038/s41597-026-07124-3
- Werner et al. (2026). *Automated batch distillation process simulation for a large hybrid dataset for deep anomaly detection*. Computers & Chemical Engineering. https://doi.org/10.1016/j.compchemeng.2026.109827
- Betlem, B. H. L. (2000). *Batch distillation column low-order models for quality program control*. Chemical Engineering Science. https://doi.org/10.1016/S0009-2509(99)00584-9

Cite the upstream dataset and respect its distribution terms. The Erlang kernel is a simplified semi-synthetic construction, not a reproduction of the full distillation simulator.
