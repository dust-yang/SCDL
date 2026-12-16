# Semi-synthetic delay datasets

The TEP-derived datasets are described below. The BD main experiment uses a separate [Batch Distillation dataset](Batch-Distillation/README.md) with a distributed response kernel and a 1-s sampling interval.

The three processed semi-synthetic datasets use scaled reactor pressure XMEAS(7) from the public six-mode Tennessee Eastman Process (TEP) data. The upstream full-variable files, original simulation models and source MAT files are not included. Responses are semi-synthetic; the reference delay is the injected input shift, not a directly measured industrial delay or the total dynamic response lag.

## Data layout

Each mechanism (`ARX`, `SOPDT`, `Wiener-Hammerstein`) has the same directory structure and record identities:

```text
<mechanism>/
  dataset_manifest.json
  semi-synthetic/
    DL/                 24 reference observations (four per mode)
    UL_train/           15 long records (Modes 1–5)
    UL_test/             6 long records (Modes 1–6)
    UL_unused/           3 long records (Mode 6)
  labels/DL/            24 reference-label files
  evaluation/           included; not a training input
    window_labels/      reference delays for UL records
    pointwise_truth/    sample-level delays for DL and UL records
```

Each mechanism contains 48 observation files, 24 DL label files, 24 UL window-label files and 48 pointwise truth files. The window labels are used for numerical evaluation; pointwise truth preserves the original dataset annotation. Neither is used as UL supervision in TANO.

The main split uses 20 DL labels (Modes 1–5), 1,065 UL training windows and 426 test windows (355 seen, 71 unseen). The four Mode 6 DL references and three `UL_unused` records are retained for alternate operating-condition splits; they are not used by main training. The leave-one-mode-out experiment uses them only when Mode 6 is among the five training modes. The supplied training code uses a fixed record order. Each DL record contains 125 samples and each long record contains 7,201 samples.

Observations are NPZ files with `t_hours`, `x`, `y`, `mode` and `valid_history`. Reference labels include the window indices, input history indices and `window_tau_steps`. The latter is the integer delay for a 100-sample output window. A record's window k (zero-based) uses `x[100*k:100*k+125]` and `y[100*k+25:100*k+125]`; candidate delay j selects the corresponding 100 input samples beginning at `100*k+25-j`. The sample interval is 36 s (0.6 min); candidates are 0–25 steps (0–15 min).

## Construction

Scale the original pressure as `(XMEAS(7) - 2800)/10`. The delay is constant within each output window and evolves between windows. The discrete OU state and logistic mapping are

```text
phi = exp(-60/360)
zeta[k] = phi*zeta[k-1] + sqrt(1-phi**2)*xi[k]
j[k] = round(25/(1 + exp(-lambda*zeta[k])))
```

where the time unit is minutes, xi is standard normal, and lambda is 1.1065035257523386. The response noise standard deviation in normalized units is 0.03. ARX uses the first-order recursion

```text
s[n] = 0.81*s[n-1] + 0.27*x[max(0,n-j[k])]
y[n] = s[n] + epsilon[n]
```

with steady-state initialization `s[0] = (0.27/0.19)*x[0]` as documented for the construction. The SOPDT and Wiener–Hammerstein response equations in the manuscript are

```text
z[n] = a*z[n-1] + (1-a)*x[n-j[k]]
s[n] = a*s[n-1] + K*(1-a)*f(z[n])
y[n] = s[n] + epsilon[n]
```

with `a=0.680672`, `K=1.421053`, `f(z)=z` (SOPDT) or `f(z)=c*tanh(z/c)`, `c=0.5` (Wiener–Hammerstein). Linear time scale and steady-state gain are matched to ARX; the nonlinear mapping has unit derivative at zero. The state persists across windows. These are construction settings, not identified parameters of the original TEP plant. The supplied archives contain fixed arrays but not the original generation scripts; the complete initialization and random-number implementation of the alternative response models are not reconstructed here. The numerical SOPDT/W–H settings above follow the manuscript.

Across the supplied datasets, the input arrays, record identities, time axes, history masks and injected window delays are identical; the output arrays differ. Only the response mechanism changes in the response-mechanism analysis (Section 5.6). Train TANO independently on each mechanism. Construction parameters are not model inputs.

## Sources

- Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*. https://doi.org/10.1016/0098-1354(93)80018-I
- Bathelt et al. (2015). Revision of the Tennessee Eastman process model. https://doi.org/10.1016/j.ifacol.2015.08.199
- Liu, Z., Li, C., & He, X. (2024). Evidential ensemble preference-guided learning approach for real-time multimode fault diagnosis. *IEEE Transactions on Industrial Informatics*. https://doi.org/10.1109/TII.2023.3332112
- Six-mode source: https://github.com/Lichen0102/Multi-mode-Fault-Diagnosis-Datasets-with-TE-process
- Zhang et al. (2022). Identification of errors-in-variables ARX model with time varying time delay. https://doi.org/10.1016/j.jprocont.2022.04.019
- Särkkä, S., & Solin, A. (2019). Applied stochastic differential equations. https://doi.org/10.1017/9781108186735
- Schoukens, J., Suykens, J., & Ljung, L. (2009). Wiener–Hammerstein Benchmark. 15th IFAC Symposium on System Identification. https://researchportal.vub.be/en/publications/wiener-hammerstein-benchmark/
- Wiener–Hammerstein benchmark site: https://www.nonlinearbenchmark.org/benchmarks/wiener-hammerstein

Please cite Liu, Li and He (2024) when using these datasets, together with Downs and Vogel (1993) for the TEP model. The processed observations remain derived from the upstream dataset; citation does not supersede its applicable distribution terms. No ownership of the upstream data is claimed.

## Integrity and downstream inputs

Run `python data/verify.py` from the repository root to verify the supplied numerical assets. `annotation_labels/` contains the five fixed automatic-label inputs for Section 5.4, not training inputs for TANO. The original TEP generation scripts are not included; the fixed arrays permit reproduction of the annotation experiments without regenerating upstream data.
