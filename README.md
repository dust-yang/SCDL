# TANO

Semi-supervised automatic delay annotation for continuous industrial I/O data.

## Installation

The experiments use PyTorch 2.6.0. TEP was run with Python 3.12.7 and PyTorch 2.6.0+cu126; BD CPU experiments use Python 3.11.18 and PyTorch 2.6.0+cpu. The remaining dependencies are listed in `requirements.txt`.

CPU:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For CUDA, replace `cpu` in the PyTorch index URL with `cu126`. TEP and BD TANO use CPU. BD HPL and SSR-RCUS and the neural downstream models use CUDA (RTX 2070 Max-Q); RF uses CPU. Local hardware: Windows 11, Intel Core i7-10750H, 16 GB RAM. Keep the environment fixed within each comparison; exact numerical agreement across software builds is not guaranteed.

## Run

From the repository root:

```bash
python data/verify.py
python experiments/tep/main.py --mechanism ARX --seed 1 --device cpu
python experiments/cross_process/run.py --methods TANO --seeds 1 11 101 1001 2026 --jobs 1
```

TEP uses the same five seeds: `1 11 101 1001 2026`. Each run writes `fewshot/` and `TANO/` under `outputs/`, including the final model, labels, candidate distributions and metrics. Ablation runs also retain intermediate diagnostics. Training budgets and final endpoints are fixed in the configuration files.

## Experiments

| Paper section | Code |
|---|---|
| 5.2 Overall annotation performance | `experiments/tep/`, `cross_process/`, `baselines/`, `main_analysis.py` |
| 5.3 Ablation | `experiments/ablation/` |
| 5.4 Label reuse | `experiments/downstream/` |
| 5.5 Unseen operating conditions | `experiments/holdout/` |
| 5.6 Annotation analysis | `experiments/evidence/` |

See [experiments/README.md](experiments/README.md) for commands and parameters. TANO configurations are in `experiments/configs/`.

## Data

See [data/README.md](data/README.md) for TEP (ARX, SOPDT and Wiener–Hammerstein) and [data/Batch-Distillation/README.md](data/Batch-Distillation/README.md) for BD. The fixed processed TEP arrays are provided; the original upstream arrays and TEP generation scripts are not included. BD construction scripts are included. The fixed downstream label inputs are in `data/annotation_labels/`. Evaluation labels are not used in TANO training.

## References

The implementations adapt published methods to the delay annotation task. Dataset sources and construction references are given in the data documentation.

### TANO

- HyRSM++: Wang et al. (2024). [HyRSM++: Hybrid relation guided temporal set matching for few-shot action recognition](https://doi.org/10.1016/j.patcog.2023.110110). *Pattern Recognition*, 147, 110110.
- sLSTM: Beck et al. (2024). [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517). *Advances in Neural Information Processing Systems*, 37.
- Representation distillation: Romero et al. (2015). [FitNets: Hints for Thin Deep Nets](https://arxiv.org/abs/1412.6550). ICLR.
- Temporal context: Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30.
- Shared set mapping: Zaheer et al. (2017). [Deep Sets](https://arxiv.org/abs/1703.06114). *Advances in Neural Information Processing Systems*, 30.
- Action representations: Jain et al. (2020). [Generalization to New Actions in Reinforcement Learning](https://proceedings.mlr.press/v119/jain20b.html). ICML.
- Residual critic: Deka et al. (2023). [ARC – Actor Residual Critic for Adversarial Imitation Learning](https://proceedings.mlr.press/v205/deka23a.html). CoRL.
- Reinforcement learning: Sutton and Barto (1998). *Reinforcement Learning: An Introduction*. MIT Press.
- Uni-RL: Xu et al. (2025). [Uni-RL: Unifying Online and Offline RL via Implicit Value Regularization](https://papers.nips.cc/paper_files/paper/2025/hash/c0f721d329c1a10546869c783e866fb7-Abstract-Conference.html). *Advances in Neural Information Processing Systems*, 38.

### Labeling baselines

| Implementation | Publication |
|---|---|
| TCN | Bai, Kolter and Koltun (2018). [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271). |
| Mean Teacher | Tarvainen and Valpola (2017). [Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results](https://arxiv.org/abs/1703.01780). NeurIPS. |
| Heteroscedastic-PL | Sun et al. (2025). [Semi-Supervised Regression with Heteroscedastic Pseudo-Labels](https://doi.org/10.52202/085713-1136). NeurIPS. |
| SSR-RCUS | Li et al. (2026). [Semi-Supervised Regression by Preserving Ranking Relationships Between Close Unlabeled Samples](https://ojs.aaai.org/index.php/AAAI/article/view/39487). AAAI. |
| UWS | Shin et al. (2022). [Universalizing Weak Supervision](https://openreview.net/forum?id=YpPiNigTzMT). ICLR. |
| Dugong-Ordinal | Varma et al. (2019). [Multi-Resolution Weak Supervision for Sequential Data](https://arxiv.org/abs/1902.09845). NeurIPS. |
| TimeSiam | Dong et al. (2024). [TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling](https://proceedings.mlr.press/v235/dong24e.html). ICML. |

### Downstream models

- MLP training: Rumelhart, Hinton and Williams (1986). [Learning Representations by Back-Propagating Errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533–536.
- Random forest: Breiman (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45, 5–32.
- LSTM: Hochreiter and Schmidhuber (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*, 9, 1735–1780.
- TSMixer-style: Chen et al. (2023). [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://openreview.net/forum?id=wbpxTuXgm0). *Transactions on Machine Learning Research*.
- DLinear: Zeng, Chen, Zhang and Xu (2023). [Are Transformers Effective for Time Series Forecasting?](https://doi.org/10.1609/aaai.v37i9.26317). AAAI.
- PatchTST: Nie, Nguyen, Sinthong and Kalagnanam (2023). [A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). ICLR.
- TiDE: Das, Kong, Leach, Mathur, Sen and Yu (2023). [Long-term Forecasting with TiDE: Time-series Dense Encoder](https://openreview.net/forum?id=pCbC3aQB5W). *Transactions on Machine Learning Research*.
- TimeMixer: Wang et al. (2024). [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://arxiv.org/abs/2405.14616). ICLR.

### Candidate support

- Correlation-based delay estimation: Knapp and Carter (1976). [The generalized correlation method for estimation of time delay](https://doi.org/10.1109/TASSP.1976.1162830). *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 24(4), 320–327. NCC here is ordinary normalized cross-correlation, not a full GCC implementation.
- Output-error identification: Dong et al. (2017). [Identification of discrete-time output error model for industrial processes with time delay subject to load disturbance](https://doi.org/10.1016/j.jprocont.2016.11.007). *Journal of Process Control*, 50, 40–55.
- Ljung (1999). *System Identification: Theory for the User*, 2nd ed. Prentice Hall. OE(1) and OE(2) are local, simplified output-error fits, not full reproductions of the published identification algorithms.
