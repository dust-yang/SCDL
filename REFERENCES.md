# References

The implementations are adapted to the continuous delay-labeling task. These references identify the published methods and design principles, not a claim that the original software has been reproduced exactly. Dataset provenance and construction references are listed in [data/README.md](data/README.md#sources).

## TempoAnno

- HyRSM++: Wang et al. (2024). [HyRSM++: Hybrid relation guided temporal set matching for few-shot action recognition](https://doi.org/10.1016/j.patcog.2023.110110). *Pattern Recognition*, 147, 110110.
- sLSTM: Beck et al. (2024). [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517). *Advances in Neural Information Processing Systems*, 37.
- Representation distillation: Romero et al. (2015). [FitNets: Hints for Thin Deep Nets](https://arxiv.org/abs/1412.6550). ICLR.
- Temporal context: Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30.
- Shared set mapping: Zaheer et al. (2017). [Deep Sets](https://arxiv.org/abs/1703.06114). *Advances in Neural Information Processing Systems*, 30.
- Reinforcement learning: Sutton and Barto (1998). *Reinforcement Learning: An Introduction*. MIT Press.
- Uni-RL: Xu et al. (2025). [Uni-RL: Unifying Online and Offline RL via Implicit Value Regularization](https://papers.nips.cc/paper_files/paper/2025/hash/c0f721d329c1a10546869c783e866fb7-Abstract-Conference.html). *Advances in Neural Information Processing Systems*, 38.

## Labeling baselines (E1)

| Implementation | Publication |
|---|---|
| TCN | Bai, Kolter and Koltun (2018). [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271). |
| Mean Teacher | Tarvainen and Valpola (2017). [Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results](https://arxiv.org/abs/1703.01780). NeurIPS. |
| Heteroscedastic-PL | Sun et al. (2025). [Semi-Supervised Regression with Heteroscedastic Pseudo-Labels](https://doi.org/10.52202/085713-1136). NeurIPS. |
| SSR-RCUS | Li et al. (2026). [Semi-Supervised Regression by Preserving Ranking Relationships Between Close Unlabeled Samples](https://ojs.aaai.org/index.php/AAAI/article/view/39487). AAAI. |
| UWS | Shin et al. (2022). [Universalizing Weak Supervision](https://openreview.net/forum?id=YpPiNigTzMT). ICLR. |
| Dugong-Ordinal | Varma et al. (2019). [Multi-Resolution Weak Supervision for Sequential Data](https://arxiv.org/abs/1902.09845). NeurIPS. |
| TimeSiam | Dong et al. (2024). [TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling](https://proceedings.mlr.press/v235/dong24e.html). ICML. |

## Downstream models (E3)

- MLP training: Rumelhart, Hinton and Williams (1986). [Learning Representations by Back-Propagating Errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533–536.
- Random forest: Breiman (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45, 5–32.
- LSTM: Hochreiter and Schmidhuber (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*, 9, 1735–1780.
- TSMixer-style: Chen et al. (2023). [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://openreview.net/forum?id=wbpxTuXgm0). *Transactions on Machine Learning Research*.

## Candidate evidence (E6)

- Correlation-based delay estimation: Knapp and Carter (1976). [The generalized correlation method for estimation of time delay](https://doi.org/10.1109/TASSP.1976.1162830). *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 24(4), 320–327. NCC here is ordinary normalized cross-correlation, not a full GCC implementation.
- Output-error identification: Dong et al. (2017). [Identification of discrete-time output error model for industrial processes with time delay subject to load disturbance](https://doi.org/10.1016/j.jprocont.2016.11.007). *Journal of Process Control*, 50, 40–55.
- Ljung (1999). *System Identification: Theory for the User*, 2nd ed. Prentice Hall. OE(1) and OE(2) are local, simplified output-error fits, not full reproductions of the published identification algorithms.
