# Experimental environment

Reported environment for the experiments:

| Package | Original environment (E1–E6) | CPU environment (E7) |
|---|---|---|
| Python | 3.12.7 | 3.11.18 |
| PyTorch | 2.6.0+cu126 | 2.6.0+cpu |
| NumPy | 1.26.4 | 1.26.4 |
| SciPy | 1.13.1 | 1.13.1 |
| pandas | 2.2.2 | 2.2.2 |
| Matplotlib | 3.9.2 | 3.9.2 |

Hardware: Intel Core i7-10750H (6 cores, 12 threads), 16 GB RAM, NVIDIA GeForce RTX 2070 Max-Q; Windows 11 Home, 64-bit. E7 uses CPU only. See the experiment instructions for device selection in E1–E6.

## CPU setup

Use a clean Python 3.11 environment and install the CPU build of PyTorch separately:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -c constraints-cpu.txt
```

The constraints record the reported versions, not a complete dependency lock. `requirements.txt` retains the repository's existing requirements for other packages. Exact numerical agreement across software builds and devices is not guaranteed. The E7 runner uses one CPU thread per task and defaults to three concurrent tasks; plots are optional.
