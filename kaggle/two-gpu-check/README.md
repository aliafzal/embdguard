# Check on two GPUs

`two-gpu-check.ipynb` runs the README example, the sharded example and the tests on sharded models on two GPUs.

1. On Kaggle, create a notebook and import `two-gpu-check.ipynb`.
2. In the settings, choose the accelerator with two GPUs and turn internet access on.
3. Run all cells. The notebook stops at the first failure.
4. If it reaches the last cell, copy the summary into an issue. It lists the skipped tests too.
5. If it stops earlier, copy the output of the cell that failed instead.

Kaggle's Python version and NVIDIA driver were not checked. EmbedGuard needs Python 3.10 to 3.14, so with another version the installation fails, which is not a fault of the package. Cell 4 fails if PyTorch cannot use the GPUs, for example because the driver is too old.

Two tests need more than two ranks and are skipped, so grid sharding is not checked on GPUs.
