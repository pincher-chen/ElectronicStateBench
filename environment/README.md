# Environments

The lightweight analysis path uses Python 3.9+ and
`requirements-analysis.txt`. Training environments differ by model because
they pin incompatible PyTorch/e3nn/PyG stacks; use each upstream environment
as a base and record `python --version`, `pip freeze`, CUDA, driver, GPU, and
the Git commit before a production run.

The released NSCC experiments used separate `hamnew` and `electrafi-hse`
environments. Cluster filesystem locations are intentionally not treated as
portable dependency specifications.
