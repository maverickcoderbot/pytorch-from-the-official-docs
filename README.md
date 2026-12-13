# PyTorch from the Official Docs: code for Parts 1-3

The exact files from the videos, plus the lock file they were recorded with
(Python 3.15.2, torch 2.15.0 + CUDA 13.2 build, torchvision 0.29.2, numpy 2.5.5; uv 0.13.9).

## Run it

```bash
uv sync --locked        # installs the exact versions from uv.lock (about 3 GB download)
uv run part1/check.py   # same seed (1729) = same numbers as in the video
```

Then any file: `uv run part2/create.py`, `uv run part3/broadcasting.py`, ...

## Files

| Part | File | What it shows |
|---|---|---|
| 1 | `part1/official_check.py` | the official install check `torch.rand(5, 3)` (no seed: your numbers differ every run) |
| 1 | `part1/check.py` | the same check with `torch.manual_seed(1729)` + `torch.__version__` |
| 1 | `part1/gpu_check.py` | `torch.cuda.is_available()` and the GPU name (prints False on a machine without an NVIDIA GPU, and that's fine: Parts 1-9 run on the CPU) |
| 2 | `part2/create.py` | tensors from lists, `zeros`/`ones`/`rand`, seeds |
| 2 | `part2/attributes.py` | `shape`, `ndim`, `dtype`, `device` |
| 2 | `part2/indexing.py` | rows, columns, single cells, slices, `.item()` |
| 2 | `part2/numpy_bridge.py` | tensors and NumPy arrays sharing memory |
| 2 | `part2/open_problem.py` | (2,3)+(3) works, (2,3)+(2) fails: ends with a RuntimeError **on purpose** |
| 3 | `part3/elementwise.py` | cell-by-cell maths, `sum`/`mean` with `dim` |
| 3 | `part3/broadcasting.py` | the broadcasting rule and the `unsqueeze` fix |
| 3 | `part3/reshaping.py` | `view`, `reshape`, `-1`, `permute`, `squeeze`/`unsqueeze` |
| 3 | `part3/matmul.py` | matrix multiplication `@` with shopping baskets |
| 3 | `part3/inplace.py` | `add_` and friends, views, `clone()` |
| 3 | `part3/open_problem.py` | a random guess that is way off: the problem Part 4 solves |

## Starting from an empty folder instead (what the video does)

```bash
uv init pytorch-demo
cd pytorch-demo
uv add torch==2.15.0 torchvision==0.29.2
uv add numpy            # Part 2
```

Official pages used: pytorch.org/get-started/locally, docs.pytorch.org/tutorials (Learn the Basics: Tensors;
Introduction to PyTorch: Tensors), docs.pytorch.org/docs/2.15 (fetched 2026-12-12).
