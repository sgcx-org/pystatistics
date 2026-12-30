# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

### Fixed

- **MICE `pmm` draws fairly from tied donors (CPU and GPU).** When more
  observed rows shared a predicted value than the donor search window holds
  (few or categorical predictors, rounded data), only a few of those rows,
  chosen by their position in the data, could ever be used as donors. Reordering
  the rows could change the imputations substantially, and pooled confidence
  intervals were too wide. Ties are now broken at random, separately for each
  missing value, as in R `mice` 3.20.0 and later. In a simulation with one
  binary predictor (n = 200, 50% missing, m = 20, 2,000 datasets) the average
  width of the 95% interval for the mean fell from 0.569 to 0.371 and the
  root-mean-square error from 0.149 to 0.109, with coverage unchanged (0.91).
- **GPU `pmm` no longer skips closer donors when distances are tied.** If the
  farthest of the `k` nearest donors was tied with others, the GPU search could
  use a farther donor in place of a closer one.
- **CPU `pmm` raises `NumericalError` on non-finite predictions** instead of
  copying an arbitrary donor.
- **Fixed `grm_lmm(backend='gpu')` crashing on Apple Silicon with PyTorch
  releases that have no Metal kernel for `torch.cholesky_solve`** (seen with
  torch 2.11.0: `NotImplementedError: aten::_cholesky_solve_helper`). The solves
  in `mixed/backends/grm_gpu.py` now use two `torch.linalg.solve_triangular`
  calls, which run on the GPU on both CUDA and MPS. Estimates agree with
  `backend='cpu'` as before; nothing falls back to the CPU.

### Changed

- **Same-seed `pmm` imputations differ from 8.2.2** on data with tied
  predictions, and on the GPU for all data. On the CPU, data without ties keeps
  its draws up to floating-point rounding.
- `pmm` is slower: on 20 predictors with 20% missing (m = 20, 10 iterations),
  about 2–9% on the CPU, and about 1.9 s against 1.2 s at n = 5,000 on an Apple
  GPU. On an RTX 5070 Ti, `backend='gpu'` takes 0.25 s against 0.20 s at
  n = 5,000, 0.36 s against 0.31 s at n = 20,000 and 0.83 s against 0.77 s at
  n = 50,000; `backend='gpu_fp64'` is 2–9% slower.
