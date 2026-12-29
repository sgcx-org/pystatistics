# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

- **Fixed `grm_lmm(backend='gpu')` crashing on Apple Silicon with PyTorch
  releases that have no Metal kernel for `torch.cholesky_solve`** (seen with
  torch 2.11.0: `NotImplementedError: aten::_cholesky_solve_helper`). The solves
  in `mixed/backends/grm_gpu.py` now use two `torch.linalg.solve_triangular`
  calls, which run on the GPU on both CUDA and MPS. Estimates agree with
  `backend='cpu'` as before; nothing falls back to the CPU.
