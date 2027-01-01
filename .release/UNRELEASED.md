# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py --status`
> and follow the manual release flow in the script docstring.

## Changes

### Changed

- **MICE `pmm` is faster on the CPU, Apple GPUs and NVIDIA GPUs.** This recovers
  part of the slowdown introduced in 8.2.3, and imputations with the same seed are
  unchanged. On 20 predictors with 20% missing (m = 20, 10 iterations), the CPU
  backend takes 2.43 s at n = 5,000, against 2.53 s in 8.2.3 and 2.41 s in
  8.2.2. On an Apple M5 Pro at n = 50,000, `backend='gpu'` takes 2.09 s
  with PyTorch 2.14.1, against 2.42 s in 8.2.3 and 2.20 s in 8.2.2. With PyTorch
  2.11 it takes 1.58 s at n = 5,000, against 1.92 s in 8.2.3 and 1.23 s in 8.2.2.
  On an RTX 5070 Ti, `backend='gpu'` takes 0.236 s at n = 5,000, against 0.252 s
  in 8.2.3 and 0.201 s in 8.2.2, and 0.805 s at n = 50,000, against 0.823 s and
  0.757 s. `backend='gpu_fp64'` takes 0.376 s at n = 5,000, against 0.387 s and
  0.355 s, and 2.82 s at n = 50,000, against 2.84 s and 2.78 s.
