"""
Hardware detection and device management.

Provides a unified interface for detecting available compute devices
and their capabilities, regardless of the underlying framework.
"""

from dataclasses import dataclass
from typing import Literal
import platform


@dataclass(frozen=True)
class DeviceInfo:
    """
    Information about a compute device.
    
    Attributes:
        device_type: Type of device ('cpu', 'cuda', 'mps')
        device_index: Device index (None for CPU)
        name: Human-readable device name
        memory_bytes: Total device memory in bytes (None if unknown)
        compute_capability: CUDA compute capability as (major, minor), None for non-CUDA
    """
    device_type: Literal['cpu', 'cuda', 'mps']
    device_index: int | None
    name: str
    memory_bytes: int | None
    compute_capability: tuple[int, int] | None
    
    def __str__(self) -> str:
        if self.device_type == 'cpu':
            return f"CPU ({self.name})"
        mem_str = ""
        if self.memory_bytes is not None:
            mem_gb = self.memory_bytes / (1024**3)
            mem_str = f", {mem_gb:.1f}GB"
        return f"{self.device_type.upper()}:{self.device_index} ({self.name}{mem_str})"
    
    @property
    def is_gpu(self) -> bool:
        """True if this is a GPU device."""
        return self.device_type in ('cuda', 'mps')


def detect_gpu() -> DeviceInfo | None:
    """
    Detect available GPU, if any.
    
    Returns:
        DeviceInfo for the best available GPU, or None if no GPU available.
        
    Priority: CUDA > MPS (Apple Silicon)
    
    Note:
        This function imports torch lazily to avoid import overhead
        when GPU detection isn't needed.
    """
    # Try CUDA first
    try:
        import torch
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            return DeviceInfo(
                device_type='cuda',
                device_index=idx,
                name=props.name,
                memory_bytes=props.total_memory,
                compute_capability=(props.major, props.minor)
            )
    except ImportError:
        pass
    
    # Try MPS (Apple Silicon)
    try:
        import torch
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return DeviceInfo(
                device_type='mps',
                device_index=0,
                name='Apple Silicon GPU',
                memory_bytes=None,  # MPS doesn't expose memory info easily
                compute_capability=None
            )
    except ImportError:
        pass
    
    return None


def get_cpu_info() -> DeviceInfo:
    """
    Get CPU device info.
    
    Returns:
        DeviceInfo for the CPU
    """
    processor = platform.processor()
    if not processor:
        processor = platform.machine() or "Unknown CPU"
    
    return DeviceInfo(
        device_type='cpu',
        device_index=None,
        name=processor,
        memory_bytes=None,
        compute_capability=None
    )


def select_device(prefer: Literal['cpu', 'gpu', 'auto'] = 'auto') -> DeviceInfo:
    """
    Select compute device based on preference and availability.
    
    Args:
        prefer: Device preference
            - 'cpu': Always use CPU
            - 'gpu': Require GPU (raises if unavailable)
            - 'auto': Use GPU if available, else CPU

    Returns:
        DeviceInfo for selected device

    Raises:
        RuntimeError: If 'gpu' requested but no GPU available

    Note:
        This is a hardware *detector*: with ``prefer='auto'`` it returns
        the best available GPU, which includes Apple Silicon MPS. It does
        NOT encode the project's dispatch policy. The fitting functions
        deliberately do NOT auto-select MPS (it is FP32-only and not the
        R-validated default); they treat ``'auto'`` as "GPU only if
        ``device_type == 'cuda'``, else CPU", and run on MPS only when the
        caller passes ``backend='gpu'`` explicitly. Keep that check in the
        caller, not here, so ``select_device`` stays a pure capability
        query.
    """
    if prefer == 'cpu':
        return get_cpu_info()
    
    gpu = detect_gpu()
    
    if prefer == 'gpu':
        if gpu is None:
            raise RuntimeError(
                "GPU requested but no GPU available. "
                "Ensure PyTorch is installed with CUDA/MPS support."
            )
        return gpu
    
    # auto: prefer GPU if available
    return gpu if gpu is not None else get_cpu_info()


def mps_native_kernels() -> bool:
    """Whether the installed torch has the PyTorch 2.13 native-Metal kernels.

    PyTorch 2.13 (July 2026) migrated ``searchsorted``, ``scatter``/``gather``,
    ``cumsum``, ``sort``, reductions, RNG, and copy/cast on MPS from
    MPSGraph-routed implementations to hand-written Metal kernels, removing the
    per-dispatch scheduling overhead that made several of them 2-4 orders of
    magnitude slower than CUDA. Backends use this to retire MPS-specific
    reformulations that only paid off against the old kernels (measured
    2026-08-12 on an M2 Max; see docs/ACCELERATION_AUDIT_2026-08.md §1.4 and
    docs/GPU_NOTES.md).

    torch is imported lazily; callers only consult this on a GPU path, so a
    CPU-only install never pays the import (and never reaches here).
    """
    import torch

    version = str(torch.__version__).split("+")[0]
    parts = version.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        # Unparseable version string: assume old kernels (the conservative
        # path is correct on every torch, just slower on >=2.13).
        return False
    return (major, minor) >= (2, 13)


# First torch minor NOT known to carry the MPS allocator-state matmul misread
# (docs/GPU_NOTES.md, "MPS strided-matmul buffer corruption").
#
# History: the 2026-08-13 bisect put the boundary at the 2.14 nightly built the
# day after pytorch #187441 landed (2026-06-23, "[MPS] Bucket large allocations
# to bound caching-allocator reserved memory"): 2.14.0.dev20260622 corrupted
# the production-shaped fixture, 2.14.0.dev20260624 did not. That boundary was
# REFUTED on 2026-12-09: on an M2 Max under stable torch 2.14.1 (canary
# 'clean'), the real BRFSS n=50k MICE run misread chain 19's polyreg Hessian
# dozens of times per run (block-tiled error ~8-41 on a diagonal of 2.4e3,
# lambda_min -61 vs the true +0.22; the same tensors recomputed moments later
# were correct). #187441 is a memory-footprint change, not a correctness fix:
# it starved the fixture of the triggering placements without fixing the
# kernel path. So every 2.14 build is 'affected'. 2.15+ stays 'mitigated' only
# because it has not been shown to corrupt; it has NOT been verified against
# a real survey-scale workload, and the mice canary
# (pystatistics.mice.diagnostics) gives evidence, never proof.
_MPS_MISREAD_MITIGATED_MINOR = (2, 15)


def mps_misread_status() -> str:
    """Classify the installed torch against the MPS allocator-state matmul
    misread (docs/GPU_NOTES.md, "MPS strided-matmul buffer corruption"):
    silently wrong strided-matmul results (10-30% of scale) at survey-scale
    allocations, measured as ~1 wrong-but-finite chain fit in 20 at n=50k.

    Returns ``'affected'`` or ``'mitigated'`` (never "fixed" — see the
    boundary constant above). Classification:

    * anything up to 2.13.x -> ``'affected'`` (2.7.1-2.12.1 and stable 2.13.0
      all corrupt the production fixture, 2026-08-13, M2 Max).
    * every 2.14 build (nightly, rc, stable) -> ``'affected'``: 2.14.1 misread
      a real BRFSS n=50k MICE run on an M2 Max (2026-12-09), even though the
      2.14 line no longer corrupts the fixture.
    * 2.15 and later -> ``'mitigated'`` (not shown to corrupt; unverified on a
      real survey-scale workload).
    * unparseable -> ``'affected'`` (conservative: the failure this guards is
      silent wrong numbers, so unknown must warn).

    torch is imported lazily; only GPU paths consult this.
    """
    import re

    import torch

    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(torch.__version__))
    if m is None:
        return "affected"
    major_minor = (int(m.group(1)), int(m.group(2)))
    if major_minor < _MPS_MISREAD_MITIGATED_MINOR:
        return "affected"
    return "mitigated"
