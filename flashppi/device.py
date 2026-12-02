"""Device abstraction and Ascend NPU compatibility utilities for FlashPPI."""

import functools
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

_ORIG_SDPA = F.scaled_dot_product_attention


def is_npu_available() -> bool:
    """Return True if Ascend NPU runtime is available via torch_npu."""
    return hasattr(torch, "npu") and torch.npu.is_available()


def get_default_device() -> str:
    """Select the preferred compute device in order: npu -> cuda -> cpu."""
    if is_npu_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_device_type(device: Union[str, torch.device]) -> str:
    """Extract normalized device type ('npu', 'cuda', or 'cpu')."""
    return torch.device(device).type


def get_autocast_params(device: Union[str, torch.device]) -> Tuple[str, torch.dtype]:
    """Return (device_type, dtype) suitable for torch.autocast on the given device."""
    dev_type = get_device_type(device)
    if dev_type in ("cuda", "npu"):
        return dev_type, torch.float16
    return "cpu", torch.bfloat16


def supports_non_blocking(device: Union[str, torch.device]) -> bool:
    """Return True if host-to-device transfers support non_blocking=True."""
    return get_device_type(device) in ("cuda", "npu")


def get_device_rng_state(device: Union[str, torch.device]) -> Optional[torch.Tensor]:
    """Capture accelerator RNG state for NPU or CUDA devices (None on CPU)."""
    dev_type = get_device_type(device)
    if dev_type == "npu" and hasattr(torch, "npu"):
        return torch.npu.get_rng_state(device)
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_rng_state(device)
    return None


def set_device_rng_state(state: Optional[torch.Tensor], device: Union[str, torch.device]) -> None:
    """Restore accelerator RNG state for NPU or CUDA devices (no-op on CPU)."""
    if state is None:
        return
    dev_type = get_device_type(device)
    if dev_type == "npu" and hasattr(torch, "npu"):
        torch.npu.set_rng_state(state, device)
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(state, device)


def max_memory_allocated_mb(device: Optional[Union[str, torch.device]] = None) -> Optional[float]:
    """Return peak allocated device memory in MB for NPU or CUDA, or None on CPU."""
    target = get_default_device() if device is None else device
    dev_type = get_device_type(target)
    if dev_type == "npu" and is_npu_available():
        return torch.npu.max_memory_allocated(target) / (1024 * 1024)
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(target) / (1024 * 1024)
    return None


def _needs_npu_mask_expand(attn_mask: Any, sq: int) -> bool:
    # CANN aclnnFlashAttentionScore rejects 4D bool masks with Sq dim == 1 when Sq > 1.
    return (
        isinstance(attn_mask, torch.Tensor)
        and attn_mask.dtype == torch.bool
        and attn_mask.ndim == 4
        and attn_mask.shape[-2] == 1
        and sq > 1
    )


def _expand_npu_mask(attn_mask: torch.Tensor, sq: int) -> torch.Tensor:
    return attn_mask.expand(attn_mask.shape[0], attn_mask.shape[1], sq, attn_mask.shape[3])


def patch_npu_sdpa() -> None:
    """Idempotently wrap F.scaled_dot_product_attention to expand [B, 1, 1, L] bool masks on NPU."""
    if getattr(F.scaled_dot_product_attention, "_flashppi_npu_patched", False):
        return

    @functools.wraps(_ORIG_SDPA)
    def _npu_safe_sdpa(*args, **kwargs):
        query = args[0] if args else kwargs.get("query")
        if query is not None and query.device.type == "npu":
            sq = query.shape[-2]
            if len(args) >= 4:
                attn_mask = args[3]
                if _needs_npu_mask_expand(attn_mask, sq):
                    args = (*args[:3], _expand_npu_mask(attn_mask, sq), *args[4:])
            elif "attn_mask" in kwargs:
                attn_mask = kwargs["attn_mask"]
                if _needs_npu_mask_expand(attn_mask, sq):
                    kwargs = {**kwargs, "attn_mask": _expand_npu_mask(attn_mask, sq)}
        return _ORIG_SDPA(*args, **kwargs)

    _npu_safe_sdpa._flashppi_npu_patched = True
    F.scaled_dot_product_attention = _npu_safe_sdpa


if is_npu_available():
    patch_npu_sdpa()
