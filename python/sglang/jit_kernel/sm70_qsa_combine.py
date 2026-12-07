"""Native split-attention merge for the measured SM70 QSA decode shapes."""

import threading as _threading
from typing import Optional

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

_PENDING_GATE = _threading.local()


def set_pending_qsa_gate(gate: torch.Tensor) -> None:
    _PENDING_GATE.tensor = gate
    _PENDING_GATE.consumed = False


def pop_pending_qsa_gate() -> Optional[torch.Tensor]:
    g = getattr(_PENDING_GATE, "tensor", None)
    _PENDING_GATE.tensor = None
    return g


def mark_qsa_gate_consumed() -> None:
    _PENDING_GATE.consumed = True


def was_qsa_gate_consumed() -> bool:
    c = bool(getattr(_PENDING_GATE, "consumed", False))
    _PENDING_GATE.consumed = False
    return c


def clear_pending_qsa_gate() -> None:
    _PENDING_GATE.tensor = None


@cache_once
def _module():
    return load_jit(
        "sm70_qsa_combine",
        cuda_files=["elementwise/sm70_qsa_combine.cuh"],
        cuda_wrappers=[
            ("combine", "sglang::sm70_qsa_combine::combine"),
            ("combine_gated", "sglang::sm70_qsa_combine::combine_gated"),
        ],
    )


def combine(
    partial,
    lse,
    lengths,
    selected_tokens,
    tokens_per_split=32,
    gate: Optional[torch.Tensor] = None,
):
    output = torch.empty(
        (partial.shape[0], partial.shape[2], 256),
        dtype=partial.dtype,
        device=partial.device,
    )
    if (
        gate is not None
        and gate.is_cuda
        and gate.dtype == torch.float16
        and gate.ndim == 3
        and gate.shape == (partial.shape[0], partial.shape[2], 256)
        and gate.stride(2) == 1
    ):
        _module().combine_gated(
            partial, lse, lengths, gate, output, selected_tokens, tokens_per_split
        )
        return output
    _module().combine(partial, lse, lengths, output, selected_tokens, tokens_per_split)
    return output
