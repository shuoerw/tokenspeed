# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""CUDA QSA block selection registrations."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

logger = logging.getLogger(__name__)
_topk_availability_reported = False


def warn_if_cuda_topk_unavailable(
    dtype: torch.dtype,
    topk: int,
    *,
    solution: str | None,
    override: str | None,
) -> None:
    """Warn once for eligible score dtype/topk and call-site solution/override.

    Resolves override precedence before reporting; returns None without changing
    selection. Calls excluding native CUDA do not consume the one-time report.
    """
    global _topk_availability_reported
    if (
        _topk_availability_reported
        or dtype != torch.float32
        or topk not in (512, 1024, 2048)
        or not current_platform().is_hopper_plus
    ):
        return
    override = resolve_kernel_override("attention", "qsa_block_topk_select", override)
    if (override or solution) not in (None, "cuda", "cuda_qsa_block_topk_select"):
        return
    from tokenspeed_kernel.thirdparty.cuda.dsv4_attention import (
        persistent_topk_unavailable_reason,
    )

    reason = persistent_topk_unavailable_reason()
    _topk_availability_reported = True
    if reason is not None:
        logger.warning(
            f"[tokenspeed_kernel] cuda_qsa_block_topk_select not registered: {reason}. "
            "Rebuild/reinstall tokenspeed-kernel's dsv4_attention CUDA group and "
            "restart (ops/attention/qsa/README.md). "
            "TOKENSPEED_KERNEL_VERBOSE=1 logs the selected implementation."
        )


if current_platform().is_nvidia:
    from tokenspeed_kernel.ops.attention.dsa.cuda import (
        has_ragged_decode_topk,
        ragged_decode_topk,
    )

    if has_ragged_decode_topk():

        @register_kernel(
            "attention",
            "qsa_block_topk_select",
            name="cuda_qsa_block_topk_select",
            solution="cuda",
            capability=CapabilityRequirement(
                min_arch_version=ArchVersion(9, 0),
                vendors=frozenset({"nvidia"}),
            ),
            signatures=frozenset(
                {format_signature(logits=dense_tensor_format(torch.float32))}
            ),
            traits={"topk": frozenset({512, 1024, 2048})},
            priority=Priority.SPECIALIZED,
            features=frozenset({"logits"}),
        )
        def cuda_qsa_block_topk_select(
            logits: torch.Tensor,
            topk: int,
            *,
            lengths: torch.Tensor,
            enable_pdl: bool,
        ) -> torch.Tensor:
            """Select QSA blocks with the length-aware CUDA persistent kernel.

            Args:
                logits: FP32 scores shaped ``[rows, cols]``. Strided inputs are
                    copied using ordinary stream dependencies before selection.
                topk: Selected blocks per row: 512, 1024 or 2048.
                lengths: Per-row valid prefix lengths. Later columns are ignored.
                enable_pdl: Enable programmatic launch dependencies.

            Returns:
                Int32 column ids shaped ``[rows, topk]``, padded with ``-1``.
            """
            selected = torch.empty(
                (logits.shape[0], topk), dtype=torch.int32, device=logits.device
            )
            if logits.shape[0] == 0:
                return selected
            if logits.shape[1] == 0:
                return selected.fill_(-1)
            ragged_decode_topk(
                logits,
                selected,
                topk,
                lengths=lengths,
                max_seq_len=logits.shape[1],
                q_len_per_req=1,
                enable_pdl=enable_pdl,
            )
            return selected


@cache
def _load_fused_qsa_topk():
    import tvm_ffi.cpp

    source = Path(__file__).parent / "_cuda" / "fused_qsa_topk.cu"
    return tvm_ffi.cpp.load("tokenspeed_ppu_fused_qsa_topk", cuda_files=[str(source)])


@register_kernel(
    "attention",
    "qsa_block_topk_select",
    name="ppu_qsa_block_topk_select",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"ppu"})),
    signatures=frozenset({format_signature(logits=dense_tensor_format(torch.float32))}),
    traits={"topk": frozenset({512})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"logits"}),
)
def ppu_qsa_block_topk_select(
    logits: torch.Tensor, topk: int, *, lengths: torch.Tensor, enable_pdl: bool
) -> torch.Tensor:
    """Return logical block IDs using the PPU current stream for dependencies."""
    if logits.ndim != 2 or logits.dtype != torch.float32 or topk != 512:
        raise ValueError("PPU QSA top-512 requires a 2D FP32 score matrix")
    rows, cols = logits.shape
    if lengths.shape != (rows,) or lengths.device != logits.device:
        raise ValueError(
            "QSA lengths must have one element per row on the score device"
        )
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA lengths must be int32 or int64")
    if cols > torch.iinfo(torch.int32).max:
        raise ValueError("QSA block IDs must fit in int32")
    output = logits.new_empty((rows, topk), dtype=torch.int32)
    if rows == 0 or cols == 0:
        return output.fill_(-1)
    if lengths.dtype == torch.int64:
        lengths = lengths.clamp(0, cols).int()
    with torch.cuda.device(logits.device):
        _load_fused_qsa_topk().fused_qsa_topk(logits, lengths, output)
    return output
