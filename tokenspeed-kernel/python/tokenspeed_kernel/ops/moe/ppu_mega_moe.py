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

"""T-Head PPU DeepGEMM W4A4 expert-parallel dispatch and combine."""

from weakref import WeakValueDictionary

import deep_gemm
import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

# Each live layer plan owns its buffer. Layers with the same collective and
# geometry reuse it, and dropping the last plan also releases the workspace.
_buffers = WeakValueDictionary()


def _prepare_weights(plan, w):
    if w.tp_size != 1:
        raise ValueError("PPU MegaMoE requires unsharded local experts (MoE TP=1)")
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        (w.w13_weight.data, w.w13_weight_scale.data),
        (w.w2_weight.data, w.w2_weight_scale.data),
        activation="swiglu",
    )
    w.w13_weight.data, w.w13_weight_scale.data = l1
    w.w2_weight.data, w.w2_weight_scale.data = l2


def _prepare_communication(plan, w):
    group = plan["process_group"]
    if group is None or group.size() * w.num_local_experts != w.num_experts:
        raise ValueError("PPU MegaMoE needs the EP group that owns the expert bank")
    capacity = plan["persistent_max_num_tokens_per_gpu"]
    if capacity is None or capacity < 1:
        raise ValueError("PPU MegaMoE needs a positive per-rank token capacity")
    geometry = (
        group,
        w.num_experts,
        capacity,
        w.top_k,
        w.hidden_size,
        w.intermediate_size,
    )
    key = (*geometry, w.w13_weight.device, deep_gemm.get_num_sms())
    buf = _buffers.get(key)
    if buf is None:
        with torch.cuda.device(w.w13_weight.device):
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                *geometry, mma_type="fp4xfp4", activation="swiglu"
            )
        _buffers[key] = buf
    plan["ppu_mega_moe_buffer"] = buf


@register_kernel(
    "moe",
    "apply",
    name="ppu_deep_gemm_mxfp4_mega_moe_apply",
    solution="mega_moe",
    capability=CapabilityRequirement(
        vendors=frozenset({"ppu"}), min_arch_version=ArchVersion(8, 9)
    ),
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={
        "weight_dtype": frozenset({"mxfp4"}),
        "activation": frozenset({"silu", "swiglu"}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({True}),
        "supports_all_to_all_ep": frozenset({False}),
        "persistent_workspace": frozenset({True}),
        "ispp_alignment": frozenset({64}),
        "hidden_alignment": frozenset({512}),
        "swiglu_form": frozenset({"standard"}),
        "activation_clamped": frozenset({False, True}),
        "internal_activation_dtype": frozenset({"input", "mxfp4"}),
        "supports_bias": frozenset({False}),
    },
    priority=Priority.SPECIALIZED,
    weight_preprocessor=_prepare_weights,
)
def ppu_deep_gemm_mxfp4_mega_moe_apply(
    plan,
    x,
    w,
    router_logits,
    topk_weights,
    topk_ids,
    num_tokens_global,
    max_num_tokens_per_gpu,
    do_finalize,
    enable_pdl,
):
    """Return BF16 outputs for locally owned tokens, using global expert IDs."""
    if not do_finalize:
        raise ValueError("PPU MegaMoE returns finalized local rows")
    rows = x.shape[0]
    if rows > plan["persistent_max_num_tokens_per_gpu"]:
        raise ValueError(f"PPU MegaMoE batch exceeds the planned capacity: {rows} rows")
    buf = plan["ppu_mega_moe_buffer"]
    deep_gemm.mega_moe_pre_dispatch(
        x.contiguous(),
        topk_ids.contiguous(),
        topk_weights.float().contiguous(),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=rows,
        group_size=32,
        mma_type="fp4xfp4",
    )
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    deep_gemm.fp4_fp4_mega_moe(
        output,
        (w.w13_weight, w.w13_weight_scale),
        (w.w2_weight, w.w2_weight_scale),
        buf,
        activation="swiglu",
        activation_clamp=None if w.swiglu_arg is None else w.swiglu_arg.limit,
        fast_math=plan["fast_math"],
    )
    return output


ppu_deep_gemm_mxfp4_mega_moe_apply._tokenspeed_prepare_communication = (
    _prepare_communication
)
