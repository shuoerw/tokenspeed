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

"""Numerical coverage of PPU W4A4 prepare, dispatch, and combine."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

pytestmark = pytest.mark.skipif(
    not getattr(torch.version, "ppu", None), reason="requires PPU DeepGEMM"
)


def _expert_pair(checkpoint, name, rows, cols, expert):
    if checkpoint is None:
        packed = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
        scales = torch.randint(119, 122, (rows, cols // 32), dtype=torch.uint8)
        return packed, scales
    root, index = checkpoint
    result = []
    for suffix in ("weight", "weight_scale"):
        key = f"model.language_model.layers.0.mlp.experts.{expert}.{name}.{suffix}"
        with safe_open(root / index[key], framework="pt") as shard:
            result.append(shard.get_tensor(key))
    return tuple(result)


@pytest.mark.parametrize("real_weights", [False, True], ids=["generated", "checkpoint"])
def test_ppu_mxfp4_mega_moe(tmp_path, real_weights):
    from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
    from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    checkpoint = None
    if real_weights:
        path = os.environ.get("TOKENSPEED_TEST_QWEN_MXFP4")
        if not path:
            pytest.skip("set TOKENSPEED_TEST_QWEN_MXFP4 to exercise released weights")
        root = Path(path)
        index = json.loads((root / "model.safetensors.index.json").read_text())
        checkpoint = root, index["weight_map"]

    h, i, experts, topk = 2560, 640, 16, 10
    torch.manual_seed(143)
    projections = {}
    for name, rows, cols in (
        ("gate_proj", i, h),
        ("up_proj", i, h),
        ("down_proj", h, i),
    ):
        pairs = [_expert_pair(checkpoint, name, rows, cols, e) for e in range(experts)]
        projections[name] = tuple(torch.stack(t).cuda() for t in zip(*pairs))
    gate, up, down = (
        projections[name] for name in ("gate_proj", "up_proj", "down_proj")
    )
    w = torch.nn.Module()
    w.num_experts = experts
    w.num_local_experts = experts // world
    local = slice(rank * w.num_local_experts, (rank + 1) * w.num_local_experts)
    w.hidden_size, w.intermediate_size, w.top_k, w.tp_size = h, i, topk, 1
    w.swiglu_arg = None
    w.w13_weight, w.w13_weight_scale = [
        torch.cat((g[local], u[local]), dim=1) for g, u in zip(gate, up)
    ]
    w.w2_weight, w.w2_weight_scale = (t[local] for t in down)
    torch.manual_seed(143 + rank)
    x = torch.randn(2, h, device="cuda", dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts)[:topk] for _ in range(2)]).cuda().int()
    probs = torch.randn(2, topk, device="cuda").softmax(-1)

    def quantize_activations(values):
        blocks = values.reshape(values.shape[0], -1, 32)
        amax = blocks.abs().amax(-1, keepdim=True)
        # Pre-dispatch multiplies in BF16. The activation epilogue uses FP32.
        scale = (amax * amax.new_tensor(1 / 6)).float().clamp_min(1e-30)
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
        scaled = blocks.float().abs() / scale
        grid = scaled.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        mid = (grid[1:] + grid[:-1]) / 2
        index = (scaled[..., None] > mid).sum(-1)
        index += (
            (scaled[..., None] == mid) & (torch.arange(7, device=x.device) % 2 == 1)
        ).sum(-1)
        return (grid[index] * blocks.sign() * scale).reshape_as(values)

    quant_x = quantize_activations(x)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for e in range(experts):
        row, slot = torch.where(ids == e)
        if not row.numel():
            continue

        def linear(values, weights):
            return F.linear(values, dequantize_mxfp4(weights[0][e], weights[1][e]))

        intermediate = F.silu(linear(quant_x[row], gate)) * linear(quant_x[row], up)
        result = linear(quantize_activations(intermediate), down).bfloat16()
        expected.index_add_(0, row, result.float() * probs[row, slot, None])

    dist.init_process_group(
        "nccl" if world > 1 else "gloo",
        init_method="env://" if world > 1 else (tmp_path / "group").as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        plan = moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="silu",
            routing_mode="precomputed_topk",
            ep_size=world,
            process_group=dist.group.WORLD,
            ispp=i,
            hidden=h,
            num_experts=experts,
            top_k=topk,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            persistent_max_num_tokens_per_gpu=16,
            solution="mega_moe",
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
        assert plan["apply_kernel_name"] == "ppu_deep_gemm_mxfp4_mega_moe_apply"
        moe_process_weights(plan, w)
        actual = moe_apply(plan, x, w, None, topk_weights=probs, topk_ids=ids)
        torch.cuda.synchronize()
        expected = expected.bfloat16().float()
        relative_error = (actual.float() - expected).norm() / expected.norm()
        assert relative_error.item() < 0.03, relative_error.item()
        print(f"EP {world}, rank {rank}, relative L2 {relative_error.item():.6f}")
        if world > 1:
            count = 0 if rank == 0 else x.shape[0]
            mixed = moe_apply(
                plan,
                x[:count],
                w,
                None,
                topk_weights=probs[:count],
                topk_ids=ids[:count],
            )
            torch.testing.assert_close(mixed, actual[:count], rtol=0, atol=0)
        empty = moe_apply(
            plan, x[:0], w, None, topk_weights=probs[:0], topk_ids=ids[:0]
        )
        assert tuple(empty.shape) == (0, h)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()
