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

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import qsa_block_topk_select
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    current_platform().vendor != "ppu", reason="requires PPU"
)


def select(scores, lengths):
    return qsa_block_topk_select(
        scores, 512, lengths=lengths, enable_pdl=False, solution="ppu", override=None
    )


def assert_topk(scores, lengths, ids):
    assert ids.dtype == torch.int32
    assert ids.shape == (scores.shape[0], 512)
    for row, n in enumerate(lengths.tolist()):
        n = min(scores.shape[1], max(n, 0))
        k = min(n, 512)
        selected = ids[row, :k].long()
        assert ((0 <= selected) & (selected < n)).all()
        assert ids[row, k:].eq(-1).all()
        assert len(selected.unique()) == k
        expected = scores[row, :n].topk(k).values
        assert torch.equal(scores[row, selected].sort(descending=True).values, expected)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_graph_ragged_and_overflow(dtype):
    width = 32768
    storage = torch.randn(11, width * 2 + 1, device="cuda")
    scores = storage[:, 1::2]
    # More than 4096 distinct FP32 values in a single coarse bucket.
    ramp = 1 + torch.arange(width, device="cuda") / 8388608
    scores[0] = ramp
    scores[1] = -ramp
    scores[2] = 0
    scores[3, :8192] = ramp[:8192]
    scores[3, 8192:8500] = 2
    scores[3, 8500:] = -1
    # Exercise both sides of the candidate buffer capacity with exact cutoffs.
    scores[4:6] = ramp
    lens_store = torch.empty(22, dtype=dtype, device="cuda")
    lengths = lens_store[1::2]
    lengths.copy_(
        torch.tensor([width, width, width, width, 4096, 4097, 0, 1, 511, 512, 513])
    )
    assert_topk(scores, lengths, select(scores, lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = select(scores, lengths)
    lengths[0] = 511
    lengths[-1] = width
    graph.replay()
    assert_topk(scores, lengths, result)


@pytest.mark.parametrize("rows, cols", [(0, 1024), (3, 0)])
def test_empty(rows, cols):
    scores = torch.empty((rows, cols), device="cuda")
    lengths = torch.zeros(rows, dtype=torch.int32, device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))


def test_tied_overflow_with_outliers():
    scores = torch.zeros(3, 32768, device="cuda")
    scores[1:, :27000] = -1
    scores[2, -100:] = 1
    lengths = torch.full((3,), scores.size(1), dtype=torch.int32, device="cuda")
    assert_topk(scores, lengths, select(scores, lengths))
