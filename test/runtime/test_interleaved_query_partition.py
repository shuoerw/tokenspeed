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

import sys
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.layers.attention import query_partition as implementation
from tokenspeed.runtime.layers.attention.query_partition import InterleavedQueryPlan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")


@pytest.mark.parametrize("total", [0, 1, 3, 9, 1025, 2051])
@pytest.mark.parametrize("size", [1, 2, 8])
def test_request_spans_preserve_global_row_ownership(total, size):
    boundaries = [0, total // 3, total // 2, total]
    owned = []
    for rank in range(size):
        plan = InterleavedQueryPlan(total_rows=total, rank=rank, size=size)
        rows = list(range(total))[plan.local_slice]
        assert len(rows) == plan.local_rows
        owned.extend(rows)
        reconstructed = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            low, high = plan.local_bounds(start, stop)
            assert rows[low:high] == [r for r in range(start, stop) if r % size == rank]
            reconstructed.extend(rows[low:high])
        assert reconstructed == rows
    assert sorted(owned) == list(range(total))


@pytest.mark.parametrize("total", [0, 1, 3, 9, 1025])
@pytest.mark.parametrize("columns", [3, 512])
def test_gather_restores_rows_and_lengths_including_empty_ranks(
    total, columns, monkeypatch
):
    size = 8
    expected = torch.arange(total * columns, dtype=torch.int32).reshape(total, columns)
    lengths = torch.arange(total, dtype=torch.int32) % (columns + 1)
    capacity = (total + size - 1) // size
    wire_columns = ((columns + 4) // 4) * 4
    for rank in range(size):
        plan = InterleavedQueryPlan(total_rows=total, rank=rank, size=size)
        calls = []

        def gather(output, value, group, backend):
            assert group == tuple(range(size))
            assert backend is None
            assert value.shape[1] * value.element_size() % 16 == 0
            torch.testing.assert_close(
                value[: plan.local_rows, :columns], expected[plan.local_slice]
            )
            torch.testing.assert_close(
                value[: plan.local_rows, columns], lengths[plan.local_slice]
            )
            calls.append(True)
            for peer in range(size):
                part = InterleavedQueryPlan(total_rows=total, rank=peer, size=size)
                padded = torch.full((capacity, wire_columns), -1, dtype=torch.int32)
                padded[: part.local_rows, :columns] = expected[part.local_slice]
                padded[: part.local_rows, columns] = lengths[part.local_slice]
                output[peer * capacity : (peer + 1) * capacity].copy_(padded)

        monkeypatch.setattr(implementation, "all_gather_single", gather)
        rows, lens = plan.gather_selection(
            expected[plan.local_slice], lengths[plan.local_slice], tuple(range(size))
        )
        torch.testing.assert_close(rows, expected, atol=0, rtol=0)
        torch.testing.assert_close(lens, lengths, atol=0, rtol=0)
        assert len(calls) == int(total > 0)


@pytest.mark.parametrize("total", [0, 1, 3, 4, 5, 19, 32769])
def test_interleaved_forward_shards_restore_global_order(total):
    values = torch.arange(total * 2).reshape(total, 2)
    shards = [InterleavedQueryPlan(total, rank, 4).shard(values) for rank in range(4)]
    assert {chunk.shape[0] for chunk in shards} == {(total + 3) // 4}
    for rank, shard in enumerate(shards):
        actual = values[rank::4]
        torch.testing.assert_close(shard[: len(actual)], actual)
        if len(shard) > len(actual):
            torch.testing.assert_close(shard[-1], values[-1])
    restored = torch.stack(shards, dim=1).reshape(-1, 2)[:total]
    torch.testing.assert_close(restored, values)


def test_interleaved_single_rank_preserves_head_partials():
    plan = InterleavedQueryPlan(total_rows=5, rank=0, size=1)
    values = torch.arange(15).reshape(5, 3)
    torch.testing.assert_close(plan.gather(plan.shard(values), (0,)), values)
    torch.testing.assert_close(plan.reduce_scatter(values, (0,)), values)


@pytest.mark.parametrize("total", [1, 3, 4, 9, 16])
def test_interleaved_collectives_preserve_chronology_and_sum_heads(total, monkeypatch):
    group = tuple(range(4))
    values = torch.arange(total * 6).reshape(total, 2, 3)
    partials = [values.reshape(total, 6) + peer for peer in group]
    plans = [InterleavedQueryPlan(total, rank, len(group)) for rank in group]
    for rank, plan in enumerate(plans):

        def gather(output, local, group, backend):
            torch.testing.assert_close(local, plan.shard(values))
            output.copy_(torch.cat([p.shard(values) for p in plans]))

        def reduce_scatter(packed, group, sizes):
            torch.testing.assert_close(
                packed, torch.cat([p.shard(partials[rank]) for p in plans])
            )
            assert sizes == [plan.padded_rows] * len(group)
            return sum(plan.shard(partial) for partial in partials)

        monkeypatch.setattr(implementation, "all_gather_single", gather)
        monkeypatch.setattr(implementation, "token_reduce_scatter", reduce_scatter)
        torch.testing.assert_close(plan.gather(plan.shard(values), group), values)
        torch.testing.assert_close(
            plan.reduce_scatter(partials[rank], group), plan.shard(sum(partials))
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
