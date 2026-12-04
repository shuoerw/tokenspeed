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

"""PPU per-token/per-channel FP8 GEMM through the public dispatcher."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not getattr(torch.version, "ppu", None), reason="requires PPU DeepGEMM"
)


@pytest.mark.parametrize("m", [1, 7, 192])
def test_fp8_channel_scales_and_output_buffer(m):
    pytest.importorskip("deep_gemm.deep_gemm_tuner")
    from tokenspeed_kernel.ops.gemm import mm

    k, n = 640, 2560
    generator = torch.Generator(device="cuda").manual_seed(1234)
    a = torch.randint(-4, 5, (m, k), generator=generator, device="cuda")
    weight = torch.randint(-4, 5, (n, k), generator=generator, device="cuda")
    a_scale = torch.randint(1, 5, (m, 1), generator=generator, device="cuda").float()
    w_scale = torch.randint(1, 5, (1, n), generator=generator, device="cuda").float()
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

    result = mm(
        a.to(torch.float8_e4m3fn),
        weight.to(torch.float8_e4m3fn).T,
        A_scales=a_scale,
        B_scales=w_scale,
        out=out,
        out_dtype=torch.bfloat16,
        quant="fp8",
        solution="deepgemm",
    )
    expected = ((a.float() @ weight.float().T) * a_scale * w_scale).bfloat16()
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
