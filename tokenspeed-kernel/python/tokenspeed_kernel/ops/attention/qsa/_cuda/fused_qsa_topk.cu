// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
constexpr int kBins = 256;
constexpr int kCandidates = 4096;
constexpr int kThreads = 1024;
constexpr int kTopK = 512;

__device__ unsigned ordered_key(float value) {
  unsigned bits = __float_as_uint(value);
  return bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}

__device__ unsigned coarse_bin(float value) {
  unsigned bits = __half_as_ushort(__float2half_rn(value));
  return ((bits ^ (bits >> 15 ? 0xffffu : 0x8000u)) >> 8);
}

struct Histogram {
  int counts[kBins];
  int suffix[kBins + 1];
  int cutoff;
  int equal;
  int needed;

  __device__ void clear() {
    if (threadIdx.x < kBins) counts[threadIdx.x] = 0;
    __syncthreads();
  }

  // Publish the bucket containing the kth largest value and its remaining quota.
  __device__ void select(int k) {
    __syncthreads();
    int t = threadIdx.x;
    if (t < kBins) suffix[t] = counts[t];
    if (t == kBins) suffix[t] = 0;
    __syncthreads();
    for (int offset = 1; offset < kBins; offset *= 2) {
      int next = t + offset < kBins ? suffix[t + offset] : 0;
      __syncthreads();
      if (t < kBins) suffix[t] += next;
      __syncthreads();
    }
    if (t < kBins && suffix[t] >= k && suffix[t + 1] < k) {
      cutoff = t;
      equal = counts[t];
      needed = k - suffix[t + 1];
    }
    __syncthreads();
  }
};

// One CTA owns the selection for a row, including exact refinement on overflow.
__global__ void fused_qsa_topk_kernel(const float* scores, int64_t row_stride,
                                      int64_t col_stride, const int* lengths,
                                      int64_t length_stride, int cols, int* output) {
  int row = blockIdx.x;
  scores += row * row_stride;
  output += static_cast<int64_t>(row) * kTopK;
  unsigned length = min(cols, max(0, lengths[row * length_stride]));
  int t = threadIdx.x;
  if (length <= kTopK) {
    if (t < kTopK) output[t] = t < length ? t : -1;
    return;
  }

  __shared__ Histogram hist;
  __shared__ int candidates[kCandidates];
  __shared__ int written, collected, ties;
  __shared__ unsigned minimum, maximum;
  if (t == 0) {
    written = collected = ties = 0;
    minimum = ~0u;
    maximum = 0;
  }
  hist.clear();
  for (unsigned i = t; i < length; i += blockDim.x)
    atomicAdd(&hist.counts[coarse_bin(scores[i * col_stride])], 1);
  hist.select(kTopK);
  const unsigned coarse = hist.cutoff;
  const int count = hist.equal;
  int needed = hist.needed;
  const bool take_bucket = count == needed;
  const bool buffered = count <= kCandidates;
  unsigned local_min = ~0u, local_max = 0;
  for (unsigned i = t; i < length; i += blockDim.x) {
    float value = scores[i * col_stride];
    unsigned bin = coarse_bin(value);
    if (bin > coarse || (take_bucket && bin == coarse)) {
      output[atomicAdd(&written, 1)] = i;
    } else if (bin == coarse) {
      if (buffered) {
        candidates[atomicAdd(&collected, 1)] = i;
      } else {
        const unsigned key = ordered_key(value);
        local_min = min(local_min, key);
        local_max = max(local_max, key);
      }
    }
  }
  if (take_bucket) return;

  // An overfull coarse bucket stays in the original score row. Rescan all its
  // members instead of truncating their IDs to the shared buffer capacity.
  if (!buffered) {
    atomicMin(&minimum, local_min);
    atomicMax(&maximum, local_max);
  }
  __syncthreads();
  int first_shift = 24;
  unsigned prefix = 0, mask = 0;
  if (!buffered) {
    if (minimum == maximum) {
      // Every cutoff candidate has the same FP32 key. Any needed IDs suffice.
      if (count == length) {
        if (t < kTopK) output[t] = t;
      } else {
        for (unsigned base = 0; base < length; base += blockDim.x) {
          unsigned i = base + t;
          if (i < length && coarse_bin(scores[i * col_stride]) == coarse) {
            int pos = atomicAdd(&ties, 1);
            if (pos < needed) output[kTopK - 1 - pos] = i;
          }
          __syncthreads();
          bool complete = ties >= needed;
          __syncthreads();
          if (complete) break;
        }
      }
      return;
    }
    first_shift -= 8 * (__clz(minimum ^ maximum) / 8);
    mask = first_shift == 24 ? 0 : ~0u << (first_shift + 8);
    prefix = minimum & mask;
  }
  unsigned scan_length = buffered ? count : length;
  bool take_prefix = false;
  for (int shift = first_shift; shift >= 0; shift -= 8) {
    hist.clear();
    for (unsigned j = t; j < scan_length; j += blockDim.x) {
      int i = buffered ? candidates[j] : j;
      float value = scores[i * col_stride];
      unsigned key = ordered_key(value);
      if ((buffered || coarse_bin(value) == coarse) && (key & mask) == prefix)
        atomicAdd(&hist.counts[(key >> shift) & 255], 1);
    }
    hist.select(needed);
    prefix |= static_cast<unsigned>(hist.cutoff) << shift;
    mask |= 255u << shift;
    needed = hist.needed;
    take_prefix = hist.equal == needed;
    __syncthreads();  // All threads must consume the cutoff before the next pass.
    if (take_prefix) break;
  }
  for (unsigned j = t; j < scan_length; j += blockDim.x) {
    int i = buffered ? candidates[j] : j;
    float value = scores[i * col_stride];
    if (!buffered && coarse_bin(value) != coarse) continue;
    unsigned key = ordered_key(value) & mask;
    if (key > prefix || (take_prefix && key == prefix)) {
      output[atomicAdd(&written, 1)] = i;
    } else if (key == prefix) {
      int pos = atomicAdd(&ties, 1);
      if (pos < needed) output[kTopK - 1 - pos] = i;
    }
  }
}
}  // namespace

using tvm::ffi::TensorView;

void fused_qsa_topk(TensorView scores, TensorView lengths, TensorView output) {
  auto device = scores.device();
  auto stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
  fused_qsa_topk_kernel<<<scores.size(0), kThreads, 0, stream>>>(
      static_cast<const float*>(scores.data_ptr()), scores.stride(0), scores.stride(1),
      static_cast<const int*>(lengths.data_ptr()), lengths.stride(0), scores.size(1),
      static_cast<int*>(output.data_ptr()));
  auto status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_qsa_topk, fused_qsa_topk);
