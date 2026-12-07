#include "kernels/linear/blas.h"

#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace h3::linear {
namespace {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kPad = 8;
constexpr int kStride = kBK + kPad;
constexpr int kThreads = 128;

__global__ void __launch_bounds__(kThreads)
    sm75_bf16_gemm_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                          __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                          int m, int n, int k, std::int64_t ldw, std::int64_t ldx, std::int64_t ldy,
                          std::int64_t stride_x, std::int64_t stride_y, float alpha, float beta,
                          bool trans_w, bool trans_x) {
  __shared__ alignas(128) __nv_bfloat16 sA[kBM * kStride];
  __shared__ alignas(128) __nv_bfloat16 sB[kBN * kStride];

  const int batch = int(blockIdx.z);
  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;

  const __nv_bfloat16* xb = x + std::size_t(batch) * stride_x;
  __nv_bfloat16* yb = y + std::size_t(batch) * stride_y;

  float acc[2][4][4] = {};

  for (int k0 = 0; k0 < k; k0 += kBK) {
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 5, c = idx & 31;
      const int gr = bm + r, gk = k0 + c;
      __nv_bfloat16 va = __float2bfloat16_rn(0.f);
      if (gr < m && gk < k) {
        va = trans_x ? xb[std::size_t(gk) * ldx + gr] : xb[std::size_t(gr) * ldx + gk];
      }
      sA[r * kStride + c] = va;

      const int gn = bn + r;
      __nv_bfloat16 vb = __float2bfloat16_rn(0.f);
      if (gn < n && gk < k) {
        vb = trans_w ? w[std::size_t(gn) * ldw + gk] : w[std::size_t(gk) * ldw + gn];
      }
      sB[r * kStride + c] = vb;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      std::uint32_t fa[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra = wm * 32 + mi * 16 + (lane & 15);
        const int ca = ks * 16 + ((lane >> 4) * 8);
        attn::ptx::ldsm4(fa[mi], attn::ptx::to_smem(&sA[ra * kStride + ca]));
      }
#pragma unroll
      for (int ni2 = 0; ni2 < 2; ++ni2) {
        const int br = wn * 32 + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
        const int bc = ks * 16 + (((lane >> 3) & 1) * 8);
        std::uint32_t fb[4];
        attn::ptx::ldsm4(fb, attn::ptx::to_smem(&sB[br * kStride + bc]));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          attn::ptx::mma_bf16(acc[mi][2 * ni2], fa[mi], fb[0], fb[1]);
          attn::ptx::mma_bf16(acc[mi][2 * ni2 + 1], fa[mi], fb[2], fb[3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int gr = bm + wm * 32 + mi * 16 + gid + 8 * rr;
      if (gr >= m) continue;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int gn = bn + wn * 32 + ni * 8 + 2 * t4 + cc;
          if (gn >= n) continue;
          float val = alpha * acc[mi][ni][2 * rr + cc];
          __nv_bfloat16& dst = yb[std::size_t(gr) * ldy + gn];
          if (beta != 0.f) val += beta * __bfloat162float(dst);
          if (bias != nullptr) val += __bfloat162float(bias[gn]);
          dst = __float2bfloat16_rn(val);
        }
      }
    }
  }
}

}

void sm75_bf16_dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (g.m <= 0 || g.n <= 0 || g.k <= 0 || g.batches <= 0) return;
  const int w_rows = g.trans_w ? g.k : g.n;
  const int x_rows = g.trans_x ? g.m : g.k;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : w_rows;
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : x_rows;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  const dim3 grid(unsigned((g.n + kBN - 1) / kBN), unsigned((g.m + kBM - 1) / kBM), unsigned(g.batches));
  sm75_bf16_gemm_kernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(g.w), static_cast<const __nv_bfloat16*>(g.x),
      static_cast<__nv_bfloat16*>(g.y), static_cast<const __nv_bfloat16*>(g.bias),
      g.m, g.n, g.k, ldw, ldx, ldy, g.stride_x, g.stride_y, g.alpha, g.beta, g.trans_w, g.trans_x);
  CUDA_CHECK(cudaGetLastError());
}

}
