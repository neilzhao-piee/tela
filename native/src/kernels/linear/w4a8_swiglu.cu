#include "kernels/linear/blas.h"
#include "kernels/linear/int4_common.cuh"

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

__global__ void swiglu_to_plain_kernel(const __nv_bfloat16* __restrict__ fc1_out, __nv_bfloat16* __restrict__ act_out,
                                       int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int r = int(idx / cols), c = int(idx % cols);
  act_out[idx] = __float2bfloat16_rn(load_elem(Input::swiglu, fc1_out, r, c, cols));
}

constexpr int kRank32 = 32;
constexpr std::size_t kSwiGLUBaseSmem = sizeof(SmemMain80) + kBM * 128 * sizeof(__nv_bfloat16) + kBM * sizeof(__half);
constexpr std::size_t kSwiGLUSmem = kSwiGLUBaseSmem + 128;
// sm_75 port: SmemMain (no B_raw) fits the 64 KB cap; this fused kernel needs ~99 KB and is never
// launched below sm_80 (guarded by device_has_100kb_smem in nn/mlp.cpp and by the opt-in check below).
static_assert(sizeof(SmemMain) == 59648 && sizeof(SmemMain80) == 67840 &&
              sizeof(SwiGLUBranch) * kMaxSwiGLUBranches <= 128 &&
              kSwiGLUSmem == 100992 && kSwiGLUSmem <= 101376);

template <bool HasBranch, bool EmitAct>
__global__ void __launch_bounds__(kThreads, 1) swiglu_quant256_r32_kernel(SwiGLUQuantArgs<std::int8_t> a) {
  extern __shared__ std::uint8_t smem_raw[];

  if constexpr (HasBranch) {
    if (threadIdx.x == 0) {
      auto* sb = reinterpret_cast<SwiGLUBranch*>(smem_raw + kSwiGLUBaseSmem);
#pragma unroll
      for (int bi = 0; bi < kMaxSwiGLUBranches; ++bi) sb[bi] = a.branches[bi];
    }
    __syncthreads();
  }

  int tm = 0, tg = 0;
  map_cta(blockIdx.x, (a.M + kBM - 1) / kBM, a.N_half / 256, a.n_serpentine, tm, tg);
  const std::uint32_t tm_tg = (static_cast<std::uint32_t>(tm) << 16) | static_cast<std::uint32_t>(tg);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  auto& main = *reinterpret_cast<SmemMain80*>(smem_raw);
  constexpr std::size_t kMainBytes = sizeof(SmemMain80);
#else
  auto& main = *reinterpret_cast<SmemMain*>(smem_raw);
  constexpr std::size_t kMainBytes = sizeof(SmemMain);
#endif

#pragma unroll 1
  for (int sub_out = 0; sub_out < 2; ++sub_out) {
    float acc[4][8][4];
    run_mainloop<true, 256>(main, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, a.N_half * 2, a.K, a.s_x_stride, a.N_half * 2,
                            static_cast<int>(tm_tg >> 16) * kBM,
                            static_cast<int>(tm_tg & 0xffffu) * 256 + sub_out * 128, acc);

    const int bm = static_cast<int>(tm_tg >> 16) * kBM;
    const int bn = static_cast<int>(tm_tg & 0xffffu) * 256 + sub_out * 128;
    const int N = a.N_half * 2;
    const bool has_svd = (a.fc1_rank == kRank32 && a.lora_t != nullptr && a.lora_up != nullptr);
    if constexpr (HasBranch) {
      add_svd_and_branches_smem<true>(smem_raw, a.lora_t, a.lora_up, has_svd,
                                      reinterpret_cast<const SwiGLUBranch*>(smem_raw + kSwiGLUBaseSmem),
                                      a.branch_count, a.M, N, bm, bn, acc, sub_out == 1);
    } else if (has_svd) {
      add_svd_r32<true>(smem_raw, a.lora_t, a.lora_up, a.M, N, bm, bn, acc);
    }

    const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<2>();
    auto* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub_out == 0 ? kMainBytes : 0));
    store_swiglu_smem<128, true>(acc, sX_dst, wm, wn, gid, t4);
    __syncthreads();
  }

  const int bm = static_cast<int>(tm_tg >> 16) * kBM;
  const int tg_out = static_cast<int>(tm_tg & 0xffffu);
  quantize_and_lora_down_256<false, EmitAct>(smem_raw, kMainBytes, a.fc2_smooth, a.fc2_lora_down, a.fc2_codes,
                                             a.fc2_s_x, a.fc2_lora_t_f32, a.act_out, a.M, a.N_half, a.fc2_s_stride, bm,
                                             tg_out * 256, tg_out);
}

}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches, int branch_count, __nv_bfloat16* act_out) {
  auto plan = plan_swiglu_quant<std::int8_t, false>(x, fc1, fc2, fc2_codes_mem, scratch_f32, branches, branch_count,
                                                    act_out, "w4a8 multiply_swiglu_quantize");
  const int rows = plan.args.M;
  if (rows > 0) {
    int dev_q = 0, optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev_q));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_q));
    if (optin < int(kSwiGLUSmem)) {
      const int cols = plan.args.N_half;
      if (branch_count > 0) {
        __nv_bfloat16* tmp_fc1 = nullptr;
        CUDA_CHECK(cudaMallocAsync(&tmp_fc1, std::size_t(rows) * fc1.rows * sizeof(__nv_bfloat16), stream));
        multiply(x, fc1, tmp_fc1, stream);
        for (int bi = 0; bi < branch_count; ++bi) {
          if (branches[bi].rank > 0 && branches[bi].mid && branches[bi].up) {
            dense_gemm(DenseGemm{.w = branches[bi].up, .x = branches[bi].mid, .y = tmp_fc1,
                                 .m = rows, .n = fc1.rows, .k = branches[bi].rank,
                                 .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF,
                                 .compute = CUBLAS_COMPUTE_32F, .alpha = 1.f, .beta = 1.f},
                       stream);
          }
        }
        if (act_out) {
          const std::size_t total = std::size_t(rows) * cols;
          swiglu_to_plain_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(tmp_fc1, act_out, rows, cols);
          CUDA_CHECK(cudaGetLastError());
        }
        Coded out = quantize(Input::swiglu, tmp_fc1, rows, cols, fc2, fc2_codes_mem, stream);
        CUDA_CHECK(cudaFreeAsync(tmp_fc1, stream));
        return out;
      }
      __nv_bfloat16* act_buf = act_out;
      if (!act_buf) CUDA_CHECK(cudaMallocAsync(&act_buf, std::size_t(rows) * cols * sizeof(__nv_bfloat16), stream));
      multiply_swiglu(x, fc1, act_buf, stream);
      Coded out = quantize(Input::plain, act_buf, rows, cols, fc2, fc2_codes_mem, stream);
      if (!act_out) CUDA_CHECK(cudaFreeAsync(act_buf, stream));
      return out;
    }
    const int grid = ((rows + kBM - 1) / kBM) * plan.g_tiles;
    auto launch = [&]<bool HasBr, bool EmitA>() {
      const int dev = configure_smem<swiglu_quant256_r32_kernel<HasBr, EmitA>>(int(kSwiGLUSmem));
      plan.args.n_serpentine = use_n_serpentine_swizzle(dev);
      swiglu_quant256_r32_kernel<HasBr, EmitA><<<grid, kThreads, kSwiGLUSmem, stream>>>(plan.args);
    };
    auto run_br = [&]<bool HasBr>() {
      if (act_out) launch.template operator()<HasBr, true>();
      else launch.template operator()<HasBr, false>();
    };
    if (branch_count > 0) run_br.template operator()<true>();
    else run_br.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
    launch_reduce_lora_t_r32(plan.args.fc2_lora_t_f32, plan.lora_t, rows, plan.g_tiles, stream);
  }
  return plan.coded;
}

}
