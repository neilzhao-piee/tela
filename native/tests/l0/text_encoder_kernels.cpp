#include "check.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "test_gpu_utils.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

std::vector<__nv_bfloat16> rms_norm_bf16_ref(const std::vector<float>& h, const std::vector<__nv_bfloat16>& weight,
                                             int rows, int cols, float eps) {
  std::vector<__nv_bfloat16> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const float* x = h.data() + sz(r, cols);
    __nv_bfloat16* y = out.data() + sz(r, cols);
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) ss += double(x[c]) * double(x[c]);
    const float inv = 1.0f / std::sqrt(float(ss / double(cols)) + eps);
    for (int c = 0; c < cols; ++c) y[c] = __float2bfloat16_rn(x[c] * inv * __bfloat162float(weight[sz(c)]));
  }
  return out;
}

void check_rms_norm_quantize_int8(Rng& rng, int rows) {
  constexpr int cols = text_encoder::hidden;
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  const DeviceBuf<__nv_bfloat16> d_normed(rms_norm_bf16_ref(x_host, w_host, rows, cols, eps));
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, rows, cols);
  DeviceBuf<std::uint8_t> d_ref(bytes), d_fus(bytes), d_fus2(bytes);

  const linear::Coded ref =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, d_normed.ptr, rows, cols,
                       d_ref.ptr, 0);
  const linear::Coded fus = text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, eps, d_fus.ptr, 0);
  text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, eps, d_fus2.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  require(fus.rows == rows && fus.cols == cols, "rms_norm_quantize_int8 shape mismatch");
  const auto b_ref = d_ref.download(), b_fus = d_fus.download(), b_fus2 = d_fus2.download();
  const std::size_t det_diffs = test_gpu::count_diff_bytes(b_fus.data(), b_fus2.data(), b_fus.size());
  require(det_diffs == 0, "rms_norm_quantize_int8 is nondeterministic across back-to-back runs");

  const auto ref_codes = test_gpu::download_vec<std::int8_t>(ref.codes, sz(rows, cols));
  const auto fus_codes = test_gpu::download_vec<std::int8_t>(fus.codes, sz(rows, cols));
  const auto ref_scale = test_gpu::download_vec<float>(ref.scale, sz(rows));
  const auto fus_scale = test_gpu::download_vec<float>(fus.scale, sz(rows));

  double max_scale_rel = 0.0;
  int max_code_diff = 0;
  std::size_t code_diffs = 0;
  for (int r = 0; r < rows; ++r) {
    const double rel = std::abs(double(fus_scale[sz(r)]) - double(ref_scale[sz(r)])) /
                       std::max(1e-12, std::abs(double(ref_scale[sz(r)])));
    max_scale_rel = std::max(max_scale_rel, rel);
  }
  for (std::size_t i = 0; i < ref_codes.size(); ++i) {
    const int d = std::abs(int(fus_codes[i]) - int(ref_codes[i]));
    if (d > 0) ++code_diffs;
    max_code_diff = std::max(max_code_diff, d);
  }
  std::printf("  [PASS] rms_norm_quantize_int8 rows=%-4d det_diffs=%zu code_diffs=%zu/%zu max_d=%d scale_rel=%.3e\n",
              rows, det_diffs, code_diffs, ref_codes.size(), max_code_diff, max_scale_rel);
  require(max_code_diff <= 1 && max_scale_rel < 1e-4, "rms_norm_quantize_int8 drifted vs rms_norm_bf16 + quantize");
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "cosine_f32 size mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / std::sqrt(std::max(na * nb, 1e-30));
}

void check_rms_norm_f32_to_bf16(Rng& rng, int rows) {
  constexpr int cols = text_encoder::hidden;
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);
  const auto ref_host = rms_norm_bf16_ref(x_host, w_host, rows, cols, eps);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  DeviceBuf<__nv_bfloat16> d_out(sz(rows, cols)), d_out2(sz(rows, cols));

  text_encoder::rms_norm_f32_to_bf16(d_x.ptr, d_w.ptr, rows, eps, d_out.ptr, 0);
  text_encoder::rms_norm_f32_to_bf16(d_x.ptr, d_w.ptr, rows, eps, d_out2.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got = d_out.download(), got2 = d_out2.download();
  const std::size_t det_diffs = test_gpu::count_diff_bytes(got.data(), got2.data(), got.size() * sizeof(__nv_bfloat16));
  require(det_diffs == 0, "rms_norm_f32_to_bf16 is nondeterministic");

  double err_sq = 0.0, ref_sq = 0.0;
  for (std::size_t i = 0; i < ref_host.size(); ++i) {
    const double a = float(got[i]), b = float(ref_host[i]), d = a - b;
    err_sq += d * d;
    ref_sq += b * b;
  }
  const double rel = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
  std::printf("  [PASS] rms_norm_f32_to_bf16 rows=%-4d det_diffs=%zu rel_l2=%.3e\n", rows, det_diffs, rel);
  require(rel < 1e-3, "rms_norm_f32_to_bf16 drifted vs FP64 reference");
}

void check_nvfp4_dequant_and_swiglu(Rng& rng) {
  constexpr int rows = 32, cols = 512;
  const auto x_f32 = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 1.5);
  std::vector<__nv_bfloat16> x_bf16(x_f32.size());
  for (std::size_t i = 0; i < x_f32.size(); ++i) x_bf16[i] = __float2bfloat16_rn(x_f32[i]);
  const DeviceBuf<__nv_bfloat16> d_x(x_bf16);
  DeviceBuf<float> d_deq(x_f32.size());

  for (int had : {0, linear::nvfp4::k_block_elems}) {
    for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
      const std::size_t cbytes = linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols, path);
      DeviceBuf<std::uint8_t> d_ws(cbytes);
      const linear::Coded coded =
          linear::nvfp4::quantize(linear::Input::plain, d_x.ptr, rows, cols, d_ws.ptr, 0, had, nullptr, path);
      text_encoder::detail::dequantize_nvfp4_coded_f32(coded, path, d_deq.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto deq = d_deq.download();
      const double cos = cosine_f32(x_f32, deq);
      const double bar = (path == linear::Path::w4a8) ? 0.999 : 0.990;
      std::printf("  [PASS] nvfp4 coded dequant had=%-2d path=%-4s cosine=%.6f\n",
                  had, path == linear::Path::w4a8 ? "w4a8" : "base", cos);
      require(cos >= bar, "nvfp4 coded dequant cosine below bar");
    }
  }

  constexpr int half_cols = 256;
  const DeviceBuf<float> d_gu(x_f32);
  DeviceBuf<__nv_bfloat16> d_sw(sz(rows, half_cols));
  text_encoder::detail::dual_swiglu_f32_to_bf16(d_gu.ptr, d_sw.ptr, rows, half_cols, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto sw = d_sw.download();
  double err_sq = 0.0, ref_sq = 0.0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < half_cols; ++c) {
      const double g = x_f32[sz(r, cols) + sz(c)];
      const double u = x_f32[sz(r, cols) + sz(half_cols + c)];
      const double want = (g / (1.0 + std::exp(-g))) * u;
      const double got = float(sw[sz(r, half_cols) + sz(c)]);
      err_sq += (got - want) * (got - want);
      ref_sq += want * want;
    }
  }
  const double rel = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
  std::printf("  [PASS] dual_swiglu_f32_to_bf16 rel_l2=%.3e\n", rel);
  require(rel < 5e-3, "dual_swiglu_f32_to_bf16 drifted vs FP64 reference");

  const std::size_t wbytes = linear::nvfp4::weight_bytes(rows, cols);
  DeviceBuf<std::uint8_t> d_wmem(wbytes);
  DeviceBuf<std::uint8_t> d_lin(sz(rows, cols / linear::nvfp4::k_block_elems));
  DeviceBuf<std::uint8_t> d_repacked(sz(rows, cols / linear::nvfp4::k_block_elems));
  const DeviceBuf<float> d_wf32(x_f32);
  const linear::Weight w = linear::nvfp4::place_weight(d_wmem.ptr, rows, cols, linear::nvfp4::k_block_elems, false);
  linear::nvfp4::quantize_weight(d_wf32.ptr, w, 0, true);
  linear::nvfp4::unpack_weight_scales(w.block_scale, d_lin.ptr, rows, cols, 0);
  linear::nvfp4::pack_weight_scales(d_lin.ptr, d_repacked.ptr, rows, cols, 0);
  linear::Weight w2 = w;
  w2.block_scale = d_repacked.ptr;
  linear::nvfp4::dequantize_weight(w2, d_deq.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const double wcos = cosine_f32(x_f32, d_deq.download());
  std::printf("  [PASS] nvfp4 weight quant+unpack+pack+dequant had=16 cosine=%.6f\n", wcos);
  require(wcos >= 0.992, "nvfp4 weight round-trip cosine below bar");
}

}

int main() {
  return test_gpu::run("text_encoder_kernels", [] {
    Rng rng(0x51573356ULL);
    for (int rows : {1, 17, 128, 300}) {
      check_rms_norm_quantize_int8(rng, rows);
      check_rms_norm_f32_to_bf16(rng, rows);
    }
    check_nvfp4_dequant_and_swiglu(rng);
  });
}
