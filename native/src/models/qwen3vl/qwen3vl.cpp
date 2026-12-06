#include "models/qwen3vl/qwen3vl.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/norm/norm.h"
#include "models/qwen3vl/kernels/qwen3vl_kernels.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl_tokens.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <library_types.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::text_encoder {


struct Encoder {
  std::optional<Safetensors> file;
  std::filesystem::path checkpoint_path;
  std::size_t embed_offset_bytes = 0;
  std::size_t embed_vocab_rows = 0;
  Tokenizer tokenizer;
  Host host;
  linear::Path nvfp4_proj_path = linear::Path::base;
  linear::Path nvfp4_down_path = linear::Path::w4a8;
  bool emulate_nvfp4 = false;
  std::size_t vram_budget = 0;
  Arena arena;
  mutable std::unique_ptr<Pinned> d2h_stage;
  mutable std::unique_ptr<PinnedUploader> uploader;
  mutable bool logged_d2h_fallback = false;
  Encoder(const std::filesystem::path& checkpoint, const std::filesystem::path& dir, WeightPrecision precision,
          bool emulate = false, linear::Path proj_path = linear::Path::base, linear::Path down_path = linear::Path::w4a8)
      : checkpoint_path(checkpoint),
        tokenizer(dir, h3_added_tokens()),
        nvfp4_proj_path(precision == WeightPrecision::nvfp4a8 ? linear::Path::w4a8 : proj_path),
        nvfp4_down_path(precision == WeightPrecision::nvfp4a8 ? linear::Path::w4a8 : down_path),
        emulate_nvfp4(emulate) {
    file.emplace(checkpoint);
    const TensorView& embed_view = file->at("model.embed_tokens.weight");
    if (embed_view.dtype != Dtype::bf16 || embed_view.shape.size() != 2 || embed_view.shape[1] != hidden)
      throw std::runtime_error("text encoder: model.embed_tokens.weight must be BF16 [*, " + std::to_string(hidden) +
                               "], got " + std::string(dtype_name(embed_view.dtype)));
    const auto off = file->mapped().offset_of(embed_view.data, embed_view.bytes);
    if (!off) throw std::runtime_error("text encoder: model.embed_tokens.weight not backed by checkpoint file");
    embed_offset_bytes = *off;
    embed_vocab_rows = static_cast<std::size_t>(embed_view.shape[0]);
    if (is_nvfp4_precision(precision)) {
      if (!emulate_nvfp4) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        const int cc = prop.major * 10 + prop.minor;
        if (cc < 120) {
          throw std::runtime_error("text encoder: NVFP4 requires Blackwell (sm_120+); got sm_" + std::to_string(cc) +
                                   "; use --quant text=int8 or --quant text=int4");
        }
      }
      host = load_nvfp4(*file, precision);
    } else {
      if (is_nvfp4_checkpoint(*file)) {
        throw std::runtime_error(checkpoint.string() +
                                 ": checkpoint is NVFP4; pass --quant text=nvfp4 or --quant text=nvfp4a8");
      }
      host = (precision == WeightPrecision::int4 ? load_w4(*file, checkpoint) : load(*file));
    }
    if (host.region) file.reset();
  }
};

namespace {

constexpr std::size_t k_align = 256;
constexpr std::size_t k_cublas_workspace = std::size_t(4) << 20;
constexpr std::size_t k_row_bytes = std::size_t(hidden) * sizeof(__nv_bfloat16);
constexpr std::size_t k_tight_vram_bytes = std::size_t(12) << 30;
constexpr std::size_t k_auto_tight_total_vram = std::size_t(13) << 30;

std::size_t rgb_bytes(const Picture& p) { return std::size_t(p.h) * p.w * 3; }

bool same_picture(const Picture& a, const Picture& b) { return a.rgb == b.rgb && a.h == b.h && a.w == b.w; }

std::size_t max_rgb_stage(std::span<const Span> spans) {
  std::size_t peak = 0;
  for (const Span& s : spans) {
    const std::size_t bytes =
        round_up(rgb_bytes(s.first), k_align) + (same_picture(s.first, s.second) ? 0 : round_up(rgb_bytes(s.second), k_align));
    peak = std::max(peak, bytes);
  }
  return peak;
}

struct SpanChunk {
  std::size_t span_begin = 0, span_count = 0;
  int patch_begin = 0, patches = 0;
  int merged_begin = 0;
  std::size_t seg_offset = 0;
};

std::vector<SpanChunk> partition_spans(std::span<const Span> spans, int max_chunk_patches) {
  std::vector<SpanChunk> chunks;
  std::size_t seg_off = 0;
  int patch_off = 0;
  std::size_t i = 0;
  while (i < spans.size()) {
    SpanChunk c;
    c.span_begin = i;
    c.patch_begin = patch_off;
    c.merged_begin = patch_off / (merge * merge);
    c.seg_offset = seg_off;
    while (i < spans.size()) {
      const int p = spans[i].grid.h * spans[i].grid.w;
      if (c.span_count > 0 && max_chunk_patches > 0 && c.patches + p > max_chunk_patches) break;
      c.patches += p;
      ++c.span_count;
      ++i;
    }
    patch_off += c.patches;
    seg_off += c.span_count + 1;
    chunks.push_back(c);
  }
  return chunks;
}

struct VisionScratch {
  nn::Tensor<float> x{};
  nn::Tensor<float> w_fp32{};
  nn::Tensor<float> b_fp32{};
  nn::Workspace ws{};
  nn::Tensor<float2> rope{};
  nn::Tensor<std::int32_t> segs{};
  nn::Tensor<int2> grids{};
  nn::Workspace rgb{};
  int work_patches = 0;
};

VisionScratch alloc_vision_scratch(nn::Ctx& c, std::span<const Span> spans, std::span<const SpanChunk> chunks) {
  VisionScratch vs;
  int total_patches = 0;
  for (const SpanChunk& ch : chunks) {
    total_patches += ch.patches;
    vs.work_patches = std::max(vs.work_patches, ch.patches);
  }
  vs.x = c.alloc<float>(total_patches, vision_hidden);
  vs.w_fp32 = c.alloc<float>(hidden, merged_cols);
  vs.b_fp32 = c.alloc<float>(1, hidden);
  vs.ws = c.alloc_ws(k_cublas_workspace);
  vs.rope = c.alloc<float2>(vs.work_patches, k_vision_head_dim / 2);
  vs.segs = c.alloc<std::int32_t>(1, int(spans.size() + chunks.size()));
  vs.grids = c.alloc<int2>(1, int(spans.size()));
  vs.rgb = c.alloc_ws(max_rgb_stage(spans));
  return vs;
}

void tf32_linear_into(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, nn::Tensor<float> y,
                      const VisionScratch& vs) {
  if (x.empty() || c.is_measuring()) return;
  const int n = w.rows, k = w.cols;
  vision_ops::widen_bf16(static_cast<const __nv_bfloat16*>(w.codes), vs.w_fp32.data, std::size_t(n) * k, c.stream);
  if (w.bias) vision_ops::widen_bf16(w.bias, vs.b_fp32.data, std::size_t(n), c.stream);
  nn::dense_gemm(c, {.w = vs.w_fp32.data,
                     .x = x.data,
                     .y = y.data,
                     .bias = w.bias ? vs.b_fp32.data : nullptr,
                     .m = x.rows,
                     .n = n,
                     .k = k,
                     .ab_type = CUDA_R_32F,
                     .cd_type = CUDA_R_32F,
                     .compute = CUBLAS_COMPUTE_32F_FAST_TF32,
                     .workspace = vs.ws.data,
                     .workspace_bytes = vs.ws.bytes});
}

nn::Tensor<float> tf32_linear(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, const VisionScratch& vs) {
  auto y = c.alloc<float>(x.rows, w.rows);
  tf32_linear_into(c, x, w, y, vs);
  return y;
}

void run_vision_block(nn::Ctx& c, const VisionBlock& blk, nn::Tensor<float> x, const float2* rope,
                      const std::int32_t* segs, int span_count, const VisionScratch& vs) {
  {
    auto sc = c.scope();
    auto qkv_bf16 = c.alloc<__nv_bfloat16>(x.rows, 3 * vision_hidden);
    auto attn_bf16 = c.alloc<__nv_bfloat16>(x.rows, vision_hidden);
    {
      auto qkv_sc = c.scope();
      auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm1_w, blk.norm1_b, k_vision_eps}(c, x);
      auto qkv_f32 = tf32_linear(c, normed, blk.qkv, vs);
      if (!c.is_measuring()) to_bf16(qkv_f32.data, qkv_bf16.data, qkv_f32.numel(), c.stream);
    }
    nn::attend(c, nn::packed_qkv(qkv_bf16, attn_bf16, k_vision_heads, k_vision_heads, k_vision_head_dim,
                                 rope, k_vision_head_dim / 2)
                      .full()
                      .with_segments(segs, span_count));
    {
      auto proj_sc = c.scope();
      auto attn_f32 = c.alloc<float>(x.rows, vision_hidden);
      if (!c.is_measuring()) vision_ops::widen_bf16(attn_bf16.data, attn_f32.data, attn_bf16.numel(), c.stream);
      auto proj = tf32_linear(c, attn_f32, blk.proj, vs);
      if (!c.is_measuring()) vision_ops::add_residual(x.data, proj.data, x.numel(), c.stream);
    }
  }
  {
    auto sc = c.scope();
    auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm2_w, blk.norm2_b, k_vision_eps}(c, x);
    auto h = tf32_linear(c, normed, blk.fc1, vs);
    if (!c.is_measuring()) norm::gelu_tanh(h.data, h.numel(), c.stream);
    tf32_linear_into(c, h, blk.fc2, normed, vs);
    if (!c.is_measuring()) vision_ops::add_residual(x.data, normed.data, x.numel(), c.stream);
  }
}

void run_merger(nn::Ctx& c, const Merger& m, nn::Tensor<const float> x, int norm_width, __nv_bfloat16* out,
                const VisionScratch& vs) {
  auto sc = c.scope();
  const int merged_rows = x.rows / (merge * merge);
  const int norm_rows = (norm_width == merged_cols) ? merged_rows : x.rows;
  auto normed = nn::LayerNorm<float, __nv_bfloat16>{m.norm_w, m.norm_b, k_vision_eps}(
      c, x.view_as<const float>(norm_rows, norm_width));
  auto h = tf32_linear(c, nn::Tensor<const float>(normed).view_as<const float>(merged_rows, merged_cols), m.fc1, vs);
  if (!c.is_measuring()) norm::gelu_exact(h.data, h.numel(), c.stream);
  auto y = tf32_linear(c, h, m.fc2, vs);
  if (!c.is_measuring()) to_bf16(y.data, out, y.numel(), c.stream);
}

void embed_vision_patches(nn::Ctx& c, const Vision& v, nn::Tensor<const float> patches, nn::Tensor<float> x,
                          const std::int32_t* segs, const int2* grids, int span_count, const VisionScratch& vs) {
  auto sc = c.scope();
  auto patch_out = tf32_linear(c, patches, v.patch, vs);
  if (!c.is_measuring())
    vision_ops::add_pos_embed(patch_out.data, v.pos, segs, grids, span_count, x.rows, x.data, c.stream);
}

void attend_lm(nn::Ctx& c, int kv_slot_index, int real_index, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
               const Rows& r, nn::Tensor<__nv_bfloat16> qkv, nn::Tensor<__nv_bfloat16> attn, __nv_bfloat16* prefix_kv,
               const AttnCapture* capture) {
  const std::size_t kv_layer = std::size_t(2) * kv_heads * r.cached_rows * head_dim;
  __nv_bfloat16* cache = prefix_kv ? (prefix_kv + std::size_t(kv_slot_index) * kv_layer) : nullptr;
  if (r.prefix_rows > 0) {
    nn::attend(c, nn::packed_qkv(qkv.slice(0, r.prefix_rows), attn.slice(0, r.prefix_rows),
                                 q_heads, kv_heads, head_dim, r.rope, head_dim / 2)
                      .causal()
                      .qk_norm(q_norm, k_norm, eps)
                      .write_kv(cache));
  }
  const int clip_rows = r.rows - r.prefix_rows;
  const float2* clip_rope = r.rope ? (r.rope + std::size_t(r.prefix_rows) * (head_dim / 2)) : nullptr;
  nn::attend(c, nn::packed_qkv(qkv.slice(r.prefix_rows, clip_rows), attn.slice(r.prefix_rows, clip_rows),
                               q_heads, kv_heads, head_dim, clip_rope, head_dim / 2)
                    .causal()
                    .qk_norm(q_norm, k_norm, eps)
                    .with_segments(r.segments, r.clips)
                    .prefix_kv(cache, r.cached_rows));

  if (!c.is_measuring() && capture && (real_index == 24 || real_index == 40)) {
    if (float* dst = (real_index == 24) ? capture->l24 : capture->l40) {
      reduce_prompt_attn(qkv.row(r.prefix_rows), cache, r.cached_rows, capture->clip_rows, capture->prompt_begin, dst,
                         c.stream);
    }
  }
}

linear::Weight materialize_weight(nn::Ctx&, const linear::Weight& w) { return w; }

linear::Weight materialize_weight(nn::Ctx& c, const W4Linear& w) {
  auto unpacked = c.alloc<std::int8_t>(w.rows, w.cols);
  if (!c.is_measuring()) unpack_w4_to_i8(w.codes, w.params, w.rows, w.cols, unpacked.data, c.stream);
  return {.codes = unpacked.data, .scale = w.scale, .rows = w.rows, .cols = w.cols};
}

template <class LayerT>
void forward_lm_layer_impl(nn::Ctx& c, int index, const LayerT& w, const Rows& r, float* h, __nv_bfloat16* prefix_kv,
                      const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot) {
  if (r.rows <= 0) return;
  const int a_step = std::max(attn_chunk, 1);
  const int m_step = std::max(mlp_chunk_rows, 1);
  {
    auto attn_scope = c.scope();
    auto qkv = c.alloc<__nv_bfloat16>(r.rows, qkv_rows);
    auto attn = c.alloc<__nv_bfloat16>(r.rows, q_heads * head_dim);
    {
      auto sc = c.scope();
      const linear::Weight iw = materialize_weight(c, w.qkv);
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        auto coded_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, n, hidden));
        if (!c.is_measuring()) {
          const linear::Coded xq = rms_norm_quantize_int8(h + std::size_t(begin) * hidden, w.ln1, n, eps,
                                                          coded_ws.data, c.stream);
          linear::int8::multiply(xq, iw, qkv.slice(begin, n).data, c.stream);
        }
      }
    }
    attend_lm(c, is_single_kv_slot ? 0 : index, index, w.q_norm, w.k_norm, r, qkv, attn, prefix_kv, capture);
    {
      auto sc = c.scope();
      nn::Linear o_proj{.w = materialize_weight(c, w.o), .format = linear::Format::int8, .chunk_rows = 0};
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        auto delta = o_proj(c, nn::Tensor<const __nv_bfloat16>(attn).slice(begin, n));
        if (!c.is_measuring()) add_residual(h + std::size_t(begin) * hidden, delta.data, std::size_t(n) * hidden, c.stream);
      }
    }
  }
  for (int begin = 0; begin < r.rows; begin += m_step) {
    auto step = c.scope();
    const int n = std::min(m_step, r.rows - begin);
    auto act = c.alloc<__nv_bfloat16>(n, ffn);
    {
      auto gate_sc = c.scope();
      const linear::Weight iw = materialize_weight(c, w.gate_up);
      auto coded_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, n, hidden));
      if (!c.is_measuring()) {
        const linear::Coded xq = rms_norm_quantize_int8(h + std::size_t(begin) * hidden, w.ln2, n, eps,
                                                        coded_ws.data, c.stream);
        linear::int8::multiply_swiglu(xq, iw, act.data, c.stream);
      }
    }
    {
      auto down_sc = c.scope();
      nn::Linear down_proj{.w = materialize_weight(c, w.down), .format = linear::Format::int8, .chunk_rows = 0};
      auto delta = down_proj(c, act);
      if (!c.is_measuring()) add_residual(h + std::size_t(begin) * hidden, delta.data, std::size_t(n) * hidden, c.stream);
    }
  }
}

linear::Weight ensure_nvfp4_scales(nn::Ctx& c, const linear::Weight& src, bool scales_packed) {
  if (scales_packed) return src;
  linear::Weight out = src;
  auto packed = c.alloc_ws(std::size_t(src.rows) * (src.cols / linear::nvfp4::k_block_elems));
  if (!c.is_measuring()) {
    linear::nvfp4::pack_weight_scales(src.block_scale, static_cast<std::uint8_t*>(packed.data), src.rows, src.cols,
                                      c.stream);
  }
  out.block_scale = static_cast<const std::uint8_t*>(packed.data);
  return out;
}

void run_nvfp4_gemm(nn::Ctx& c, const linear::Coded& xq, const linear::Weight& w, __nv_bfloat16* y, linear::Path path,
                    bool is_swiglu, bool emulate) {
  if (!emulate) {
    if (c.is_measuring()) return;
    if (is_swiglu) linear::nvfp4::multiply_swiglu(xq, w, y, c.stream, path);
    else linear::nvfp4::multiply(xq, w, y, c.stream, path);
    return;
  }
  auto sc = c.scope();
  auto x_f32 = c.alloc<float>(xq.rows, xq.cols);
  auto w_f32 = c.alloc<float>(w.rows, w.cols);
  auto y_f32 = c.alloc<float>(xq.rows, w.rows);
  auto ws = c.alloc_ws(k_cublas_workspace);
  if (c.is_measuring()) return;
  detail::dequantize_nvfp4_coded_f32(xq, path, x_f32.data, c.stream);
  linear::nvfp4::dequantize_weight(w, w_f32.data, c.stream);
  nn::dense_gemm(c, {.w = w_f32.data,
                     .x = x_f32.data,
                     .y = y_f32.data,
                     .bias = nullptr,
                     .m = xq.rows,
                     .n = w.rows,
                     .k = w.cols,
                     .ab_type = CUDA_R_32F,
                     .cd_type = CUDA_R_32F,
                     .compute = CUBLAS_COMPUTE_32F,
                     .workspace = ws.data,
                     .workspace_bytes = ws.bytes});
  if (is_swiglu) detail::dual_swiglu_f32_to_bf16(y_f32.data, y, xq.rows, w.rows / 2, c.stream);
  else to_bf16(y_f32.data, y, std::size_t(xq.rows) * w.rows, c.stream);
}

void forward_lm_layer_nvfp4(nn::Ctx& c, int index, const LayerNvfp4& w, const Rows& r, float* h,
                            __nv_bfloat16* prefix_kv, linear::Path proj_path, linear::Path down_path,
                            const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                            bool emulate = false) {
  if (r.rows <= 0) return;
  const int a_step = std::max(attn_chunk, 1);
  const int m_step = std::max(mlp_chunk_rows, 1);
  {
    auto attn_scope = c.scope();
    auto qkv = c.alloc<__nv_bfloat16>(r.rows, qkv_rows);
    auto attn = c.alloc<__nv_bfloat16>(r.rows, q_heads * head_dim);
    {
      auto sc = c.scope();
      const linear::Weight qkv_w = ensure_nvfp4_scales(c, w.qkv, w.scales_packed);
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        auto normed = c.alloc<__nv_bfloat16>(n, hidden);
        auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, hidden, proj_path));
        linear::Coded xq{.rows = n, .cols = hidden};
        if (!c.is_measuring()) {
          rms_norm_f32_to_bf16(h + std::size_t(begin) * hidden, w.ln1, n, eps, normed.data, c.stream);
          xq = linear::nvfp4::quantize(linear::Input::plain, normed.data, n, hidden, coded_ws.data, c.stream,
                                       qkv_w.hadamard, qkv_w.smooth_scale, proj_path);
        }
        run_nvfp4_gemm(c, xq, qkv_w, c.is_measuring() ? nullptr : qkv.slice(begin, n).data, proj_path, false, emulate);
      }
    }
    attend_lm(c, is_single_kv_slot ? 0 : index, index, w.q_norm, w.k_norm, r, qkv, attn, prefix_kv, capture);
    {
      auto sc = c.scope();
      const linear::Weight o_w = ensure_nvfp4_scales(c, w.o, w.scales_packed);
      for (int begin = 0; begin < r.rows; begin += a_step) {
        auto step = c.scope();
        const int n = std::min(a_step, r.rows - begin);
        auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, o_w.cols, proj_path));
        auto delta = c.alloc<__nv_bfloat16>(n, hidden);
        linear::Coded xq{.rows = n, .cols = o_w.cols};
        if (!c.is_measuring()) {
          xq = linear::nvfp4::quantize(linear::Input::plain, attn.slice(begin, n).data, n, o_w.cols, coded_ws.data,
                                       c.stream, o_w.hadamard, o_w.smooth_scale, proj_path);
        }
        run_nvfp4_gemm(c, xq, o_w, delta.data, proj_path, false, emulate);
        if (!c.is_measuring())
          add_residual(h + std::size_t(begin) * hidden, delta.data, std::size_t(n) * hidden, c.stream);
      }
    }
  }
  for (int begin = 0; begin < r.rows; begin += m_step) {
    auto step = c.scope();
    const int n = std::min(m_step, r.rows - begin);
    auto act = c.alloc<__nv_bfloat16>(n, ffn);
    {
      auto gate_sc = c.scope();
      const linear::Weight gu_w = ensure_nvfp4_scales(c, w.gate_up, w.scales_packed);
      auto normed = c.alloc<__nv_bfloat16>(n, hidden);
      auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, hidden, proj_path));
      linear::Coded xq{.rows = n, .cols = hidden};
      if (!c.is_measuring()) {
        rms_norm_f32_to_bf16(h + std::size_t(begin) * hidden, w.ln2, n, eps, normed.data, c.stream);
        xq = linear::nvfp4::quantize(linear::Input::plain, normed.data, n, hidden, coded_ws.data, c.stream,
                                     gu_w.hadamard, gu_w.smooth_scale, proj_path);
      }
      run_nvfp4_gemm(c, xq, gu_w, act.data, proj_path, true, emulate);
    }
    {
      auto down_sc = c.scope();
      const linear::Weight down_w = ensure_nvfp4_scales(c, w.down, w.scales_packed);
      auto coded_ws = c.alloc_ws(linear::nvfp4::coded_bytes(linear::Input::plain, n, ffn, down_path));
      auto delta = c.alloc<__nv_bfloat16>(n, hidden);
      linear::Coded xq{.rows = n, .cols = ffn};
      if (!c.is_measuring()) {
        xq = linear::nvfp4::quantize(linear::Input::plain, act.data, n, ffn, coded_ws.data, c.stream, down_w.hadamard,
                                     down_w.smooth_scale, down_path);
      }
      run_nvfp4_gemm(c, xq, down_w, delta.data, down_path, false, emulate);
      if (!c.is_measuring())
        add_residual(h + std::size_t(begin) * hidden, delta.data, std::size_t(n) * hidden, c.stream);
    }
  }
}

std::size_t effective_budget_bytes(std::size_t explicit_budget_bytes) {
  return explicit_budget_bytes > 0 ? explicit_budget_bytes : parse::default_vram_budget_bytes();
}

struct PassPlan {
  int ring_slots = slots;
  int attn_chunk = k_mlp_chunk;
  int mlp_chunk_rows = k_mlp_chunk;
  int max_vision_patches = 0;
  bool is_single_kv_slot = false;
  bool offload_ds12 = false;
};

PassPlan make_pass_plan(WeightPrecision precision, int rows, int vision_rows, int total_patches, int prefix_rows,
                        bool need_kv, std::size_t budget_bytes, std::size_t total_vram) {
  PassPlan p;
  const bool is_tight =
      (budget_bytes > 0 && budget_bytes <= k_tight_vram_bytes) || (budget_bytes == 0 && total_vram <= k_auto_tight_total_vram);

  if (precision == WeightPrecision::int4 || is_nvfp4_precision(precision)) p.ring_slots = 2;
  else p.ring_slots = is_tight ? 2 : slots;

  p.is_single_kv_slot = (prefix_rows > 0 && !need_kv);

  const int clamped_rows = std::max(rows, 1);
  if (is_tight && clamped_rows > 2500) {
    p.attn_chunk = 1024;
    p.mlp_chunk_rows = 1024;
  } else if (clamped_rows > k_mlp_chunk) {
    p.attn_chunk = 2048;
    p.mlp_chunk_rows = 2048;
  } else {
    p.attn_chunk = std::min(clamped_rows, k_mlp_chunk);
    p.mlp_chunk_rows = std::min(clamped_rows, k_mlp_chunk);
  }

  if (total_patches > 8192) {
    if (is_tight) p.max_vision_patches = 4096;
    else if (total_patches > 16384) p.max_vision_patches = 8192;
  }

  const std::size_t ds_one_bytes = std::size_t(vision_rows) * k_row_bytes;
  p.offload_ds12 = (ds_one_bytes > (std::size_t(64) << 20)) && (is_tight || ds_one_bytes > (std::size_t(100) << 20));
  return p;
}

struct Stack {
  int prefix_rows = 0, rows = 0;
  std::vector<Span> spans;
  std::vector<std::int32_t> segments;
  std::vector<std::int32_t> text, vision;
  std::vector<__nv_bfloat16> embeds;
  std::vector<float2> rope;
  bool capture_saliency = false;
  int capture_prompt_begin = 0, capture_clip_rows = 0;
};

template <class OnVision, class OnText>
void walk_tokens(const Tokens& t, std::span<const std::uint8_t> vision_keep, OnVision&& on_vision, OnText&& on_text) {
  if (!vision_keep.empty() && vision_keep.size() != t.vision.size())
    throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                             " != vision tokens " + std::to_string(t.vision.size()));
  for (std::size_t r = 0, v = 0; r < t.ids.size(); ++r) {
    if (v < t.vision.size() && t.vision[v] == int(r)) {
      on_vision(r, vision_keep.empty() || vision_keep[v] != 0);
      ++v;
    } else {
      on_text(r);
    }
  }
}

class EmbedReader {
 public:
  explicit EmbedReader(const Encoder& e) : vocab_rows_(e.embed_vocab_rows), base_offset_bytes_(e.embed_offset_bytes) {
    if (e.file) {
      mapped_ = e.file->at("model.embed_tokens.weight").data;
    } else {
      stream_.open(e.checkpoint_path, std::ios::binary);
      if (!stream_) throw std::runtime_error("text encoder: cannot open " + e.checkpoint_path.string());
    }
  }

  void append_row(std::int32_t token_id, std::vector<__nv_bfloat16>& dst) {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_rows_)
      throw std::out_of_range("text encoder: token id out of embed_tokens range");
    const std::size_t at = dst.size();
    dst.resize(at + hidden);
    if (mapped_) {
      std::memcpy(dst.data() + at, mapped_ + static_cast<std::size_t>(token_id) * k_row_bytes, k_row_bytes);
      return;
    }
    const std::uint64_t pos =
        static_cast<std::uint64_t>(base_offset_bytes_) + static_cast<std::uint64_t>(token_id) * k_row_bytes;
    stream_.seekg(static_cast<std::streamoff>(pos));
    stream_.read(reinterpret_cast<char*>(dst.data() + at), static_cast<std::streamsize>(k_row_bytes));
    if (!stream_) throw std::runtime_error("text encoder: failed reading embed_tokens row");
  }

 private:
  const std::byte* mapped_ = nullptr;
  std::ifstream stream_;
  std::size_t vocab_rows_ = 0;
  std::size_t base_offset_bytes_ = 0;
};

void append_rows(Stack& s, const Tokens& t, std::span<const Picture> pictures, bool is_video,
                 EmbedReader& embeds, std::span<const std::uint8_t> vision_keep) {
  const int base = s.rows;
  const auto table = rope(t);
  constexpr std::size_t pairs = head_dim / 2;
  int kept = 0;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) {
        if (!keep) {
          s.vision.push_back(-1);
          return;
        }
        s.vision.push_back(base + kept++);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      },
      [&](std::size_t r) {
        s.text.push_back(base + kept++);
        embeds.append_row(t.ids[r], s.embeds);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      });
  for (std::size_t g = 0; g < t.grids.size(); ++g) {
    if (!is_video) {
      s.spans.push_back({pictures[g], pictures[g], t.grids[g]});
    } else {
      s.spans.push_back({pictures[std::min(2 * g, pictures.size() - 1)],
                         pictures[std::min(2 * g + 1, pictures.size() - 1)], t.grids[g]});
    }
  }
  s.rows += kept;
}

std::vector<std::uint8_t> filter_tags(const Tokens& t, std::span<const std::uint8_t> vision_keep) {
  if (vision_keep.empty()) return t.tags;
  std::vector<std::uint8_t> out;
  out.reserve(t.tags.size());
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) { if (keep) out.push_back(t.tags[r]); },
      [&](std::size_t r) { out.push_back(t.tags[r]); });
  return out;
}

void kept_vision_meta(const Tokens& t, std::span<const std::uint8_t> vision_keep, int offset,
                      std::vector<std::int32_t>& vision_rows_out, int* after_last_vision_end = nullptr) {
  int kept = 0, last_ve = -1;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t, bool keep) { if (keep) vision_rows_out.push_back(offset + kept++); },
      [&](std::size_t r) { if (t.ids[r] == vision_end) last_ve = kept; ++kept; });
  if (after_last_vision_end) *after_last_vision_end = last_ve + 1;
}

std::vector<std::uint8_t> build_prefix_vkeep(std::span<const Picture> sheets, const Tokens& head) {
  if (std::none_of(sheets.begin(), sheets.end(), [](const Picture& p) { return !p.vision_keep.empty(); })) return {};
  std::vector<std::uint8_t> out;
  out.reserve(head.vision.size());
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::size_t count = std::size_t(head.grids[i].h / merge) * (head.grids[i].w / merge);
    if (sheets[i].vision_keep.empty()) {
      out.insert(out.end(), count, 1);
    } else {
      if (sheets[i].vision_keep.size() != count) throw std::runtime_error("text encoder: sheet vision_keep size mismatch");
      out.insert(out.end(), sheets[i].vision_keep.begin(), sheets[i].vision_keep.end());
    }
  }
  return out;
}

template <class T>
T* upload(const std::vector<T>& v, void* at, cudaStream_t stream) {
  if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync(at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(at);
}

std::size_t index_bytes(const Stack& s) {
  Bump b = Bump::measure();
  b.alloc<std::int32_t>(s.segments.size());
  b.alloc<std::int32_t>(s.text.size());
  b.alloc<std::int32_t>(s.vision.size());
  return b.bytes();
}

template <class LayerT>
std::size_t measure_lm_work_for(int rows, int attn_chunk, int mlp_chunk_rows) {
  nn::Ctx c = nn::Ctx::measure();
  LayerT w;
  w.qkv = {.rows = qkv_rows, .cols = hidden};
  w.o = {.rows = hidden, .cols = q_heads * head_dim};
  w.gate_up = {.rows = 2 * ffn, .cols = hidden};
  w.down = {.rows = hidden, .cols = ffn};
  const Rows r{.rows = rows};
  forward_lm_layer_impl(c, 0, w, r, nullptr, nullptr, nullptr, attn_chunk, mlp_chunk_rows, false);
  return std::max(c.total_bytes(), std::size_t(rows) * k_row_bytes);
}

std::size_t measure_lm_work_nvfp4(int rows, int attn_chunk, int mlp_chunk_rows, linear::Path proj_path,
                                  linear::Path down_path, bool scales_packed, bool emulate) {
  nn::Ctx c = nn::Ctx::measure();
  LayerNvfp4 w;
  w.qkv = {.rows = qkv_rows, .cols = hidden};
  w.o = {.rows = hidden, .cols = q_heads * head_dim};
  w.gate_up = {.rows = 2 * ffn, .cols = hidden};
  w.down = {.rows = hidden, .cols = ffn};
  w.scales_packed = scales_packed;
  const Rows r{.rows = rows};
  forward_lm_layer_nvfp4(c, 0, w, r, nullptr, nullptr, proj_path, down_path, nullptr, attn_chunk, mlp_chunk_rows, false,
                         emulate);
  return std::max(c.total_bytes(), std::size_t(rows) * k_row_bytes);
}

std::size_t measure_lm_work(WeightPrecision precision, int rows, int attn_chunk, int mlp_chunk_rows,
                            linear::Path proj_path = linear::Path::base, linear::Path down_path = linear::Path::w4a8,
                            bool scales_packed = true, bool emulate = false) {
  if (is_nvfp4_precision(precision)) {
    const linear::Path eff_proj = (precision == WeightPrecision::nvfp4a8) ? linear::Path::w4a8 : proj_path;
    const linear::Path eff_down = (precision == WeightPrecision::nvfp4a8) ? linear::Path::w4a8 : down_path;
    return measure_lm_work_nvfp4(rows, attn_chunk, mlp_chunk_rows, eff_proj, eff_down, scales_packed, emulate);
  }
  return precision == WeightPrecision::int4 ? measure_lm_work_for<LayerW4>(rows, attn_chunk, mlp_chunk_rows)
                                            : measure_lm_work_for<Layer>(rows, attn_chunk, mlp_chunk_rows);
}

struct Layout {
  enum Id {
    ring, prefix_kv, vision_scratch, merged, ds0, ds1, ds2, embeds, h, lm_work, attn_l24, attn_l40, rope, indices, count
  };
  std::vector<Slot> slots = std::vector<Slot>(count);
  Placement placed;
};

Layout lay_out(const Encoder& e, const Stack& s, int cached_rows, const PassPlan& plan) {
  const Host& host = e.host;
  Layout l;
  const int vrows = int(s.vision.size());
  const auto all = [](std::size_t b) { return Slot{b, 0, 2}; };
  const auto lm = [](std::size_t b) { return Slot{b, 2, 2}; };
  const int kv_layers = plan.is_single_kv_slot ? 1 : layers;

  l.slots[Layout::ring] = all(std::size_t(plan.ring_slots) * host.pieces.slot_bytes);
  l.slots[Layout::prefix_kv] = all(std::size_t(kv_layers) * 2 * kv_heads * cached_rows * head_dim * 2);
  l.slots[Layout::vision_scratch] = Slot{vision_bytes_budgeted(s.spans, plan.max_vision_patches), 0, 0};
  l.slots[Layout::merged] = Slot{std::size_t(vrows) * k_row_bytes, 0, 1};
  l.slots[Layout::ds0] = all(std::size_t(vrows) * k_row_bytes);
  l.slots[Layout::ds1] = Slot{std::size_t(vrows) * k_row_bytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::ds2] = Slot{std::size_t(vrows) * k_row_bytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::embeds] = Slot{s.embeds.size() * sizeof(__nv_bfloat16), 1, 1};
  l.slots[Layout::h] = Slot{std::size_t(s.rows) * hidden * sizeof(float), 1, 2};
  l.slots[Layout::lm_work] = lm(measure_lm_work(host.precision, s.rows, plan.attn_chunk, plan.mlp_chunk_rows,
                                                e.nvfp4_proj_path, e.nvfp4_down_path, host.nvfp4_scales_packed,
                                                e.emulate_nvfp4));
  const std::size_t attn_bytes = s.capture_saliency ? std::size_t(cached_rows + s.capture_clip_rows) * sizeof(float) : 0;
  l.slots[Layout::attn_l24] = lm(attn_bytes);
  l.slots[Layout::attn_l40] = lm(attn_bytes);
  l.slots[Layout::rope] = lm(s.rope.size() * sizeof(float2));
  l.slots[Layout::indices] = all(index_bytes(s));
  l.placed = arena::pack_slots(l.slots);
  return l;
}

struct PassOut {
  std::vector<__nv_bfloat16> states;
  std::vector<float> attn_l24, attn_l40;
};

template <class RunLayerFn>
void stream_layers_pageable(const Encoder& e, std::byte* ring_device, cudaStream_t compute, RunLayerFn&& run_layer_fn) {
  const std::size_t slot_bytes = e.host.pieces.slot_bytes;
  if (!e.uploader) e.uploader = std::make_unique<PinnedUploader>("text_layer_unpinned");
  std::byte* dev[2] = {ring_device, ring_device + slot_bytes};

  int cuda_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cuda_dev));
  gpu::Event start = gpu::Event::create();
  gpu::Event copied[2] = {gpu::Event::create(), gpu::Event::create()};
  gpu::Event freed[2] = {gpu::Event::create(), gpu::Event::create()};
  gpu::Stream copy = gpu::Stream::create(true, true);
  start.record(compute);
  start.wait_on(copy);

  std::mutex mu;
  std::condition_variable cv;
  int enqueued = 0, released = 0;
  bool stop = false;
  std::exception_ptr err;

  struct DrainGuard {
    PinnedUploader* up;
    ~DrainGuard() noexcept { if (up) up->drain(); }
  } drain_guard{e.uploader.get()};

  std::jthread uploader([&] {
    try {
      CUDA_CHECK(cudaSetDevice(cuda_dev));
      const bool from_mmap = !e.host.region;
      bool used_mmap = false;
      std::vector<DevCopy> batch;
      for (int layer = 0; layer < layers; ++layer) {
        const int s = layer & 1;
        if (layer >= 2) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return released > layer - 2 || stop; });
          if (stop) return;
          lk.unlock();
          freed[s].wait_on(copy);
        }
        const auto& layer_copies = e.host.pieces.copies[static_cast<std::size_t>(e.host.vision_piece_count + layer)];
        batch.clear();
        batch.reserve(layer_copies.size());
        for (const Copy& c : layer_copies) {
          if (from_mmap) {
            const ByteSource src = e.file->slice(c.host, c.bytes);
            if (!used_mmap && detail::source_uses_mmap(src)) used_mmap = true;
            batch.push_back({dev[s] + c.offset, src});
          } else {
            batch.push_back({dev[s] + c.offset, {c.host, c.bytes, nullptr, 0}});
          }
        }
        e.uploader->upload_batch(batch, copy);
        copied[s].record(copy);
        {
          std::lock_guard<std::mutex> lk(mu);
          enqueued = layer + 1;
        }
        cv.notify_all();
      }
      if (used_mmap && e.file) detail::release_mapped_pages(e.file->mapped());
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(mu);
        err = std::current_exception();
        stop = true;
      }
      cv.notify_all();
    }
  });

  struct StopGuard {
    std::mutex& mu;
    std::condition_variable& cv;
    bool& stop;
    ~StopGuard() {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv.notify_all();
    }
  } stop_guard{mu, cv, stop};

  for (int layer = 0; layer < layers; ++layer) {
    const int s = layer & 1;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return enqueued > layer || err != nullptr; });
      if (err) std::rethrow_exception(err);
    }
    copied[s].wait_on(compute);
    run_layer_fn(layer, dev[s]);
    freed[s].record(compute);
    {
      std::lock_guard<std::mutex> lk(mu);
      released = layer + 1;
    }
    cv.notify_all();
  }
  uploader.join();
  if (err) std::rethrow_exception(err);
}

std::uint64_t sheet_pixel_digest(std::span<const Picture> sheets) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix_bytes = [&](const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  };
  const std::size_t count = sheets.size();
  mix_bytes(&count, sizeof(count));
  for (const Picture& pic : sheets) {
    const int dims[2] = {pic.h, pic.w};
    mix_bytes(dims, sizeof(dims));
    if (pic.rgb && pic.h > 0 && pic.w > 0) mix_bytes(pic.rgb, std::size_t(pic.h) * pic.w * 3);
  }
  return h;
}

std::vector<std::pair<int, int>> extract_grids(const Tokens& t) {
  std::vector<std::pair<int, int>> out;
  out.reserve(t.grids.size());
  for (const Grid& g : t.grids) out.emplace_back(g.h, g.w);
  return out;
}

void run_lm_layers(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                   const PassPlan& plan, const VisionOut& vout, const std::int32_t* segments,
                   const std::int32_t* vision, const AttnCapture* cap,
                   const std::vector<__nv_bfloat16>& ds1_host, const std::vector<__nv_bfloat16>& ds2_host,
                   std::unique_ptr<Ring>& pinned_ring, int lm_piece_offset, cudaStream_t stream) {
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = bf(Layout::prefix_kv);
  const bool w4 = e.host.precision == WeightPrecision::int4;
  const bool nvfp4 = is_nvfp4_precision(e.host.precision);
  const std::size_t lm_bytes = l.slots[Layout::lm_work].bytes;
  std::byte* const lm_base = at(Layout::lm_work);

  const Rows rows{.rows = s.rows, .prefix_rows = s.prefix_rows, .cached_rows = cached_rows, .segments = segments,
                  .clips = int(s.segments.size()) - 1, .rope = upload(s.rope, at(Layout::rope), stream)};

  const auto exec_layer = [&](int layer, const std::byte* slot) {
    nn::Ctx ctx = nn::Ctx::over(lm_base, lm_bytes, stream);
    if (nvfp4) {
      forward_lm_layer_nvfp4(ctx, layer, layer_nvfp4_at(slot, e.host.nvfp4_hadamard, e.host.nvfp4_scales_packed), rows,
                             h_ptr, kv_ptr, e.nvfp4_proj_path, e.nvfp4_down_path, cap, plan.attn_chunk,
                             plan.mlp_chunk_rows, plan.is_single_kv_slot, e.emulate_nvfp4);
    } else if (w4) {
      forward_lm_layer_impl(ctx, layer, layer_w4_at(slot), rows, h_ptr, kv_ptr, cap, plan.attn_chunk,
                            plan.mlp_chunk_rows, plan.is_single_kv_slot);
    } else {
      forward_lm_layer_impl(ctx, layer, layer_at(slot), rows, h_ptr, kv_ptr, cap, plan.attn_chunk,
                            plan.mlp_chunk_rows, plan.is_single_kv_slot);
    }
    if (layer < 3 && !s.vision.empty()) {
      __nv_bfloat16* ds_ptr = vout.deepstack[layer];
      if (plan.offload_ds12 && layer > 0) {
        const auto& src = (layer == 1) ? ds1_host : ds2_host;
        CUDA_CHECK(cudaMemcpyAsync(vout.deepstack[0], src.data(), src.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream));
        ds_ptr = vout.deepstack[0];
      }
      scatter(Scatter::add, h_ptr, ds_ptr, vision, int(s.vision.size()), stream);
    }
  };

  if (pinned_ring) {
    for (int layer = 0; layer < layers; ++layer) {
      auto slot = pinned_ring->lease(lm_piece_offset + layer);
      exec_layer(layer, slot.ptr);
      slot.release();
    }
    pinned_ring.reset();
  } else {
    stream_layers_pageable(e, at(Layout::ring), stream, exec_layer);
  }
}

PassOut readback_pass_outputs(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                              const AttnCapture& cap, std::vector<__nv_bfloat16>& prefix_kv, bool need_kv,
                              cudaStream_t stream) {
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = reinterpret_cast<__nv_bfloat16*>(at(Layout::prefix_kv));
  auto* const final_out = reinterpret_cast<__nv_bfloat16*>(at(Layout::lm_work));
  to_bf16(h_ptr, final_out, std::size_t(s.rows) * hidden, stream);

  const std::size_t states_bytes = std::size_t(s.rows) * hidden * sizeof(__nv_bfloat16);
  const std::size_t kv_bytes = (s.prefix_rows > 0 && need_kv) ? l.slots[Layout::prefix_kv].bytes : 0;
  const std::size_t need_d2h = states_bytes + kv_bytes;
  if (need_d2h > 0 && (!e.d2h_stage || e.d2h_stage->size() < need_d2h)) {
    e.d2h_stage.reset();
    try {
      e.d2h_stage = try_pin(need_d2h, os::host_pin_headroom_bytes());
      if (e.d2h_stage && !e.d2h_stage->is_pinned()) e.d2h_stage.reset();
    } catch (const std::exception&) {
      e.d2h_stage.reset();
    }
    if (!e.d2h_stage && !e.logged_d2h_fallback) {
      e.logged_d2h_fallback = true;
      perf::state().note("text_d2h_pageable", "pinned_alloc_failed");
      log("[tela:perf]", "event=text_d2h_fallback reason=pinned_alloc_failed impact=pageable_d2h");
    }
  }

  PassOut out;
  out.states.resize(std::size_t(s.rows) * hidden);
  if (kv_bytes > 0) prefix_kv.resize(kv_bytes / sizeof(__nv_bfloat16));
  if (s.capture_saliency) {
    const std::size_t n = std::size_t(cached_rows) + s.capture_clip_rows;
    out.attn_l24.resize(n);
    out.attn_l40.resize(n);
  }
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    if (s.capture_saliency) {
      const std::size_t n = out.attn_l24.size();
      CUDA_CHECK(cudaMemcpyAsync(out.attn_l24.data(), cap.l24, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(out.attn_l40.data(), cap.l40, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (e.d2h_stage && e.d2h_stage->size() >= need_d2h) {
      std::byte *d2h_states = e.d2h_stage->data(), *d2h_kv = d2h_states + states_bytes;
      CUDA_CHECK(cudaMemcpyAsync(d2h_states, final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
      if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(d2h_kv, kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      d2h_guard.dismiss();
      std::memcpy(out.states.data(), d2h_states, states_bytes);
      if (kv_bytes > 0) std::memcpy(prefix_kv.data(), d2h_kv, kv_bytes);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(out.states.data(), final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
      if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(prefix_kv.data(), kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      d2h_guard.dismiss();
    }
  }
  return out;
}

PassOut run_pass(const Encoder& e, Arena& arena, const Stack& s, int cached_rows,
                 std::vector<__nv_bfloat16>& prefix_kv, bool need_kv, cudaStream_t stream) {
  int total_patches = 0;
  for (const Span& sp : s.spans) total_patches += sp.grid.h * sp.grid.w;
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const PassPlan plan = make_pass_plan(e.host.precision, s.rows, int(s.vision.size()), total_patches, s.prefix_rows,
                                       need_kv, effective_budget_bytes(e.vram_budget), total_vram);

  const Layout l = lay_out(e, s, cached_rows, plan);
  if (arena.capacity() < l.placed.peak) arena.resize(l.placed.peak);
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };

  Bump idx = Bump::over(at(Layout::indices), l.slots[Layout::indices].bytes);
  const auto* segments = upload(s.segments, idx.alloc<std::int32_t>(s.segments.size()), stream);
  const auto* text = upload(s.text, idx.alloc<std::int32_t>(s.text.size()), stream);
  const auto* vision = upload(s.vision, idx.alloc<std::int32_t>(s.vision.size()), stream);
  if (s.prefix_rows == 0 && cached_rows > 0) upload(prefix_kv, at(Layout::prefix_kv), stream);

  const VisionOut vout{bf(Layout::merged), {bf(Layout::ds0), bf(Layout::ds1), bf(Layout::ds2)}};
  std::unique_ptr<Ring> pinned_ring;
  std::unique_ptr<Pieces> lm_only_pieces;
  int lm_piece_offset = e.host.vision_piece_count;
  if (s.spans.empty()) {
    if (e.host.is_pinned()) {
      lm_only_pieces = std::make_unique<Pieces>(
          Pieces{{e.host.pieces.copies.begin() + e.host.vision_piece_count, e.host.pieces.copies.end()},
                 e.host.pieces.slot_bytes});
      pinned_ring = std::make_unique<Ring>(*lm_only_pieces, plan.ring_slots, at(Layout::ring), stream);
      pinned_ring->prefetch();
      lm_piece_offset = 0;
    }
  } else if (e.host.is_pinned()) {
    pinned_ring = std::make_unique<Ring>(e.host.pieces, plan.ring_slots, at(Layout::ring), stream);
    pinned_ring->prefetch();
    run_vision_pieces(*pinned_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  } else {
    Pieces v_only{{e.host.pieces.copies.begin(), e.host.pieces.copies.begin() + e.host.vision_piece_count},
                  e.host.pieces.slot_bytes};
    Ring v_ring(v_only, plan.ring_slots, at(Layout::ring), stream);
    v_ring.prefetch();
    run_vision_pieces(v_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  }

  std::vector<__nv_bfloat16> ds1_host, ds2_host;
  if (plan.offload_ds12 && !s.vision.empty()) {
    const std::size_t elems = std::size_t(s.vision.size()) * hidden;
    ds1_host.resize(elems);
    ds2_host.resize(elems);
    CUDA_CHECK(cudaMemcpyAsync(ds1_host.data(), vout.deepstack[1], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ds2_host.data(), vout.deepstack[2], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
  }

  AttnCapture cap;
  if (s.capture_saliency) {
    const std::size_t attn_bytes = l.slots[Layout::attn_l24].bytes;
    cap = {s.capture_prompt_begin, s.capture_clip_rows, reinterpret_cast<float*>(at(Layout::attn_l24)),
           reinterpret_cast<float*>(at(Layout::attn_l40))};
    CUDA_CHECK(cudaMemsetAsync(cap.l24, 0, attn_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(cap.l40, 0, attn_bytes, stream));
  }

  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  scatter(Scatter::copy, h_ptr, upload(s.embeds, at(Layout::embeds), stream), text, int(s.text.size()), stream);
  if (!s.vision.empty()) scatter(Scatter::copy, h_ptr, vout.merged, vision, int(s.vision.size()), stream);

  run_lm_layers(e, arena, l, s, cached_rows, plan, vout, segments, vision, s.capture_saliency ? &cap : nullptr,
                ds1_host, ds2_host, pinned_ring, lm_piece_offset, stream);
  return readback_pass_outputs(e, arena, l, s, cached_rows, cap, prefix_kv, need_kv, stream);
}

std::size_t clips_per_pass(const Encoder& e, int prefix_rows, int clip_rows, std::size_t clips, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t budget = effective_budget_bytes(e.vram_budget);
  const std::size_t avail = budget > 0 ? std::min(free_vram, budget) : free_vram;
  const PassPlan p =
      make_pass_plan(e.host.precision, prefix_rows + clip_rows, prefix_rows + clip_rows, 0, prefix_rows,
                     save_prefix || clips > 1, budget, total_vram);
  const std::size_t kv_layers = p.is_single_kv_slot ? 1 : layers;
  const std::size_t unpack = e.host.precision == WeightPrecision::int4 ? std::size_t(2) * ffn * hidden : 0;
  const std::size_t fixed = std::size_t(p.ring_slots) * e.host.pieces.slot_bytes +
                            kv_layers * 2 * kv_heads * prefix_rows * head_dim * 2 +
                            std::size_t(p.mlp_chunk_rows) * (ffn * 2 + hidden * 2 + hidden) + unpack + (std::size_t(256) << 20);
  const std::size_t per_row =
      std::size_t(hidden) * sizeof(float) + std::size_t(qkv_rows + q_heads * head_dim) * 2 + 3 * k_row_bytes;
  if (avail <= fixed) return 1;
  return std::clamp<std::size_t>((avail - fixed) / per_row / std::max(clip_rows, 1), 1, clips);
}

}

std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches) {
  if (spans.empty()) return 0;
  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches);
  nn::Ctx c = nn::Ctx::measure();
  const VisionScratch vs = alloc_vision_scratch(c, spans, chunks);
  const nn::Tensor<float> x_chunk = vs.x.slice(0, vs.work_patches);

  Vision v{};
  v.patch = {.rows = vision_hidden, .cols = patch_cols};
  v.blocks[0].qkv = {.rows = 3 * vision_hidden, .cols = vision_hidden};
  v.blocks[0].proj = {.rows = vision_hidden, .cols = vision_hidden};
  v.blocks[0].fc1 = {.rows = vision_ffn, .cols = vision_hidden};
  v.blocks[0].fc2 = {.rows = vision_hidden, .cols = vision_ffn};
  v.deepstack[0].fc1 = {.rows = merged_cols, .cols = merged_cols};
  v.deepstack[0].fc2 = {.rows = hidden, .cols = merged_cols};
  v.merger.fc1 = {.rows = merged_cols, .cols = merged_cols};
  v.merger.fc2 = {.rows = hidden, .cols = merged_cols};

  {
    auto patch_sc = c.scope();
    auto patches_buf = c.alloc<float>(vs.work_patches, patch_cols);
    embed_vision_patches(c, v, patches_buf, x_chunk, nullptr, nullptr, 0, vs);
  }
  run_vision_block(c, v.blocks[0], x_chunk, nullptr, nullptr, 0, vs);
  run_merger(c, v.deepstack[0], x_chunk, merged_cols, nullptr, vs);
  run_merger(c, v.merger, x_chunk, vision_hidden, nullptr, vs);
  return c.total_bytes();
}

std::size_t vision_bytes(std::span<const Span> spans) { return vision_bytes_budgeted(spans, 0); }

void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream) {
  auto* stage = static_cast<std::uint8_t*>(rgb_scratch);
  int offset = 0;
  for (const Span& s : spans) {
    const std::size_t bytes0 = rgb_bytes(s.first);
    CUDA_CHECK(cudaMemcpyAsync(stage, s.first.rgb, bytes0, cudaMemcpyHostToDevice, stream));
    const std::uint8_t* rgb1 = stage;
    if (!same_picture(s.first, s.second)) {
      std::uint8_t* stage1 = stage + round_up(bytes0, k_align);
      CUDA_CHECK(cudaMemcpyAsync(stage1, s.second.rgb, rgb_bytes(s.second), cudaMemcpyHostToDevice, stream));
      rgb1 = stage1;
    }
    vision_ops::patchify_span(stage, s.first.h, s.first.w, rgb1, s.second.h, s.second.w, s.grid.h, s.grid.w,
                              out + std::size_t(offset) * patch_cols, stream);
    offset += s.grid.h * s.grid.w;
  }
}

void run_vision_pieces(Ring& ring, int v_pieces, std::span<const Span> spans, void* scratch, const VisionOut& out,
                       int max_chunk_patches, cudaStream_t stream) {
  if (v_pieces != vision_pieces && v_pieces != k_vision_pieces_w4)
    throw std::invalid_argument("run_vision_pieces: unsupported vision piece count " + std::to_string(v_pieces));
  if (spans.empty()) {
    for (int p = 0; p < v_pieces; ++p) {
      auto guard = ring.lease(p);
      guard.release();
    }
    return;
  }

  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches);
  nn::Ctx c = nn::Ctx::over(scratch, vision_bytes_budgeted(spans, max_chunk_patches), stream);
  const VisionScratch vs = alloc_vision_scratch(c, spans, chunks);

  std::vector<std::int32_t> all_segs;
  all_segs.reserve(spans.size() + chunks.size());
  std::vector<int2> all_grids(spans.size());
  for (const SpanChunk& ch : chunks) {
    std::int32_t off = 0;
    all_segs.push_back(0);
    for (std::size_t j = 0; j < ch.span_count; ++j) {
      const Span& s = spans[ch.span_begin + j];
      off += s.grid.h * s.grid.w;
      all_segs.push_back(off);
      all_grids[ch.span_begin + j] = make_int2(s.grid.h, s.grid.w);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(vs.segs.data, all_segs.data(), all_segs.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(vs.grids.data, all_grids.data(), all_grids.size() * sizeof(int2),
                             cudaMemcpyHostToDevice, stream));

  const bool single_chunk = chunks.size() == 1;
  auto single_patch_sc = c.scope();
  auto single_patches = single_chunk ? c.alloc<float>(vs.work_patches, patch_cols) : nn::Tensor<float>{};
  if (single_chunk) {
    patchify(spans, vs.rgb.data, single_patches.data, stream);
    vision_ops::build_rope(vs.segs.data, vs.grids.data, int(spans.size()), vs.work_patches, vs.rope.data, stream);
  }

  std::vector<const std::byte*> slot_ptrs(v_pieces);
  for (int p = 0; p < v_pieces; ++p) slot_ptrs[p] = ring.slot(p);
  const Vision v = vision_at(slot_ptrs);

  struct StageSpec {
    int pre_begin, pre_end, ds_tap, post_begin, post_end;
    bool emit_final;
  };
  static constexpr StageSpec k_stages_3[vision_pieces] = {
      {0, k_deepstack_blocks[0] + 1, 0, 0, 0, false},
      {k_deepstack_blocks[0] + 1, k_deepstack_blocks[1] + 1, 1, 0, 0, false},
      {k_deepstack_blocks[1] + 1, k_deepstack_blocks[2] + 1, 2, k_deepstack_blocks[2] + 1, vision_blocks, true},
  };
  static constexpr StageSpec k_stages_5[k_vision_pieces_w4] = {
      {0, 8, -1, 0, 0, false},
      {8, 9, 0, 9, 13, false},
      {13, 17, 1, 17, 18, false},
      {18, 25, -1, 0, 0, false},
      {25, 25, 2, 25, vision_blocks, true},
  };
  const std::span<const StageSpec> schedule = (v_pieces == vision_pieces) ? std::span<const StageSpec>(k_stages_3)
                                                                          : std::span<const StageSpec>(k_stages_5);

  for (int piece = 0; piece < int(schedule.size()); ++piece) {
    const StageSpec& st = schedule[piece];
    auto guard = ring.lease(piece);
    for (const SpanChunk& ch : chunks) {
      const auto x_chunk = vs.x.slice(ch.patch_begin, ch.patches);
      const std::int32_t* segs_c = vs.segs.data + ch.seg_offset;
      const int2* grids_c = vs.grids.data + ch.span_begin;
      if (!single_chunk)
        vision_ops::build_rope(segs_c, grids_c, int(ch.span_count), ch.patches, vs.rope.data, stream);
      if (piece == 0) {
        if (single_chunk) {
          embed_vision_patches(c, v, single_patches, x_chunk, segs_c, grids_c, int(ch.span_count), vs);
          single_patch_sc.rewind();
        } else {
          auto patch_sc = c.scope();
          auto patches_buf = c.alloc<float>(ch.patches, patch_cols);
          patchify(spans.subspan(ch.span_begin, ch.span_count), vs.rgb.data, patches_buf.data, stream);
          embed_vision_patches(c, v, patches_buf, x_chunk, segs_c, grids_c, int(ch.span_count), vs);
        }
      }
      for (int i = st.pre_begin; i < st.pre_end; ++i)
        run_vision_block(c, v.blocks[i], x_chunk, vs.rope.data, segs_c, int(ch.span_count), vs);
      if (st.ds_tap >= 0)
        run_merger(c, v.deepstack[st.ds_tap], x_chunk, merged_cols,
                   out.deepstack[st.ds_tap] + std::size_t(ch.merged_begin) * hidden, vs);
      for (int i = st.post_begin; i < st.post_end; ++i)
        run_vision_block(c, v.blocks[i], x_chunk, vs.rope.data, segs_c, int(ch.span_count), vs);
      if (st.emit_final)
        run_merger(c, v.merger, x_chunk, vision_hidden, out.merged + std::size_t(ch.merged_begin) * hidden, vs);
    }
    guard.release();
  }
}

void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream) {
  run_vision_pieces(ring, vision_pieces, spans, scratch, out, 0, stream);
}

void forward_lm_layer(nn::Ctx& c, int index, const Layer& w, const Rows& rows, float* h, __nv_bfloat16* prefix_kv,
                      const AttnCapture* capture, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot) {
  forward_lm_layer_impl(c, index, w, rows, h, prefix_kv, capture, attn_chunk, mlp_chunk_rows, is_single_kv_slot);
}

void forward_lm_layer(nn::Ctx& c, int index, const LayerNvfp4& w, const Rows& rows, float* h, __nv_bfloat16* prefix_kv,
                      linear::Path proj_path, linear::Path down_path, const AttnCapture* capture, int attn_chunk,
                      int mlp_chunk_rows, bool is_single_kv_slot) {
  forward_lm_layer_nvfp4(c, index, w, rows, h, prefix_kv, proj_path, down_path, capture, attn_chunk, mlp_chunk_rows,
                         is_single_kv_slot, false);
}

namespace detail {

std::unique_ptr<Encoder, Close> open_nvfp4_emulated(const std::filesystem::path& checkpoint,
                                                    const std::filesystem::path& tokenizer,
                                                    linear::Path proj_path, linear::Path down_path) {
  return std::unique_ptr<Encoder, Close>(
      new Encoder(checkpoint, tokenizer, WeightPrecision::nvfp4, true, proj_path, down_path));
}

}

WeightPrecision default_precision() { return WeightPrecision::int8; }

void Close::operator()(Encoder* encoder) const { delete encoder; }

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision) {
  return std::unique_ptr<Encoder, Close>(new Encoder(checkpoint, tokenizer, precision));
}

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer) {
  return open(checkpoint, tokenizer, default_precision());
}

void set_vram_budget(Encoder& encoder, std::size_t bytes) { encoder.vram_budget = bytes; }
void release_scratch(Encoder& encoder) {
  encoder.arena.release();
  if (encoder.uploader) encoder.uploader->release_gpu();
  encoder.d2h_stage.reset();
}

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
    (void)cudaGetLastError();
    total_vram = std::size_t(24) << 30;
    static std::once_flag logged_vram_fallback;
    std::call_once(logged_vram_fallback, [] {
      log("[tela:perf]", "event=text_vram_estimate_fallback reason=cudaMemGetInfo_failed impact=assume_24gb_vram");
    });
  }
  const int patches = std::max(vision_rows, 0) * (merge * merge);
  const PassPlan p =
      make_pass_plan(precision, rows, vision_rows, patches, cached_rows, save_prefix, effective_budget_bytes(vram_budget), total_vram);
  const std::size_t slot_bytes = layer_slot_bytes(precision);
  const std::size_t ring_bytes = std::size_t(p.ring_slots) * slot_bytes;
  const std::size_t kv_bytes = std::size_t(p.is_single_kv_slot ? 1 : layers) * 2 * kv_heads * cached_rows * head_dim * 2;
  const std::size_t ds_one = std::size_t(std::max(vision_rows, 0)) * k_row_bytes;
  const int work_patches = (p.max_vision_patches > 0) ? std::min(patches, p.max_vision_patches) : patches;
  const std::size_t vision_scratch =
      std::size_t(patches) * vision_hidden * sizeof(float) +
      std::size_t(work_patches) * (std::size_t(vision_ffn + 1280) * 4 + std::size_t(4 * vision_hidden) * 2 + 288) +
      (std::size_t(100) << 20);
  const std::size_t phase0 = ring_bytes + kv_bytes + 4 * ds_one + vision_scratch;
  const std::size_t lm_ds = p.offload_ds12 ? ds_one : 3 * ds_one;
  const std::size_t h_bytes = std::size_t(std::max(rows, 1)) * hidden * sizeof(float);
  const std::size_t lm_work = measure_lm_work(precision, std::max(rows, 1), p.attn_chunk, p.mlp_chunk_rows);
  const std::size_t phase2 = ring_bytes + kv_bytes + lm_ds + h_bytes + lm_work + std::size_t(rows) * 512;
  return std::max(phase0, phase2);
}

Batch encode(Encoder& e, std::span<const Picture> sheets, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  if (clips.empty()) throw std::invalid_argument("text_encoder::encode: clips must not be empty");

  const Tokens head = sheets.empty() ? Tokens{} : present(e.tokenizer, sheets, picture_label);
  const std::vector<std::uint8_t> prefix_vkeep = sheets.empty() ? std::vector<std::uint8_t>{} : build_prefix_vkeep(sheets, head);
  const std::vector<std::uint8_t> prefix_tags = filter_tags(head, prefix_vkeep);
  std::vector<std::int32_t> prefix_vrows;
  kept_vision_meta(head, prefix_vkeep, 0, prefix_vrows);

  const std::vector<std::pair<int, int>> head_grids = extract_grids(head);
  const std::uint64_t head_digest = sheets.empty() ? 0ull : sheet_pixel_digest(sheets);

  Batch out;
  const bool is_cached = sheets.empty() ||
                         (cached && !cached->kv.empty() && cached->ids == head.ids &&
                          cached->vision_keep == prefix_vkeep && cached->grids == head_grids &&
                          cached->pixel_digest == head_digest);
  if (!sheets.empty() && is_cached) out.prefix = std::move(*cached);
  out.prefix.rows = int(prefix_tags.size());
  out.prefix.ids = head.ids;
  out.prefix.tags = prefix_tags;
  out.prefix.vision_keep = prefix_vkeep;
  out.prefix.grids = head_grids;
  out.prefix.pixel_digest = head_digest;

  std::vector<Tokens> tokens;
  std::vector<std::vector<std::uint8_t>> clip_tags;
  tokens.reserve(clips.size());
  clip_tags.reserve(clips.size());
  int widest = 0;
  bool any_capture = false;
  for (const Clip& c : clips) {
    tokens.push_back(present(e.tokenizer, c, int(head.ids.size()), head.next));
    clip_tags.push_back(filter_tags(tokens.back(), c.vision_keep));
    widest = std::max(widest, int(clip_tags.back().size()));
    any_capture = any_capture || c.capture_saliency;
  }
  EmbedReader embeds(e);
  const std::size_t step = any_capture ? 1 : clips_per_pass(e, out.prefix.rows, widest, clips.size(), save_prefix);

  for (std::size_t first = 0; first < clips.size(); first += step) {
    const bool computes_prefix = first == 0 && !is_cached;
    Stack s;
    if (computes_prefix) {
      append_rows(s, head, sheets, false, embeds, prefix_vkeep);
      s.prefix_rows = s.rows;
    }
    s.segments.push_back(0);
    for (std::size_t c = first; c < std::min(first + step, clips.size()); ++c) {
      append_rows(s, tokens[c], clips[c].guide, true, embeds, clips[c].vision_keep);
      s.segments.push_back(s.rows - s.prefix_rows);
    }
    std::vector<std::int32_t> clip_vrows;
    if (clips[first].capture_saliency) {
      int prompt_begin = 0;
      kept_vision_meta(tokens[first], clips[first].vision_keep, out.prefix.rows, clip_vrows, &prompt_begin);
      s.capture_saliency = true;
      s.capture_prompt_begin = prompt_begin;
      s.capture_clip_rows = int(clip_tags[first].size());
    }
    const bool need_kv = save_prefix || (first + step < clips.size());
    const PassOut pass = run_pass(e, e.arena, s, out.prefix.rows, out.prefix.kv, need_kv, stream);
    if (computes_prefix)
      out.prefix.states.assign(pass.states.begin(), pass.states.begin() + std::size_t(s.prefix_rows) * hidden);
    for (std::size_t c = first, k = 0; c < std::min(first + step, clips.size()); ++c, ++k) {
      Prompt p;
      p.states = out.prefix.states;
      p.tags = out.prefix.tags;
      const auto begin = pass.states.begin() + std::size_t(s.prefix_rows + s.segments[k]) * hidden;
      const std::size_t kept_n = clip_tags[c].size();
      p.states.insert(p.states.end(), begin, begin + kept_n * hidden);
      p.tags.insert(p.tags.end(), clip_tags[c].begin(), clip_tags[c].end());
      if (clips[c].capture_saliency && k == 0) {
        p.attn_l24 = pass.attn_l24;
        p.attn_l40 = pass.attn_l40;
        p.vision_rows = prefix_vrows;
        p.sheet_vision_count = int(prefix_vrows.size());
        p.vision_rows.insert(p.vision_rows.end(), clip_vrows.begin(), clip_vrows.end());
      }
      out.prompts.push_back(std::move(p));
    }
  }
  if (!save_prefix) out.prefix.kv.clear();
  return out;
}

Batch encode(Encoder& e, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(e, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

}
