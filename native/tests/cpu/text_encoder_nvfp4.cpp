#include "check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
using check::require;
namespace te = h3::text_encoder;
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* name) : path(fs::temp_directory_path() / name) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void write_probe_ckpt(const fs::path& file, bool is_nvfp4, bool is_qwen3vl) {
  std::vector<std::byte> dummy(64, std::byte{0});
  std::vector<std::pair<std::string, TensorView>> tensors;
  if (is_qwen3vl) {
    tensors.push_back({"model.embed_tokens.weight", {Dtype::bf16, {2, 16}, dummy.data(), 64}});
    tensors.push_back({"visual.patch_embed.proj.weight", {Dtype::bf16, {2, 16}, dummy.data(), 64}});
    if (is_nvfp4) {
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight", {Dtype::u8, {8, 8}, dummy.data(), 64}});
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight_scale", {Dtype::f8_e4m3, {8, 1}, dummy.data(), 8}});
      tensors.push_back({"model.layers.0.self_attn.qkv_proj.weight_scale_2", {Dtype::f32, {1}, dummy.data(), 4}});
    } else {
      tensors.push_back({"model.layers.0.self_attn.q_proj.weight", {Dtype::i8, {8, 8}, dummy.data(), 64}});
    }
  } else {
    tensors.push_back({"blocks.0.attn.qkv_proj.weight", {Dtype::i8, {8, 8}, dummy.data(), 64}});
  }
  write_safetensors(file, tensors);
}

void test_nvfp4_layout() {
  const std::size_t int8_slot = te::layer_slot_bytes(te::WeightPrecision::int8);
  const std::size_t nvfp4_slot = te::layer_slot_bytes(te::WeightPrecision::nvfp4);
  const std::size_t nvfp4a8_slot = te::layer_slot_bytes(te::WeightPrecision::nvfp4a8);
  require(nvfp4_slot == nvfp4a8_slot, "nvfp4 and nvfp4a8 must share identical weight slot layout");
  require(nvfp4_slot > 0 && nvfp4_slot < int8_slot, "nvfp4 slot must be strictly smaller than int8 slot");

  constexpr std::size_t k_align = 256;
  auto proj_bytes = [&](int rows, int cols) {
    return round_up(std::size_t(rows) * (cols / 2), k_align) +
           round_up(std::size_t(rows) * (cols / linear::nvfp4::k_block_elems), k_align) +
           round_up(sizeof(float), k_align);
  };
  const std::size_t expected_slot =
      proj_bytes(te::qkv_rows, te::hidden) + proj_bytes(te::hidden, te::q_heads * te::head_dim) +
      proj_bytes(2 * te::ffn, te::hidden) + proj_bytes(te::hidden, te::ffn) +
      round_up(std::size_t(te::hidden) * 2, k_align) + round_up(std::size_t(te::hidden) * 2, k_align) +
      round_up(std::size_t(te::head_dim) * 2, k_align) + std::size_t(te::head_dim) * 2;
  require(nvfp4_slot == expected_slot, "Placer nvfp4 slot bytes mismatch");

  alignas(256) std::byte dummy_base[256]{};
  const te::LayerNvfp4 l = te::layer_nvfp4_at(dummy_base, linear::nvfp4::k_block_elems, false);
  require(l.qkv.rows == te::qkv_rows && l.qkv.cols == te::hidden, "qkv shape");
  require(l.o.rows == te::hidden && l.o.cols == te::q_heads * te::head_dim, "o shape");
  require(l.gate_up.rows == 2 * te::ffn && l.gate_up.cols == te::hidden, "gate_up shape");
  require(l.down.rows == te::hidden && l.down.cols == te::ffn, "down shape");
  require(!l.scales_packed, "scales_packed flag must propagate");
  for (const linear::Weight* w : {&l.qkv, &l.o, &l.gate_up, &l.down}) {
    require(w->hadamard == linear::nvfp4::k_block_elems && w->group_size == linear::nvfp4::k_block_elems,
            "nvfp4 weight metadata");
    require(reinterpret_cast<std::uintptr_t>(w->codes) % k_align == 0 &&
                reinterpret_cast<std::uintptr_t>(w->block_scale) % k_align == 0 &&
                reinterpret_cast<std::uintptr_t>(w->scale) % k_align == 0,
            "nvfp4 pointers must be 256-byte aligned");
  }
  const auto end_ptr = reinterpret_cast<std::uintptr_t>(l.k_norm) + std::size_t(te::head_dim) * 2;
  const auto base_ptr = reinterpret_cast<std::uintptr_t>(dummy_base);
  require(end_ptr - base_ptr == nvfp4_slot, "layer_nvfp4_at end offset must match layer_slot_bytes");

  const std::size_t vram_w4 = te::estimate_vram_bytes(te::WeightPrecision::int4, 512, 0, 0, std::size_t(24) << 30, false);
  const std::size_t vram_nvfp4 =
      te::estimate_vram_bytes(te::WeightPrecision::nvfp4, 512, 0, 0, std::size_t(24) << 30, false);
  require(vram_nvfp4 < vram_w4, "nvfp4 peak VRAM estimate must be smaller than int4 (no 262 MB unpack scratch)");
  std::printf("  [PASS] layout: nvfp4_slot=%.2f MiB (int8=%.2f MiB) est_vram_nvfp4=%.1f MiB (< int4 %.1f MiB)\n",
              double(nvfp4_slot) / 1048576.0, double(int8_slot) / 1048576.0, double(vram_nvfp4) / 1048576.0,
              double(vram_w4) / 1048576.0);
}

void test_checkpoint_detection() {
  TempDir dir("tela_test_qwen3vl_nvfp4_cpu");
  const fs::path p_i8 = dir.path / "qwen3vl_i8.safetensors";
  const fs::path p_fp4 = dir.path / "qwen3vl_nvfp4.safetensors";
  const fs::path p_dit = dir.path / "dit.safetensors";
  write_probe_ckpt(p_i8, false, true);
  write_probe_ckpt(p_fp4, true, true);
  write_probe_ckpt(p_dit, false, false);

  const Safetensors s_i8(p_i8), s_fp4(p_fp4), s_dit(p_dit);
  require(te::is_qwen3vl_checkpoint(s_i8) && !te::is_nvfp4_checkpoint(s_i8), "int8 qwen3vl detection");
  require(te::is_qwen3vl_checkpoint(s_fp4) && te::is_nvfp4_checkpoint(s_fp4), "nvfp4 qwen3vl detection");
  require(!te::is_qwen3vl_checkpoint(s_dit) && !te::is_nvfp4_checkpoint(s_dit), "non-qwen3vl detection");
  std::printf("  [PASS] checkpoint detection (int8 / nvfp4 / non-qwen3vl)\n");
}

void test_sm120_profile_gate() {
  const gpu::Facts sm86{.cc = 86, .sms = 82, .l2 = 6 << 20, .smem = 100 << 10, .vram = std::size_t(24) << 30};
  const gpu::Facts sm89{.cc = 89, .sms = 128, .l2 = 72 << 20, .smem = 100 << 10, .vram = std::size_t(24) << 30, .has_fp8 = true};
  const gpu::Facts sm120{.cc = 120, .sms = 170, .l2 = 96 << 20, .smem = 100 << 10, .vram = std::size_t(32) << 30, .has_fp8 = true, .has_fp4 = true};

  for (const std::string_view q : {"quant=text=nvfp4", "quant=text=nvfp4a8"}) {
    const std::string_view pair[1] = {q};
    const engine::Options opts = engine::parse(pair);
    for (const gpu::Facts& f : {sm86, sm89}) {
      bool threw = false;
      try {
        (void)engine::pick_profile(f, opts);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      require(threw, "text=nvfp4 must be rejected on sm < 120");
    }
    (void)engine::pick_profile(sm120, opts);
  }
  std::printf("  [PASS] sm_120 gate rejects sm_86/sm_89 and accepts sm_120\n");
}

}

int main() {
  std::printf("text_encoder_nvfp4\n");
  test_nvfp4_layout();
  test_checkpoint_detection();
  test_sm120_profile_gate();
  std::printf("PASS\n");
  return 0;
}
