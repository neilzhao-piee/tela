#pragma once

#include "engine/codecopsd.h"
#include "engine/stages.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

inline constexpr std::string_view k_vae_fp16_file = "minimax_h3_video_vae_fp16.safetensors";
inline constexpr std::string_view k_vae_int8_file = "minimax_h3_video_vae_int8_convrot.safetensors";
inline constexpr std::string_view k_ostris_image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view k_minimax_image_vae_file = "minimax_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view k_text_int8_file = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
inline constexpr std::string_view k_text_nvfp4_file = "qwen3vl_32b_minimax_h3_nvfp4.safetensors";

enum class PreviewMode : std::uint8_t { auto_, on, off };
enum class WindowBlend : std::uint8_t { auto_, average, pin };

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path models;
  std::filesystem::path text_encoder = k_text_int8_file;
  std::filesystem::path video_vae = k_vae_fp16_file;
  std::filesystem::path video_vae_decode = k_vae_int8_file;
  std::filesystem::path image_vae = "auto";
  std::filesystem::path audio_vae = "minimax_h3_audio_vae_fp32.safetensors";
  std::filesystem::path tokenizer;
  std::filesystem::path act_scales;
  std::filesystem::path hessians;
  std::filesystem::path capture_hessians;
  std::vector<lora::File> loras;
  int device = 0;
  bool is_cache = true;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool is_preload_codecs = false;
  std::size_t vram_budget = 0;
  int window_frames = 0;
  int window_overlap = 0;
  bool is_window_rope_global = false;
  WindowBlend window_blend = WindowBlend::auto_;
  PreviewMode preview = PreviewMode::auto_;
  float cfg_scale = 0.0f;
  std::string prompt_neg;
  std::string sampler_name = "lcm";
  int steps = 0;
  std::filesystem::path dwd_adapter;
  std::filesystem::path first_frame;
  std::filesystem::path last_frame;
  linear::Format quantize_format = linear::Format::int4;
  bool is_nvfp4_hadamard = false;
  bool has_explicit_audio_mode = false;
  bool has_explicit_knots = false;
  bool has_explicit_sampler = false;
  bool has_explicit_cfg = false;
  bool has_explicit_video_vae = false;
  bool has_explicit_image_vae = false;
  bool has_explicit_text_encoder = false;
  bool has_explicit_megapixels = false;
  bool has_explicit_vram_budget = false;
  bool has_explicit_preload_codecs = false;
  gpu::Overrides overrides;
  plan::Settings attention;
  PackSettings pack;
  CodecOpsdSettings codec_opsd;
};

std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir = {});

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir = {});

std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir, bool prefer_nvfp4 = false);

std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir);

void apply_env_defaults(Options& options);

Options parse(std::span<const std::string_view> pairs, Options options = {});

void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio);

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options);

struct RenderMeta {
  std::string model = "tela";
  std::string quant = "int8";
};

RenderMeta render_meta(const h3_engine* engine);

}
