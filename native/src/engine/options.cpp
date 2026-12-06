#include "engine/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::engine {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;

template <class T = float>
T positive(std::string_view key, std::string_view value, std::string_view text) {
  const T parsed = number<T>(key, value, text);
  if (parsed <= T(0)) fail(key, value, "must be positive");
  return parsed;
}

std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> pieces;
  for (std::size_t from = 0;;) {
    const std::size_t at = text.find(separator, from);
    pieces.push_back(text.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) return pieces;
    from = at + 1;
  }
}

void set_path(std::filesystem::path& target, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "is empty");
  target = value;
}

bool parse_toggle(std::string_view key, std::string_view value, bool allow_true_false = true) {
  if (value.empty() || value == "on" || value == "1" || (allow_true_false && value == "true")) return true;
  if (value == "off" || value == "0" || (allow_true_false && value == "false")) return false;
  fail(key, value, "on or off");
}

float parse_drop(std::string_view key, std::string_view value, std::string_view text) {
  const float drop = number<float>(key, value, text);
  if (!(drop > 0.f && drop < 1.f)) fail(key, value, "drop must be in (0, 1)");
  return drop;
}

struct ParseState {
  bool has_loras = false;
  bool has_knots = false;
};

std::size_t parse_vram_budget_bytes(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "0" || low == "off" || low == "none") return 0;
  std::size_t unit = 0;
  std::string_view num;
  if (low.ends_with("gib")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("gb")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else if (low.ends_with("mib")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("mb")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else {
    fail(key, value, "wanted auto, <MiB>mb, or <GiB>gb (e.g. 8gb, 12gb, 16gb, 7230mb)");
  }
  if (num.empty()) fail(key, value, "missing numeric amount before unit");
  const double amount = positive<double>(key, value, num);
  const double bytes = amount * double(unit);
  if (!(bytes > 0.0 && bytes <= double(std::size_t(1024) << 30)))
    fail(key, value, "budget out of range (must be <= 1024 GiB)");
  return static_cast<std::size_t>(std::llround(bytes));
}

int parse_nonneg_int(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "off") return 0;
  const int n = number<int>(key, value, value);
  if (n < 0) fail(key, value, "must be 0 or more");
  return n;
}

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) out.push_back(number<float>(key, value, piece));
  if (out.size() < 2) fail(key, value, "needs at least 2 values");
  if (out.front() > 1.f || out.back() < 0.f) fail(key, value, "every knot must be in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i)
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  return out;
}

void apply_sampler(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  const std::string low = ascii_lower(value);
  for (const auto& [name, val] : model::sampler_names) {
    if (low == name) {
      if (val != options.pack.sampler && !state.has_knots) options.pack.knots.clear();
      options.pack.sampler = val;
      options.sampler_name = low;
      options.has_explicit_sampler = true;
      return;
    }
  }
  fail(key, value, "must be one of lcm euler piflow");
}

void apply_pair(Options& options, std::string_view pair, ParseState& state);

void read_preset(Options& options, std::string_view value, ParseState& state) {
  const std::filesystem::path resolved = find_preset(value, os::executable_dir());
  std::ifstream file{resolved.empty() ? std::filesystem::path(value) : resolved};
  if (!file) fail("preset", value, "cannot read the file");
  const bool saved_has_knots = state.has_knots;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    const std::string_view pair = trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    try {
      if (pair.substr(0, pair.find('=')) == "preset") fail("preset", value, "a preset cannot name a preset");
      apply_pair(options, pair, state);
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
    }
  }
  state.has_knots = saved_has_knots;
}

void apply_quant(Options& options, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() || value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type> (parts: dit, attn, attn-dense, attn-sparse, vae-video-enc, vae-video-dec, text)");
  const std::string part = ascii_lower(value.substr(0, eq)), type = ascii_lower(value.substr(eq + 1));

  if (part == "dit") {
    if (type == "bf16") { options.overrides.weights = linear::Format::bf16; options.overrides.linear = linear::Path::base; }
    else if (type == "int8") { options.overrides.weights = linear::Format::int8; options.overrides.linear = linear::Path::base; }
    else if (type == "w4a4") { options.overrides.weights = linear::Format::int4; options.overrides.linear = linear::Path::base; }
    else if (type == "w4a8") { options.overrides.weights = linear::Format::int4; options.overrides.linear = linear::Path::w4a8; }
    else if (type == "nvfp4") { options.overrides.weights = linear::Format::nvfp4; options.overrides.linear = linear::Path::base; }
    else if (type == "nvfp4a8") { options.overrides.weights = linear::Format::nvfp4; options.overrides.linear = linear::Path::w4a8; }
    else fail("quant", value, "dit must be one of bf16 int8 w4a4 w4a8 nvfp4 nvfp4a8");
  } else if (part == "attn") {
    if (type == "fp4") options.overrides.dense = options.overrides.sparse = attn::Path::mma_fp4;
    else if (type == "fp8") options.overrides.dense = options.overrides.sparse = attn::Path::mma_fp8;
    else if (type == "int8") options.overrides.dense = options.overrides.sparse = attn::Path::mma_int8;
    else fail("quant", value, "attn must be one of fp4 fp8 int8");
  } else if (part == "attn-dense") {
    if (type == "f16") options.overrides.dense = attn::Path::mma_int8_f16;
    else if (type == "fp4") options.overrides.dense = attn::Path::mma_fp4;
    else if (type == "fp8") options.overrides.dense = attn::Path::mma_fp8;
    else if (type == "int8") options.overrides.dense = attn::Path::mma_int8;
    else fail("quant", value, "attn-dense must be one of f16 fp4 fp8 int8");
  } else if (part == "attn-sparse") {
    if (type == "int8") options.overrides.sparse = attn::Path::mma_int8;
    else if (type == "fp4") options.overrides.sparse = attn::Path::mma_fp4;
    else if (type == "fp8") options.overrides.sparse = attn::Path::mma_fp8;
    else fail("quant", value, "attn-sparse must be one of fp4 fp8 int8");
  } else if (part == "vae-video-enc") {
    if (type == "int8" || type == "fp16") options.is_vae_encode_int8 = (type == "int8");
    else fail("quant", value, "vae-video-enc must be one of int8 fp16");
  } else if (part == "vae-video-dec") {
    if (type == "int8") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int8;
    } else if (type == "int8:bf16") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int8_bf16;
    } else if (type == "int4") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int4;
    } else {
      fail("quant", value, "vae-video-dec must be one of int8 int8:bf16 int4");
    }
  } else if (part == "text") {
    if (type == "int8") {
      options.text_precision = text_encoder::WeightPrecision::int8;
      if (!options.has_explicit_text_encoder) options.text_encoder = k_text_int8_file;
    } else if (type == "int4") {
      options.text_precision = text_encoder::WeightPrecision::int4;
      if (!options.has_explicit_text_encoder) options.text_encoder = k_text_int8_file;
    } else if (type == "nvfp4") {
      options.text_precision = text_encoder::WeightPrecision::nvfp4;
      if (!options.has_explicit_text_encoder) options.text_encoder = k_text_nvfp4_file;
    } else if (type == "nvfp4a8") {
      options.text_precision = text_encoder::WeightPrecision::nvfp4a8;
      if (!options.has_explicit_text_encoder) options.text_encoder = k_text_nvfp4_file;
    } else {
      fail("quant", value, "text must be one of int8 int4 nvfp4 nvfp4a8");
    }
  } else {
    fail("quant", value, "unknown part '" + part + "' (must be one of dit attn attn-dense attn-sparse vae-video-enc vae-video-dec text)");
  }
}

void apply_ref_tokens(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  auto& co = options.codec_opsd;
  if (mode == "full" || mode == "off") {
    if (parts.size() > 1) fail(key, value, "full takes no parameters");
    co.mode = RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (mode == "codec") {
    if (parts.size() > 2) fail(key, value, "wanted codec[:drop|threshold]");
    co.mode = RefTokensMode::codec, co.is_enabled = true;
    if (parts.size() == 1 || parts[1].empty()) co.video_drop = 0.70f;
    else if (ascii_lower(parts[1]) == "threshold") co.video_drop.reset();
    else co.video_drop = parse_drop(key, value, parts[1]);
  } else if (mode == "pcrg") {
    if (parts.size() > 3) fail(key, value, "wanted pcrg[:drop[:sigma]]");
    co.mode = RefTokensMode::pcrg, co.is_enabled = true, co.video_drop = 0.70f, co.pcrg_sigma = 0.40f;
    if (parts.size() >= 2 && !parts[1].empty()) co.video_drop = parse_drop(key, value, parts[1]);
    if (parts.size() == 3 && !parts[2].empty()) {
      const float sigma = number<float>(key, value, parts[2]);
      if (!(sigma >= 0.f && sigma <= 1.f)) fail(key, value, "sigma must be in [0, 1]");
      co.pcrg_sigma = sigma;
    }
  } else {
    fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  }
}

void apply_lora(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (value == "none" || value == "off") {
    options.loras.clear();
    options.codec_opsd.lora.clear();
    state.has_loras = true;
    return;
  }
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty() || tail.size() > 3) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  const std::string_view path_sv = value.substr(0, base_start + tail[0].size());
  const float strength = (tail.size() > 1 && !tail[1].empty()) ? number<float>(key, value, tail[1]) : 1.f;
  if (tail.size() > 2 && ascii_lower(tail[2]) == "ref") {
    options.codec_opsd.lora = std::filesystem::path(path_sv);
    options.codec_opsd.lora_strength = strength;
    return;
  }
  lora::File file{.path = std::filesystem::path(path_sv), .strength = strength};
  if (tail.size() > 2) file.apply = named(key, value, lora::apply_names, tail[2]);
  if (!state.has_loras) options.loras.clear();
  state.has_loras = true;
  options.loras.push_back(file);
}

bool apply_model_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "preset") { read_preset(options, value, state); return true; }
  if (key == "checkpoint") {
    const std::filesystem::path prev = options.checkpoint;
    set_path(options.checkpoint, key, value);
    if (!prev.empty() && options.checkpoint != prev && !state.has_knots) options.pack.knots.clear();
  } else if (key == "models") set_path(options.models, key, value);
  else if (key == "text-encoder") { set_path(options.text_encoder, key, value); options.has_explicit_text_encoder = true; }
  else if (key == "video-vae") { set_path(options.video_vae, key, value); options.has_explicit_video_vae = true; }
  else if (key == "video-vae-decode") {
    set_path(options.video_vae_decode, key, value);
    if (options.vae_decode_precision == vae::DecodePrecision::int4)
      options.vae_decode_precision = vae::DecodePrecision::int8;
  }
  else if (key == "image-vae") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none" || low == "0" || low == "false") options.image_vae.clear();
    else if (low.empty() || low == "auto") options.image_vae = "auto";
    else set_path(options.image_vae, key, value);
    options.has_explicit_image_vae = true;
  } else if (key == "audio-vae") set_path(options.audio_vae, key, value);
  else if (key == "tokenizer") set_path(options.tokenizer, key, value);
  else if (key == "act-scales") set_path(options.act_scales, key, value);
  else if (key == "hessians") set_path(options.hessians, key, value);
  else if (key == "capture-hessians") set_path(options.capture_hessians, key, value);
  else if (key == "lora") apply_lora(options, key, value, state);
  else if (key == "dwd-adapter") {
    if (value == "off" || value == "none") options.dwd_adapter.clear();
    else set_path(options.dwd_adapter, key, value);
  } else if (key == "format") {
    const std::string low = ascii_lower(value);
    if (low == "int4") options.quantize_format = linear::Format::int4;
    else if (low == "nvfp4") options.quantize_format = linear::Format::nvfp4;
    else fail(key, value, "must be one of int4 nvfp4");
  } else if (key == "hadamard") {
    const std::string low = ascii_lower(value);
    if (low.empty() || low == "16" || low == "on" || low == "1" || low == "true") options.is_nvfp4_hadamard = true;
    else if (low == "none" || low == "off" || low == "0" || low == "false") options.is_nvfp4_hadamard = false;
    else fail(key, value, "must be one of 16 none on off");
  } else return false;
  return true;
}

bool apply_memory_option(Options& options, std::string_view key, std::string_view value) {
  if (key == "device") {
    options.device = number<int>(key, value, value);
    if (options.device < 0) fail(key, value, "must be 0 or more");
  } else if (key == "encode-cache") {
    options.is_cache = parse_toggle(key, value, false);
  } else if (key == "preload-codecs") {
    options.is_preload_codecs = parse_toggle(key, value);
    options.has_explicit_preload_codecs = true;
  } else if (key == "vram-budget") {
    options.vram_budget = parse_vram_budget_bytes(key, value);
    options.has_explicit_vram_budget = true;
  } else if (key == "window-frames") {
    options.window_frames = parse_nonneg_int(key, value);
  } else if (key == "window-overlap") {
    options.window_overlap = parse_nonneg_int(key, value);
  } else if (key == "window-rope") {
    const std::string mode = ascii_lower(value);
    if (mode == "local") options.is_window_rope_global = false;
    else if (mode == "global") options.is_window_rope_global = true;
    else fail(key, value, "wanted local or global");
  } else if (key == "window-blend") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") options.window_blend = WindowBlend::auto_;
    else if (mode == "average") options.window_blend = WindowBlend::average;
    else if (mode == "pin") options.window_blend = WindowBlend::pin;
    else fail(key, value, "wanted auto, average, or pin");
  } else if (key == "preview") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") options.preview = PreviewMode::auto_;
    else if (mode.empty() || mode == "on" || mode == "1" || mode == "true") options.preview = PreviewMode::on;
    else if (mode == "off" || mode == "0" || mode == "false") options.preview = PreviewMode::off;
    else fail(key, value, "wanted auto, on, or off");
  } else if (key == "residency") {
    options.overrides.residency = named(key, value, gpu::residency_names);
  } else return false;
  return true;
}

bool apply_sampling_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "cfg") {
    const float cfg = number<float>(key, value, value);
    if (cfg < 0.f) fail(key, value, "must be 0 or more");
    options.cfg_scale = cfg, options.has_explicit_cfg = true;
  } else if (key == "prompt-neg") {
    options.prompt_neg = std::string(value);
  } else if (key == "audio") {
    const std::string mode = ascii_lower(value);
    if (mode == "forced") options.pack.audio_mode = AudioMode::forced;
    else if (mode == "generate") options.pack.audio_mode = AudioMode::generate;
    else if (mode == "none") options.pack.audio_mode = AudioMode::none;
    else fail(key, value, "wanted forced, generate, or none");
    options.has_explicit_audio_mode = true;
  } else if (key == "quant") apply_quant(options, value);
  else if (key == "sampler") apply_sampler(options, key, value, state);
  else if (key == "steps") {
    options.steps = number<int>(key, value, value);
    if (options.steps < 1) fail(key, value, "must be 1 or more");
    options.pack.knots.clear(), state.has_knots = false, options.has_explicit_knots = true;
  } else if (key == "knots") {
    options.pack.knots = parse_knots(key, value);
    options.steps = 0, state.has_knots = true, options.has_explicit_knots = true;
  } else if (key == "shift") {
    const std::vector<std::string_view> parts = split(value, '/');
    if (parts.size() != 2) fail(key, value, "wanted video/audio");
    const float sv = positive(key, value, parts[0]), sa = positive(key, value, parts[1]);
    if ((sv != options.pack.shift_video || sa != options.pack.shift_audio) && !state.has_knots)
      options.pack.knots.clear();
    options.pack.shift_video = sv, options.pack.shift_audio = sa;
  } else if (key == "megapixels") { options.pack.megapixels = positive<double>(key, value, value); options.has_explicit_megapixels = true; }
  else if (key == "guide-megapixels") {
    options.pack.guide_megapixels = positive<double>(key, value, value);
    options.pack.has_explicit_guide_megapixels = true;
  }
  else if (key == "sheet-megapixels") options.pack.sheet_megapixels = positive<double>(key, value, value);
  else if (key == "ref-tokens") apply_ref_tokens(options, key, value);
  else if (key == "ref-mask") {
    if (value == "off" || value == "none") options.codec_opsd.ref_mask.clear();
    else set_path(options.codec_opsd.ref_mask, key, value);
  } else if (key == "first-frame") {
    if (value == "off" || value == "none") options.first_frame.clear();
    else set_path(options.first_frame, key, value);
  } else if (key == "last-frame") {
    if (value == "off" || value == "none") options.last_frame.clear();
    else set_path(options.last_frame, key, value);
  } else if (key == "ref-vlm-drop") {
    options.codec_opsd.is_vlm_drop = parse_toggle(key, value);
  } else if (key == "remake") {
    options.pack.is_remake = parse_toggle(key, value);
  } else if (key == "pins") {
    options.pack.pins.clear();
    std::string low = ascii_lower(trim(value));
    if (!low.empty() && low != "none" && low != "off") {
      std::replace(low.begin(), low.end(), ',', ' ');
      for (const std::string_view tok : split(low, ' ')) {
        const std::string_view t = trim(tok);
        if (t.empty()) continue;
        const int p = number<int>(key, value, t);
        if (p < 0) fail(key, value, "pin frame indices must be 0 or more");
        options.pack.pins.push_back(p);
      }
    }
  } else if (key == "keyframe-until") {
    const float ku = number<float>(key, value, value);
    if (!(ku >= 0.f && ku <= 1.f)) fail(key, value, "must be in [0, 1]");
    options.pack.keyframe_until = ku;
  } else return false;
  return true;
}

void apply(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  std::string norm(key);
  std::replace(norm.begin(), norm.end(), '_', '-');
  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") options = Options{}, state = {};
    else fail(norm, value, "on");
    return;
  }
  if (apply_model_option(options, norm, value, state) ||
      apply_memory_option(options, norm, value) ||
      apply_sampling_option(options, norm, value, state) ||
      plan::set(options.attention, norm, value, model::block_count))
    return;
  throw std::runtime_error("unknown option '" + norm + "'");
}

void apply_pair(Options& options, std::string_view pair, ParseState& state) {
  const std::size_t equals = pair.find('=');
  apply(options, pair.substr(0, equals), equals == std::string_view::npos ? "" : pair.substr(equals + 1), state);
}

}

std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  std::error_code ec;
  const fs::path literal(name);
  if (fs::is_regular_file(literal, ec)) return fs::weakly_canonical(literal, ec);
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) return {};
  const std::string file = name.ends_with(".txt") ? std::string(name) : std::string(name) + ".txt";
  std::vector<fs::path> candidates;
  if (!exe_dir.empty()) {
    for (const char* rel : {"../presets", "presets", "../../presets", "../../native/presets"})
      candidates.push_back(exe_dir / rel / file);
  }
  candidates.push_back(fs::path("native/presets") / file);
  candidates.push_back(fs::path("presets") / file);
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "../presets" / file);
#endif
  for (const fs::path& p : candidates) {
    if (fs::is_regular_file(p, ec)) return fs::weakly_canonical(p, ec);
  }
  return {};
}

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir) {
  return find_preset("default.txt", exe_dir);
}

std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir, bool prefer_nvfp4) {
  namespace fs = std::filesystem;
  if (models_dir.empty()) return {};
  const fs::path dir = models_dir / "diffusion_models";
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return {};
  std::vector<fs::path> nvfp4, w4a4, others;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    std::error_code f_ec;
    if (!fs::is_regular_file(entry.path(), f_ec)) continue;
    const std::string name = ascii_lower(entry.path().filename().string());
    if (!name.ends_with(".safetensors")) continue;
    if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
    if (name.find("nvfp4") != std::string::npos) {
      if (prefer_nvfp4) nvfp4.push_back(entry.path());
    } else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) {
      w4a4.push_back(entry.path());
    } else {
      others.push_back(entry.path());
    }
  }
  std::sort(nvfp4.begin(), nvfp4.end());
  std::sort(w4a4.begin(), w4a4.end());
  std::sort(others.begin(), others.end());
  if (!nvfp4.empty()) return nvfp4.front();
  if (!w4a4.empty()) return w4a4.front();
  if (!others.empty()) return others.front();
  return {};
}

std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir) {
  namespace fs = std::filesystem;
  if (models_dir.empty()) return {};
  const fs::path dir = models_dir / "vae";
  std::error_code ec;
  for (const std::string_view name : {k_ostris_image_vae_file, k_minimax_image_vae_file}) {
    const fs::path cand = dir / name;
    if (fs::is_regular_file(cand, ec)) return cand;
  }
  return {};
}

void apply_env_defaults(Options& options) {
  options.models = parse::resolve_models_dir(options.models);
  if (!options.has_explicit_vram_budget) options.vram_budget = parse::default_vram_budget_bytes();
  if (!options.has_explicit_preload_codecs) options.is_preload_codecs = parse::default_preload_codecs();
}

Options parse(std::span<const std::string_view> pairs, Options options) {
  ParseState state;
  for (const std::string_view pair : pairs) apply_pair(options, pair, state);
  return options;
}

void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio) {
  if (!has_audio && !options.has_explicit_audio_mode) options.pack.audio_mode = AudioMode::none;
  if (pdd_steps <= 1) return;
  if (!options.has_explicit_knots && options.steps == 0 && !pdd_sigmas.empty()) {
    options.pack.knots.assign(pdd_sigmas.begin(), pdd_sigmas.end());
    if (!options.has_explicit_sampler) {
      options.pack.sampler = model::Sampler::euler;
      options.sampler_name = "euler";
    }
  }
  if (!options.has_explicit_cfg) options.cfg_scale = 1.0f;
  if (!options.has_explicit_audio_mode) options.pack.audio_mode = AudioMode::none;
  if (!options.has_explicit_image_vae && (options.image_vae.empty() || options.image_vae == "auto")) {
    options.image_vae = find_default_image_vae(options.models);
  }
  options.pack.is_image_model = !has_audio;
  if (!has_audio && !options.has_explicit_megapixels) options.pack.megapixels = 16.0;
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options) {
  if (options.vae_decode_precision == vae::DecodePrecision::int4 &&
      !gpu::supported(linear::Format::int4, linear::Path::base, facts)) {
    throw std::runtime_error("vae-video-dec=int4 is unsupported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             " (s4x4 MMA removed on sm_90+); use --quant vae-video-dec=int8");
  }
  if (text_encoder::is_nvfp4_precision(options.text_precision) &&
      !gpu::supported(linear::Format::nvfp4, linear::Path::base, facts)) {
    throw std::runtime_error("text=nvfp4 requires Blackwell (sm_120+); got compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             "; use --quant text=int8 or --quant text=int4");
  }
  gpu::Overrides overrides = options.overrides;
  if (!overrides.weights) {
    std::error_code ec;
    if (!options.checkpoint.empty() && std::filesystem::is_regular_file(options.checkpoint, ec) && !ec) {
      const Safetensors st(options.checkpoint);
      if (model::is_self_contained_nvfp4(st)) {
        overrides.weights = linear::Format::nvfp4;
        if (!overrides.linear) overrides.linear = linear::Path::base;
      } else if (model::is_self_contained_w4a4(st)) {
        overrides.weights = linear::Format::int4;
      }
    }
  }
  return gpu::pick(facts, overrides);
}

}
