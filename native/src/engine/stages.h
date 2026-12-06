#pragma once

#include "core/arena.h"
#include "engine/codecopsd.h"
#include "h3/engine.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::engine {

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
  int guide_blocks = 0;
};
struct Sheet {
  std::vector<float> latent;
  int h = 0, w = 0;
  std::vector<std::uint8_t> keep;
};
struct Guide {
  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;
  std::vector<std::uint8_t> cache;
};
struct GazeSet {
  std::vector<Gaze> sheets;
  Gaze guide;
};
struct Sound {
  std::vector<float> reference;
  std::vector<float> target;
  int reference_t = 0, target_t = 0;
};
struct Keyframe {
  int frame_index = 0;
  std::vector<float> latent;
  int t = 1, h = 0, w = 0;
};
struct KeyframeInputs {
  h3_picture first{};
  h3_picture last{};
  std::vector<h3_picture> pinned;

  bool has_first() const { return first.rgb != nullptr || first.width > 0 || first.height > 0; }
  bool has_last() const { return last.rgb != nullptr || last.width > 0 || last.height > 0; }
  bool has_pinned() const { return !pinned.empty(); }
  bool empty() const { return !has_first() && !has_last() && !has_pinned(); }
};
struct Encoded {
  Prompt prompt;
  Prompt prompt_neg;
  Sheet sheet;
  std::vector<Sheet> sheets;
  Guide guide;
  Sound sound;
  std::vector<Keyframe> keyframes;
};

enum class AudioMode : std::uint8_t { forced, generate, none };

struct PackSettings {
  model::Sampler sampler = model::Sampler::lcm;
  std::vector<float> knots;
  float shift_video = model::shift_video, shift_audio = model::shift_audio;
  double megapixels = 0.92;
  double guide_megapixels = 0.23;
  bool has_explicit_guide_megapixels = false;
  std::optional<double> sheet_megapixels;
  float visual_aug = 0.999f, audio_aug = 1.f;
  AudioMode audio_mode = AudioMode::forced;
  bool is_image_model = false;
  bool is_remake = false;
  std::vector<int> pins;
  float keyframe_until = 0.f;
};

struct SheetGeometry {
  int width = 0, height = 0;
  int vision_width = 0, vision_height = 0;
};

struct Geometry {
  int width = 0, height = 0, frames = 0;
  int video_t = 0, audio_t = 0;
  int guide_frames = 0, guide_width = 0, guide_height = 0;
  int guide_feed_width = 0, guide_feed_height = 0;
  int sheet_width = 0, sheet_height = 0;
  std::vector<SheetGeometry> sheets;
  bool has_first_frame = false;
  bool has_last_frame = false;
  bool is_remake = false;
  std::vector<int> pins;
  int sound_cut = 0, sound_samples = 0;
  int reference_t = 0, reference_offset = 0;

  bool has_keyframes() const { return has_first_frame || has_last_frame || !pins.empty(); }
};

std::vector<h3_picture> input_sheets(const h3_inputs& inputs);

Geometry geometry(const h3_inputs& inputs, const PackSettings& settings, const KeyframeInputs* keyframes = nullptr);

std::pair<int, int> size_short_edge(int width, int height, int low, int high);

int latent_frames(int frames);

int round_up_frames(int frames);

inline std::string_view trim(std::string_view text) {
  constexpr std::string_view k_blanks = " \t\r\n";
  const std::size_t first = text.find_first_not_of(k_blanks);
  return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(k_blanks) - first + 1);
}

void check_file(const std::filesystem::path& file, const char* what);

struct Decoded {
  std::vector<std::uint8_t> frames;
  int frame_count = 0, width = 0, height = 0;
  std::vector<float> audio;
  int audio_rate = 0;
  std::string vae_label;
};

struct CodecPaths {
  std::filesystem::path text_encoder;
  std::filesystem::path video_vae;
  std::filesystem::path video_vae_decode;
  std::filesystem::path image_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer;
  std::filesystem::path models;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  std::optional<std::size_t> vram_budget;
  std::optional<bool> is_preload_codecs;
};

enum class Stage : std::uint8_t { video_dec, image_dec, audio_dec };

class Codecs {
 public:
  class PrefetchGuard {
   public:
    PrefetchGuard() = default;
    explicit PrefetchGuard(const Codecs* codecs) noexcept : codecs_(codecs) {}
    ~PrefetchGuard() noexcept { cancel(); }
    PrefetchGuard(const PrefetchGuard&) = delete;
    PrefetchGuard& operator=(const PrefetchGuard&) = delete;
    PrefetchGuard(PrefetchGuard&& other) noexcept : codecs_(std::exchange(other.codecs_, nullptr)) {}
    PrefetchGuard& operator=(PrefetchGuard&& other) noexcept {
      if (this != &other) {
        cancel();
        codecs_ = std::exchange(other.codecs_, nullptr);
      }
      return *this;
    }

   private:
    void cancel() noexcept;
    const Codecs* codecs_ = nullptr;
  };

  explicit Codecs(const CodecPaths& paths);
  ~Codecs();
  Codecs(const Codecs&) = delete;
  Codecs& operator=(const Codecs&) = delete;

  void configure(std::size_t vram_budget, bool is_preload_codecs);
  void check_required(bool need_video_enc, bool need_video_dec, bool need_image_dec, bool need_audio) const;

  GazeSet gaze(const h3_inputs& inputs, const Geometry& geometry, const CodecOpsdSettings& settings) const;

  void start_prep(const h3_inputs& inputs, const Geometry& geometry, bool need_guide, bool need_sound);
  void clear_prep();
  void finish_encode();
  void finish_decode();
  Prompt encode_prompt(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream,
                       bool use_prefix_cache = true, const GazeSet* gazes = nullptr, bool capture_saliency = false,
                       std::string_view picture_label = "<Picture %d>: ",
                       const KeyframeInputs* keyframes = nullptr);
  std::vector<Sheet> encode_sheets(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::vector<Keyframe> encode_keyframes(const KeyframeInputs& keyframes, const Geometry& geometry, Arena& arena,
                                         cudaStream_t stream);
  Guide encode_guide(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Sound encode_sound(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);

  std::size_t encode_scratch_bytes(const Geometry& geometry, bool need_prompt, bool need_sheet, bool need_guide,
                                   bool need_sound, bool need_keyframes = false) const;
  [[nodiscard]] PrefetchGuard prefetch(std::span<const Stage> stages, int threads = 4) const;
  std::size_t decode_scratch_bytes(int t, int h, int w, int audio_t = 0, AudioMode audio_mode = AudioMode::forced) const;
  Decoded decode(const model::Result& result, const model::Request& request, const h3_inputs& inputs,
                 const Geometry& geometry, Arena& arena, cudaStream_t stream,
                 AudioMode audio_mode = AudioMode::forced) const;

 private:
  friend class PrefetchGuard;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

model::Request pack(const Encoded& encoded, const h3_inputs& inputs, const PackSettings& settings);

std::vector<float> piflow_sigmas(int steps, float shift_video, float max_raw_t = 1.f,
                                 float final_step_size_scale = 0.5f, float min_raw_t = 0.f);

}
