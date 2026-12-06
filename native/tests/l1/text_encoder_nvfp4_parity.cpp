#include "check.h"
#include "core/check.h"
#include "models/qwen3vl/qwen3vl.h"
#include "test_gpu_utils.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace te = h3::text_encoder;
namespace fs = std::filesystem;

struct CosineStats {
  double global_cos = 0.0;
  double min_row_cos = 1.0;
  double median_row_cos = 0.0;
  double rel_l2 = 0.0;
};

CosineStats compare_states(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  check::require(a.size() == b.size() && (a.size() % te::hidden) == 0, "hidden state shape mismatch");
  const std::size_t rows = a.size() / te::hidden;
  double g_dot = 0.0, g_na = 0.0, g_nb = 0.0, g_err = 0.0;
  std::vector<double> rcos;
  rcos.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int c = 0; c < te::hidden; ++c) {
      const double x = float(a[r * te::hidden + c]);
      const double y = float(b[r * te::hidden + c]);
      dot += x * y;
      na += x * x;
      nb += y * y;
      g_err += (x - y) * (x - y);
    }
    g_dot += dot;
    g_na += na;
    g_nb += nb;
    rcos.push_back(dot / std::sqrt(std::max(na * nb, 1e-30)));
  }
  std::sort(rcos.begin(), rcos.end());
  return {
      .global_cos = g_dot / std::sqrt(std::max(g_na * g_nb, 1e-30)),
      .min_row_cos = rcos.empty() ? 1.0 : rcos.front(),
      .median_row_cos = rcos.empty() ? 1.0 : rcos[rcos.size() / 2],
      .rel_l2 = std::sqrt(g_err / std::max(g_nb, 1e-30)),
  };
}

fs::path env_path(const char* name, const fs::path& fallback) {
  if (const char* v = std::getenv(name); v && *v) return fs::path(v);
  return fallback;
}

}

int main() {
  const fs::path models_root =
      env_path("TELA_MODELS", fs::path("/media/zuppif/Cancro/ComfyUI/models"));
  const fs::path int8_path =
      env_path("H3_TE_INT8", models_root / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
  const fs::path nvfp4_path =
      env_path("H3_TE_NVFP4", models_root / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4.safetensors");
  const fs::path tok_dir = env_path("H3_TE_TOKENIZER", check::repo("native/assets/qwen2-tokenizer"));

  if (!fs::is_regular_file(int8_path) || !fs::is_regular_file(nvfp4_path)) {
    std::printf("SKIP: missing INT8 (%s) or NVFP4 (%s) Qwen3-VL checkpoint\n", int8_path.c_str(), nvfp4_path.c_str());
    return 77;
  }

  return test_gpu::run("text_encoder_nvfp4_parity", [&] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const std::vector<te::Clip> clips = {
        {.prompt = "A cinematic wide shot of a misty cyberpunk alleyway at night, neon reflections rippling across wet cobblestone streets as a lone courier walks past glowing ramen stalls, warm steam rising into the rain.",
         .has_soundtrack = true},
        {.prompt = "Close-up studio portrait of an elderly clockmaker adjusting tiny brass gears with jeweler tweezers under warm tungsten lamplight, shallow depth of field, crisp mechanical ticking audio.",
         .has_soundtrack = true},
        {.prompt = "An aerial drone shot gliding over sunlit alpine glaciers and turquoise glacial lakes at dawn, subtle wind gusts and distant ice creaking.",
         .has_soundtrack = false},
    };

    const double int8_gb = double(fs::file_size(int8_path)) / 1e9;
    const double nvfp4_gb = double(fs::file_size(nvfp4_path)) / 1e9;
    std::printf("Checkpoints: INT8=%.2f GB | NVFP4=%.2f GB (%.1f%% reduction)\n",
                int8_gb, nvfp4_gb, 100.0 * (1.0 - nvfp4_gb / int8_gb));
    check::require(nvfp4_gb <= 18.0, "NVFP4 checkpoint exceeds 18 GB target");

    std::vector<te::Prompt> oracle_prompts;
    {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_i8 = te::open(int8_path, tok_dir, te::WeightPrecision::int8);
      const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("INT8 load: %.2f s\n", load_s);
      for (const te::Clip& clip : clips) {
        auto batch = te::encode(*enc_i8, std::span<const te::Picture>{}, std::span(&clip, 1), std::nullopt, stream, false);
        oracle_prompts.push_back(std::move(batch.prompts[0]));
      }
    }

    struct Mode {
      const char* name;
      linear::Path proj;
      linear::Path down;
    };
    const Mode modes[3] = {
        {"w4a4_all", linear::Path::base, linear::Path::base},
        {"w4a4_down_w4a8", linear::Path::base, linear::Path::w4a8},
        {"w4a8_all", linear::Path::w4a8, linear::Path::w4a8},
    };

    double best_min_cos = 0.0;
    for (const Mode& m : modes) {
      const auto t0 = std::chrono::steady_clock::now();
      auto enc_fp4 = te::detail::open_nvfp4_emulated(nvfp4_path, tok_dir, m.proj, m.down);
      const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double mode_min_cos = 1.0;
      double mode_mean_cos = 0.0;
      for (std::size_t i = 0; i < clips.size(); ++i) {
        const auto te0 = std::chrono::steady_clock::now();
        auto batch = te::encode(*enc_fp4, std::span<const te::Picture>{}, std::span(&clips[i], 1), std::nullopt, stream, false);
        const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        const CosineStats st = compare_states(batch.prompts[0].states, oracle_prompts[i].states);
        mode_min_cos = std::min(mode_min_cos, st.global_cos);
        mode_mean_cos += st.global_cos / double(clips.size());
        std::printf("  mode=%-14s prompt=%zu rows=%zu global_cos=%.6f med_row_cos=%.6f min_row_cos=%.6f rel_l2=%.4f load_s=%.2f enc_s=%.2f\n",
                    m.name, i, batch.prompts[0].tags.size(), st.global_cos, st.median_row_cos, st.min_row_cos,
                    st.rel_l2, load_s, enc_s);
      }
      std::printf("SUMMARY mode=%-14s mean_cos=%.6f min_cos=%.6f load_s=%.2f\n", m.name, mode_mean_cos, mode_min_cos, load_s);
      best_min_cos = std::max(best_min_cos, mode_min_cos);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    check::require(best_min_cos >= 0.998, "NVFP4 Qwen3-VL 32B hidden-state cosine below 0.998 pass bar");
  });
}
