// GPU time of one decode pass by kernel: nano_profile METALLIB TARGET_DIR EXPERT_GIB TOKENS ROWS
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/NemoChonk.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <vector>
using namespace splash; using splash::model::NemoChonk;
int main(int argc, char **argv) {
  metal::MetalBackend b(argv[1]); std::ifstream in(argv[4], std::ios::binary); std::vector<uint32_t> ids; for (uint32_t t; in.read(reinterpret_cast<char *>(&t), 4);) ids.push_back(t);
  static_cast<void>(NemoChonk::trunkIsQ8(argv[2])); const uint64_t x = uint64_t(std::atof(argv[3]) * double(1ull << 30)); const uint32_t R = uint32_t(std::atoi(argv[5]));
  const char *draft = std::getenv("DRAFT"); const uint32_t P = draft ? 3u : 0u;
  const size_t fill = std::getenv("FILL") ? size_t(std::atoi(std::getenv("FILL"))) : 400u; const uint32_t ctx = fill > 3000 ? 131072u : 4096u;
  NemoChonk m(b, argv[2], ctx, fill > 3000 ? 4096u : 512u, 0, 1, true, {x, x}, draft ? std::optional<std::filesystem::path>(draft) : std::nullopt); m.reset(false, 0); std::vector<uint32_t> pages(ctx / 32u); for (uint32_t i = 0; i < pages.size(); ++i) pages[i] = i;
  auto step = [&](size_t at, uint32_t w, bool prompt) { NemoChonk::DraftOptions o{}; o.allowMask = TEXT_ALLOW_ALL; o.invTemperature = 1.25f; o.gpuFilterLogits = true; o.filterCutoffOffset = -4.0f; static const std::function<uint32_t(std::span<const model::NemoDraftRow>)> none = [](auto) { return 0u; }; const uint32_t props = prompt || w > 1 ? 0u : P; if (props) o.keepRows = &none, o.seed = 7;
    NemoChonk::LaneSubmit s{0, std::span<const uint32_t>(ids).subspan(at, w), true, pages, props, o, prompt ? 0u : w - 1u};
    const auto t = m.submitBatch({&s, 1}, {}, prompt ? NemoChonk::Phase::Prefill : NemoChonk::Phase::Decode).wait(); if (prompt || w == 1) m.finishStep(0); else m.commit(w - 1); return t; };
  size_t at = 0; while (at < fill) { const uint32_t w = uint32_t(std::min<size_t>(fill - at, fill > 3000 ? 4096 : 512)); step(at, w, true); at += w; } double wall = 0, gpu = 0; for (int i = 0; i < 60; ++i, at += R) { const auto t = step(at, R, false); if (i >= 20) wall += t.wallSeconds, gpu += t.gpuSeconds; }
  // Share of exact zeros after the squared ReLU: shared and dense FFNs, then the routed experts.
  if (argc > 6) for (const char *pipe : {"text_project_q5k_relu2_r1", "latent_expand_streamed"}) {
    metal::BackendInstrumentation::snapshotEvery(b, pipe, 0); std::map<size_t, std::pair<double, double>> z; std::vector<double> per;
    for (int i = 0; i < 8; ++i, ++at) { step(at, 1, false); for (const auto &d : metal::BackendInstrumentation::takeSnapshots(b)) { const auto *v = reinterpret_cast<const uint16_t *>(d.buffer.data()); size_t n = d.buffer.size() / 2, used = pipe[0] == 't' ? *reinterpret_cast<const uint32_t *>(d.parameters.data() + 4) : 10 * 4096; n = std::min(n, used); size_t c = 0; for (size_t k = 0; k < n; ++k) c += !(v[k] & 0x7FFF); z[n].first += c; z[n].second += n; for (size_t u : {8u, 32u}) { size_t dead = 0; for (size_t k = 0; k + u <= n; k += u) { bool any = false; for (size_t q = 0; q < u; ++q) any |= (v[k + q] & 0x7FFF) != 0; dead += !any; } z[n + u].first += dead; z[n + u].second += n / u; } per.push_back(100.0 * c / n); } }
    metal::BackendInstrumentation::snapshotEvery(b, "", 0); for (auto &[n, e] : z) std::printf("%s taille %zu : %.1f %% de zéros\n", pipe, n, 100 * e.first / e.second); std::sort(per.begin(), per.end()); if (!per.empty()) std::printf("  par couche : min %.0f, médiane %.0f, max %.0f\n", per.front(), per[per.size() / 2], per.back()); }
  metal::BackendInstrumentation::setDispatchProfiling(b, true); const int N = 6; const uint32_t before = std::getenv("BEFORE") ? uint32_t(std::atoi(std::getenv("BEFORE"))) : 0u; for (int i = 0; i < N; ++i, at += R) { if (before) { metal::BackendInstrumentation::setDispatchProfiling(b, false); step(at, before, false); at += before; metal::BackendInstrumentation::setDispatchProfiling(b, true); } step(at, R, false); }
  std::map<std::string, std::pair<int, double>> by; double sum = 0; for (const auto &d : metal::BackendInstrumentation::takeDispatchProfile(b)) { auto &e = by[d.pipelineName]; ++e.first; e.second += d.gpuSeconds; sum += d.gpuSeconds; }
  std::printf("%u ligne(s) : passe réelle %.1f ms (GPU %.1f), somme des dispatches %.1f ms\n", R, wall / 40 * 1e3, gpu / 40 * 1e3, sum / N * 1e3);
  std::vector<std::pair<double, std::string>> v; for (auto &[k, e] : by) v.push_back({e.second / N * 1e3, k + "  x" + std::to_string(e.first / N)}); std::sort(v.rbegin(), v.rend()); for (size_t i = 0; i < v.size() && i < 26; ++i) std::printf("  %6.2f ms  %s\n", v[i].first, v[i].second.c_str());
}
