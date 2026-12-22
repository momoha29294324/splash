// GPU time of one decode pass by kernel: nano_profile METALLIB TARGET_DIR EXPERT_GIB TOKENS ROWS
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/NemoChonk.hpp"
#include <cstdio>
#include <fstream>
#include <map>
#include <vector>
using namespace splash; using splash::model::NemoChonk;
int main(int argc, char **argv) {
  metal::MetalBackend b(argv[1]); std::ifstream in(argv[4], std::ios::binary); std::vector<uint32_t> ids; for (uint32_t t; in.read(reinterpret_cast<char *>(&t), 4);) ids.push_back(t);
  static_cast<void>(NemoChonk::trunkIsQ8(argv[2])); const uint64_t x = uint64_t(std::atof(argv[3]) * double(1ull << 30)); const uint32_t R = uint32_t(std::atoi(argv[5]));
  NemoChonk m(b, argv[2], 4096, 512, 0, 1, true, {x, x}); m.reset(false, 0); std::vector<uint32_t> pages(128); for (uint32_t i = 0; i < 128; ++i) pages[i] = i;
  auto step = [&](size_t at, uint32_t w, bool prompt) { NemoChonk::DraftOptions o{}; o.allowMask = TEXT_ALLOW_ALL; o.invTemperature = 1.25f; o.gpuFilterLogits = true; o.filterCutoffOffset = -4.0f; NemoChonk::LaneSubmit s{0, std::span<const uint32_t>(ids).subspan(at, w), true, pages, 0u, o, prompt ? 0u : w - 1u};
    const auto t = m.submitBatch({&s, 1}, {}, prompt ? NemoChonk::Phase::Prefill : NemoChonk::Phase::Decode).wait(); if (prompt || w == 1) m.finishStep(0); else m.commit(w - 1); return t; };
  size_t at = 0; step(0, 400, true); at = 400; double wall = 0, gpu = 0; for (int i = 0; i < 60; ++i, at += R) { const auto t = step(at, R, false); if (i >= 20) wall += t.wallSeconds, gpu += t.gpuSeconds; }
  metal::BackendInstrumentation::setDispatchProfiling(b, true); const int N = 6; for (int i = 0; i < N; ++i, at += R) step(at, R, false);
  std::map<std::string, std::pair<int, double>> by; double sum = 0; for (const auto &d : metal::BackendInstrumentation::takeDispatchProfile(b)) { auto &e = by[d.pipelineName]; ++e.first; e.second += d.gpuSeconds; sum += d.gpuSeconds; }
  std::printf("%u ligne(s) : passe réelle %.1f ms (GPU %.1f), somme des dispatches %.1f ms\n", R, wall / 40 * 1e3, gpu / 40 * 1e3, sum / N * 1e3);
  std::vector<std::pair<double, std::string>> v; for (auto &[k, e] : by) v.push_back({e.second / N * 1e3, k + "  x" + std::to_string(e.first / N)}); std::sort(v.rbegin(), v.rend()); for (size_t i = 0; i < v.size() && i < 26; ++i) std::printf("  %6.2f ms  %s\n", v[i].first, v[i].second.c_str());
}
