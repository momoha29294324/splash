// GPU time of HybridText's projections alone: effective GB/s by format and rows.
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/HybridText.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace splash; using namespace splash::ops;
int main(int argc, char **argv) {
  metal::MetalBackend b(argv[1]); HybridText t(b, 32, 4096);
  auto buf = [&](uint64_t n) { auto x = b.allocateBuffer(n, metal::BufferStorage::Shared, "bench"); std::mt19937_64 r(7); auto *p = static_cast<uint64_t *>(x.contents()); for (uint64_t i = 0; i < n / 8; ++i) p[i] = r() & 0x3F3F3F3F3F3F3F3Full; return x; };
  const auto x = buf(64 * 12288 * 2), y = buf(8ull * 262144 * 4);
  struct Shape { const char *name; uint32_t out, in; bool f32; uint32_t copies; };
  for (const Shape s : {Shape{"in_proj 18528x3072", 18528, 3072, false, 8}, {"ffn_up 4096x3072", 4096, 3072, false, 24}, {"ffn_down 3072x4096", 3072, 4096, false, 24}, {"sortie 262144x3072", 262144, 3072, true, 1}})
    for (const char *f : {"q4k", "q5k", "q8", "bf16"}) {
      if (s.f32 && f[0] == 'b') continue;
      std::vector<TextMatrix> ms; double gb = 0;
      for (uint32_t c = 0; c < s.copies; ++c) {
        TextMatrix m{{}, s.out, s.in};
        if (!std::strcmp(f, "q4k") || !std::strcmp(f, "q5k")) { m.trunkFormat = f; m.values = buf(m.trunkRowBytes() * s.out); gb += m.values.sizeBytes() / 1e9; }
        else if (f[0] == 'q') { m.values = buf(uint64_t{s.out} * s.in); m.scales = buf(uint64_t{s.out} * s.in / 16); gb += (m.values.sizeBytes() + m.scales.sizeBytes()) / 1e9; }
        else { m.values = buf(uint64_t{s.out} * s.in * 2); gb += m.values.sizeBytes() / 1e9; }
        ms.push_back(m);
      }
      std::printf("%-20s %-4s %.2f Go :", s.name, f, gb);
      for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 8u}) {
        double best = 1e9;
        for (int k = 0; k < 6; ++k) { metal::CommandGraph g; for (auto &m : ms) t.project(g, m, x, y, rows, s.f32); best = std::min(best, b.submitCommandAsync(g.command()).wait().gpuSeconds); }
        std::printf("  r%u %5.2f ms %3.0f Go/s", rows, best * 1e3, gb / best);
      }
      std::printf("\n");
    }
}
