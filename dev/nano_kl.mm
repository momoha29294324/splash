// Teacher-forced logits of a NemoChonk target: nano_kl METALLIB TARGET_DIR EXPERT_GIB TOKENS(int32) OUT(f16) [ctx]
#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"
#include "metal/abi/LatentExperts.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
using namespace splash; using splash::model::NemoChonk;
int main(int argc, char **argv) {
  if (argc < 6) return 1;
  metal::MetalBackend backend(argv[1]);
  std::ifstream in(argv[4], std::ios::binary); std::vector<uint32_t> ids; for (uint32_t t; in.read(reinterpret_cast<char *>(&t), 4);) ids.push_back(t);
  static_cast<void>(NemoChonk::trunkIsQ8(argv[2]));
  const uint64_t expert = uint64_t(std::atof(argv[3]) * double(1ull << 30));
  const uint32_t ctx = (uint32_t(ids.size()) + 63u) / 32u * 32u;
  // NANO_PREFILL=n reads the first n tokens as one prompt chunk, whose kernels
  // are not those of the eight-row steps after it.
  const char *env = std::getenv("NANO_PREFILL");
  const size_t prompt = env ? size_t(std::atoi(env)) : 1u;
  NemoChonk m(backend, argv[2], ctx, uint32_t(std::max<size_t>(32u, prompt)), 0, 1, true, {expert, expert});
  m.reset(false, 0);
  std::vector<uint32_t> pages(ctx / 32u); for (uint32_t i = 0; i < pages.size(); ++i) pages[i] = i;
  std::ofstream out(argv[5], std::ios::binary); std::vector<__fp16> row(NemoChonk::vocabulary);
  const auto t0 = std::chrono::steady_clock::now(); size_t n = 0, bad = 0;
  for (size_t at = 0, w = prompt; at + w <= ids.size(); at += w, w = 8) {
    const bool first = at == 0;
    NemoChonk::LaneSubmit s{0, std::span<const uint32_t>(ids).subspan(at, w), true, pages, 0u, {}, first ? 0u : uint32_t(w - 1)};
    static_cast<void>(m.submitBatch({&s, 1}, {}, first ? NemoChonk::Phase::Prefill : NemoChonk::Phase::Decode).wait());
    for (uint32_t i = 0; i < (first ? 1u : w); ++i) {
      const auto l = m.verifiedLogits(i); float top = -INFINITY; for (float v : l) { if (v != v) ++bad; top = v > top ? v : top; }
      for (size_t k = 0; k < l.size(); ++k) row[k] = __fp16(l[k] - top);
      out.write(reinterpret_cast<const char *>(row.data()), std::streamsize(row.size() * 2)); ++n;
    }
    if (first) m.finishStep(0); else m.commit(7);
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%zu positions, %.1f s, NaN %zu\n", n, sec, bad); return bad ? 2 : 0;
}
