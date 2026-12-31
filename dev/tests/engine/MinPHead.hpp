#pragma once

// Exercise the real repack, matrix projection and target sampler on the same weights and noise.
#include "ChainRows.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/GgufRepack.h"
#include "ops/Linear.hpp"
#include "ops/Sampling.hpp"

#include <bit>
#include <cstring>

namespace splash::test::min_p {
using namespace ops;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;

inline Projection pack(MetalBackend &backend, const MetalBuffer &native, uint32_t n, uint32_t k, bool split) {
  const uint32_t format = GGUF_FMT_Q4K | (split ? GGUF_FMT_SPLIT : 0);
  const QuantFormat f = quant_planes(format);
  const uint32_t groups = n * (k / 32), first = groups * f.plane0_bytes, last = groups * f.plane1_bytes;
  const uint32_t meta = groups / f.meta_groups * f.meta_bytes;
  const auto image = sharedBuffer(backend, first + last + meta);
  auto s = QuantizedSegment::planes(GGUF_FMT_Q4K, n, k, backend.view(image, 0, first),
                                    split ? backend.view(image, first, last) : MetalBuffer{},
                                    backend.view(image, first + last, meta));
  CommandGraph load;
  load.add("gguf_repack", {native, image},
           GgufRepackParams{n, k, format, k / f.block_elements * f.block_bytes, split ? first : 0, first + last},
           {(groups + 255) / 256, 1, 1}, {256, 1, 1});
  if (split) {
    s.codes = QuantizedSegment::Codes::Split;
    s.norms = sharedBuffer(backend, n * sizeof(float));
    load.add("gguf_split_norms", {s.plane0, s.plane1, s.meta, s.norms},
             GgufColumnParams{.input_size = k, .format = format}, {n, 1, 1}, {32, 1, 1});
    load.specialize({{GGUF_CONSTANT_FORMAT0, format}, {GGUF_CONSTANT_FORMAT1, format}, {GGUF_CONSTANT_FORMAT2, format}});
  }
  static_cast<void>(backend.submitCommandAsync(load.dispatches()).wait());
  Projection head(n, k, BlockWeights{{s}});
  head.destination = FloatOutput::Float32;
  return head;
}

struct Batch {
  MetalBackend &backend;
  uint32_t n, rows, live;
  MetalBuffer input, full, screened;
  HeadRanks ranks;
  SamplingBuffers buffers;
  std::vector<SamplingPolicy> policies;
  CommandGraph baseline, ranked;

  Batch(MetalBackend &device, const Projection &plain, const Projection &split, uint32_t count,
        std::span<const LaneRows> layout, std::span<const SamplingPolicy> lanes)
      : backend(device), n(plain.outputSize), rows(count), live(rowsEnd(layout)), policies(lanes.begin(), lanes.end()) {
    const uint32_t k = plain.inputSize, storage = matrixStorageRows(rows);
    const auto alloc = [&](uint64_t bytes) { return sharedBuffer(backend, bytes); };
    input = alloc(storage * k * 2);
    full = alloc(storage * n * 4);
    screened = alloc(storage * n * 4);
    const auto w = Sampling::workspace(rows);
    buffers = {.partialMasses = alloc(w.partialMassesBytes), .vocabularyRows = alloc(w.vocabularyRowsBytes),
               .constraintMasks = alloc(4), .outputTokens = alloc(rows * 4), .argmaxValues = alloc(w.argmaxValuesBytes),
               .argmaxIndices = alloc(w.argmaxIndicesBytes), .inputTokens = alloc(rows * 4),
               .treeRows = alloc(rows * sizeof(TreeRow)), .laneRows = alloc(layout.size_bytes())};
    std::memcpy(buffers.laneRows.contents(), layout.data(), layout.size_bytes());
    for (const LaneRows lane : layout)
      for (uint32_t r = 0; r < lane.rows; ++r)
        static_cast<TreeRow *>(buffers.treeRows.contents())[lane.first + r] = chainRow(r);
    ranks = {alloc(rows * sizeof(GgufRankedRow)), 0, n, Sampling::minPRanks(policies).value(),
             buffers.laneRows, buffers.inputTokens};
    const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
    linear.add(baseline, {.input = input, .output = full}, plain,
               Linear::plan({{n, k}, rows}, {.tile = LinearTile::GgufMatrix}, FloatOutput::Float32));
    linear.addRankedHead(ranked, {.input = input, .output = screened}, split, rows, ranks);
  }

  double run(const CommandGraph &graph) {
    return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3;
  }

  std::vector<uint32_t> draw(bool useRanks) {
    buffers.logits = useRanks ? screened : full;
    buffers.ranks = useRanks ? ranks.rows : MetalBuffer{};
    std::memset(buffers.outputTokens.contents(), 0xff, rows * 4);
    CommandGraph graph;
    const auto lanes = static_cast<uint32_t>(policies.size());
    Sampling(n).addVerify(graph, policies, buffers, {lanes, rows, SPLASH_TARGET_VERIFY_ROWS}, {}, {});
    run(graph);
    const auto *selected = static_cast<const uint32_t *>(buffers.outputTokens.contents());
    for (uint32_t r = 0; r < live; ++r) require(selected[r] < n, "no token sampled");
    return {selected, selected + live};
  }

  uint32_t reads() const { return static_cast<const GgufRankedRow *>(ranks.rows.contents())->reads; }

  // Check both directions: no missed whole logit and no spurious approximate logit at or above the floor.
  uint64_t compare() {
    const auto *rank = static_cast<const GgufRankedRow *>(ranks.rows.contents());
    const auto *layout = static_cast<const LaneRows *>(buffers.laneRows.contents());
    uint64_t admitted = 0;
    for (size_t lane = 0; lane < policies.size(); ++lane) {
      const auto &policy = policies[lane];
      for (uint32_t r = layout[lane].first; r < layout[lane].first + layout[lane].rows; ++r) {
        const auto *a = static_cast<const float *>(full.contents()) + r * n;
        const auto *b = static_cast<const float *>(screened.contents()) + r * n;
        const uint32_t key = rank[r].floor;
        const float floor = std::bit_cast<float>(key & 0x80000000u ? key ^ 0x80000000u : ~key);
        const float cut = *std::max_element(a, a + n) + policy.temperature * std::log(policy.minP);
        require(floor <= cut && floor >= cut - 0.02F, "min-p floor inconsistent with maximum");
        for (uint32_t i = 0; i < n; ++i) {
          if (a[i] >= cut) ++admitted;
          if ((a[i] >= floor || b[i] >= floor) && std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]))
            throw std::runtime_error("min-p mismatch at row " + std::to_string(r) + " token " + std::to_string(i));
        }
      }
    }
    require(draw(false) == draw(true), "min-p selected a different token with the same noise");
    return admitted;
  }
};
} // namespace splash::test::min_p
