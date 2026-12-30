#pragma once

#include "metal/abi/MoE.h"
#include <metal_stdlib>

using namespace metal;

// A slot's planes (metal/abi/MoE.h): chunk 0 holds the first floor_slots slots, each later chunk chunk_slots.
// w1 is the meta region for formats without a second plane. In chunks of records (MOE_EXPERT_RECORD_BYTES) a slot's planes
// lie together, a record after the one before it, so the regions returned are the slot's own.
struct MoeExpertChunk {
  device uchar *w0;
  device uchar *w1;
  device uchar *meta;
  uint local;
};

inline MoeExpertChunk moe_expert_chunk(constant ulong *chunks, uint floor_slots, uint chunk_slots, uint slot,
                                       uint z) {
  const ulong record = ulong(chunk_slots >> MOE_EXPERT_RECORD_SHIFT) * MOE_EXPERT_RECORD_BYTES;
  if (record) chunk_slots &= (1u << MOE_EXPERT_RECORD_SHIFT) - 1;
  uint chunk = 0, local = slot;
  if (slot >= floor_slots) {
    const uint elastic = slot - floor_slots;
    chunk = 1 + elastic / chunk_slots;
    local = elastic - (chunk - 1) * chunk_slots;
  }
  constant ulong *regions = chunks + chunk * MOE_EXPERT_CHUNK_ADDRESSES + z * 3;
  const ulong at = local * record;
  return {reinterpret_cast<device uchar *>(regions[0]) + at, reinterpret_cast<device uchar *>(regions[1]) + at,
          reinterpret_cast<device uchar *>(regions[2]) + at, record ? 0 : local};
}
