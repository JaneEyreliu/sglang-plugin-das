#pragma once

// Multi-step speculative HiSparse cache-management kernels.
// DSv4 cache transfer remains in hisparse.cuh.

#include <sgl_kernel/tensor.h>  // TensorMatcher and symbolic tensor validation
#include <sgl_kernel/utils.h>   // RuntimeCheck and host utilities

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>  // LaunchKernel and PDL helpers

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <stdint.h>

namespace sglang {

#ifdef USE_ROCM
constexpr int WARP_SIZE = 64;
using BallotMask = uint64_t;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFFFFFFFFFull;
#else
constexpr int WARP_SIZE = 32;
using BallotMask = unsigned int;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFu;
#endif

__device__ __forceinline__ BallotMask hcu_hisparse_spec_ballot(bool predicate) {
#ifdef USE_ROCM
  return __ballot(predicate);
#else
  return __ballot_sync(FULL_WARP_MASK, predicate);
#endif
}

__device__ __forceinline__ int32_t hcu_hisparse_spec_shfl_i32(int32_t value, int lane) {
#ifdef USE_ROCM
  return __shfl(value, lane, WARP_SIZE);
#else
  return __shfl_sync(FULL_WARP_MASK, value, lane);
#endif
}

__device__ __forceinline__ int64_t hcu_hisparse_spec_shfl_i64(int64_t value, int lane) {
#ifdef USE_ROCM
  const uint64_t bits = static_cast<uint64_t>(value);
  const uint32_t lo = static_cast<uint32_t>(__shfl(static_cast<int32_t>(bits & 0xFFFFFFFFull), lane, WARP_SIZE));
  const uint32_t hi = static_cast<uint32_t>(__shfl(static_cast<int32_t>(bits >> 32), lane, WARP_SIZE));
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
#else
  return __shfl_sync(FULL_WARP_MASK, value, lane);
#endif
}

constexpr int64_t HASH_DELETED = -2;
constexpr int32_t COMPACT_HASH_BITS = 14;
constexpr int32_t COMPACT_HASH_MASK = (1 << COMPACT_HASH_BITS) - 1;
constexpr int32_t COMPACT_APPROX_CLAIM_FLAG = int32_t{1} << 29;
constexpr int32_t COMPACT_APPROX_ADMIT_FLAG = int32_t{1} << 30;
constexpr int32_t APPROX_ADMISSION_STEPS = 1;
constexpr int32_t CLOCK_VICTIM_SAMPLES = 6;
constexpr uint32_t HASH_DEGRADED_FLAG = uint32_t{1} << 31;
constexpr uint32_t SCRATCH_EPOCH_MASK = HASH_DEGRADED_FLAG - 1;

struct SpecCacheState {
  int64_t* __restrict__ hash_primary;
  int64_t* __restrict__ hash_secondary;
  int32_t* __restrict__ ring_state;
  int32_t* __restrict__ ref_epochs;
  int64_t hash_stride;
  int64_t hash_size;
  int64_t ref_epoch_stride;
};

struct SpecMissWorkspace {
  int32_t* __restrict__ locs;
  int32_t* __restrict__ metadata;
  int32_t* __restrict__ counters;
  int64_t loc_stride;
  int64_t metadata_stride;
  int64_t counter_capacity;
#ifdef HCU_L2_KV
  int32_t* shared;
  int32_t layer;
#endif
};

#ifdef HCU_L2_KV
// Per request, all 12 DSA layers share the same 4-way victim cache.
// Header: clock, L1 misses, L2 hits, admissions, 12 EMAs, 12 quotas,
// 12 occupancies, 12 per-layer misses, 12 per-layer hits.
constexpr int L2_N = HCU_L2_KV;
constexpr int L2_HEAD = 64;
constexpr int L2_WORDS = L2_HEAD + L2_N * (2 + 164);
static_assert(L2_N >= 256 && (L2_N & (L2_N - 1)) == 0);
__device__ inline int l2_key(int lid, int token) {
  return ((lid + 1) << 26) | token;
}
__device__ inline int l2_set(int key) {
  // Fold the layer bits down before multiplication, otherwise the 1024-set
  // layout maps a given logical token in all 12 layers to the same set.
  uint32_t h = (uint32_t(key) ^ (uint32_t(key) >> 26)) * 2654435761u;
  return ((h ^ (h >> 16)) & (L2_N / 4 - 1)) * 4;
}
__device__ inline int l2_find(int* row, int lid, int token) {
  if (token < 0 || token >= (1 << 26)) return -1;
  int key = l2_key(lid, token);
  int base = l2_set(key);
  for (int j=0;j<4;++j) {
    int slot=base+j;
    if (row[L2_HEAD+slot]==key) {
      atomicExch(row+L2_HEAD+L2_N+slot,row[0]);
      atomicAdd(row+2,1);
      atomicAdd(row+52+lid,1);
      return slot;
    }
  }
  return -1;
}

// Consumer launches only after the entire commit kernel. The old hot
// locations now belong to scratch and cannot be recycled until we finish.
__global__ void l2_store_victims(SpecMissWorkspace ws, const int64_t* reqs,
    const int32_t* real, const void* kv) {
  int b=blockIdx.x;
  if (b>=real[0]) return;
  int r=reqs[b], lane=threadIdx.x%64;
  if (blockIdx.y==0 && threadIdx.x==0)
    ws.counters[ws.counter_capacity+r]=0;
  int* row=ws.shared+int64_t(r)*L2_WORDS;
  int* victims=ws.metadata+r*ws.metadata_stride+8*14336;
  const int count=min(ws.counters[r],int(ws.loc_stride));
#ifdef HCU_HS_BUDGET
  // Sample victims in a rotating window. Avoid filling the cache with
  // streams of one-use victims. Budget is in KV rows, not bytes.
  const int lid=ws.layer;
  const int budget=min(count,min(HCU_HS_BUDGET, max(4,row[16+lid]/8)));
  if (!budget) return;
  const int start=(unsigned(row[0])*2654435761u)%unsigned(count);
  for (int n=blockIdx.y*4+threadIdx.x/64;n<budget;n+=gridDim.y*4) {
    int k=start+n;
    if (k>=count) k-=count;
#else
  for (int k=blockIdx.y*4+threadIdx.x/64;k<count;k+=gridDim.y*4) {
#endif
    int token=victims[k];
    int dst=-1;
    if (lane==0 && token>=0 && token<(1<<26)) {
      int key=l2_key(ws.layer,token), base=l2_set(key);
      int best=-1, old=0, oldest=-1;
      for(int j=0;j<4;++j) {
        int sl=base+j;
        int cur=atomicAdd(row+L2_HEAD+sl,0);
        if(cur<0) continue;
        if(cur==key) {best=-1;break;}
        if(!cur) {best=sl;old=0;break;}
        int owner=(cur>>26)-1;
        // Prefer the oldest line of a layer over its current soft quota.
        int age=(row[0]-atomicAdd(row+L2_HEAD+L2_N+sl,0)) & 0x0fffffff;
        if (!age) continue;
        if(atomicAdd(row+28+owner,0)>row[16+owner]) age+=0x10000000;
        if(age>oldest) {best=sl;oldest=age;old=cur;}
      }
      if(best>=0 && atomicCAS(row+L2_HEAD+best,old,-1)==old) {
        if(old) atomicSub(row+28+((old>>26)-1),1);
        atomicAdd(row+28+ws.layer,1);
        atomicAdd(row+3,1);
        dst=best;
      }
    }
    dst=hcu_hisparse_spec_shfl_i32(dst,0);
    if(dst>=0) {
      int src=ws.locs[r*ws.loc_stride+k];
      if(lane<41)
        reinterpret_cast<uint4*>(row+L2_HEAD+2*L2_N)[dst*41+lane]=
          static_cast<const uint4*>(kv)[int64_t(src)*41+lane];
      // Current-tick lines are pinned until the next launch. Readers run
      // only after stream completion, so publication has no concurrent readers.
      if(lane==0) {
        atomicExch(row+L2_HEAD+L2_N+dst,row[0]);
        atomicExch(row+L2_HEAD+dst,l2_key(ws.layer,token));
      }
    }
  }
}
#endif

constexpr int32_t ceil_log2_constexpr(int32_t value) {
  int32_t bits = 0;
  int32_t capacity = 1;
  while (capacity < value) {
    capacity <<= 1;
    ++bits;
  }
  return bits;
}

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingState {
  static constexpr int32_t CURSOR_BITS = ceil_log2_constexpr(HOT_BUFFER_SIZE);
  static constexpr int32_t EPOCH_BITS = 32 - CURSOR_BITS < 23 ? 32 - CURSOR_BITS : 23;
  static constexpr uint32_t CURSOR_MASK = (uint32_t{1} << CURSOR_BITS) - 1;
  static constexpr uint32_t EPOCH_MASK = (uint32_t{1} << EPOCH_BITS) - 1;

  static_assert(HOT_BUFFER_SIZE > 1, "speculative hot buffer must contain at least two slots.");
  static_assert(CURSOR_BITS <= 15, "speculative CLOCK cursor requires hot_buffer_size <= 32768.");

  __device__ static int32_t next_epoch(int32_t packed_state) {
    int32_t epoch = static_cast<int32_t>((static_cast<uint32_t>(packed_state) >> CURSOR_BITS) + 1) & EPOCH_MASK;
    return epoch == 0 ? 1 : epoch;
  }

  __device__ static int32_t cursor(int32_t packed_state) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed_state) & CURSOR_MASK) % HOT_BUFFER_SIZE;
  }

  __device__ static int32_t pack(int32_t epoch, int32_t cursor) {
    return static_cast<int32_t>(
        (static_cast<uint32_t>(epoch) << CURSOR_BITS) | (static_cast<uint32_t>(cursor) & CURSOR_MASK));
  }
};

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingEntry {
  static constexpr int64_t TOKEN_CAPACITY = int64_t{1} << 31;

  // Keep the token in the low word so the common lookup path can compare it
  // without a 64-bit shift; the slot is decoded only after a token match.
  __device__ static int64_t pack(int32_t token, int32_t slot) {
    return static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) | static_cast<uint32_t>(token));
  }

  __device__ static int32_t token(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed));
  }

  __device__ static int32_t slot(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32);
  }
};

__device__ __forceinline__ int64_t atomic_cas_i64(int64_t* address, int64_t expected, int64_t desired) {
  return static_cast<int64_t>(atomicCAS(
      reinterpret_cast<unsigned long long*>(address),
      static_cast<unsigned long long>(expected),
      static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ int64_t atomic_exch_i64(int64_t* address, int64_t value) {
  return static_cast<int64_t>(
      atomicExch(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

// Knuth multiplicative hash for open-addressing table of size hash_size.
__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t hash = static_cast<uint32_t>(key) * 2654435761u;
  return static_cast<int>((size & (size - 1)) == 0 ? hash & (size - 1) : hash % size);
}

__device__ __forceinline__ int next_hash_slot(int slot, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t next = static_cast<uint32_t>(slot + 1);
  return static_cast<int>((size & (size - 1)) == 0 ? next & (size - 1) : next % size);
}

__device__ __forceinline__ int ring_hash_slot(int32_t key, int64_t hash_size) {
  return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ int ring_hash_slot_secondary(int32_t key, int64_t hash_size) {
  uint32_t hash = static_cast<uint32_t>(key);
  hash ^= hash >> 16;
  hash *= 0x7FEB352Du;
  hash ^= hash >> 15;
  hash *= 0x846CA68Bu;
  hash ^= hash >> 16;
  return static_cast<int>(hash & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ bool mark_cache_epoch(int32_t* __restrict__ cache_ref, int32_t cache_epoch) {
  return atomicExch(cache_ref, cache_epoch) != cache_epoch;
}

__device__ __forceinline__ int32_t scratch_union_lookup(
    const unsigned long long* __restrict__ table,
    const unsigned long long* __restrict__ indices,
    int32_t table_size,
    uint32_t scratch_epoch,
    int32_t token) {
  int32_t hash_pos = hash_slot(token, table_size);
  for (int32_t attempt = 0; attempt < table_size; ++attempt) {
    const auto packed = table[hash_pos];
    if (static_cast<uint32_t>(packed >> 32) != scratch_epoch) {
      return -1;
    }
    if (static_cast<int32_t>(static_cast<uint32_t>(packed)) == token) {
      const auto index_entry = indices[hash_pos];
      return static_cast<uint32_t>(index_entry >> 32) == scratch_epoch
                 ? static_cast<int32_t>(static_cast<uint32_t>(index_entry))
                 : -1;
    }
    hash_pos = next_hash_slot(hash_pos, table_size);
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t primary = keys[ring_hash_slot(token, hash_size)];
  if (primary >= 0 && Entry::token(primary) == token) {
    const int32_t slot = Entry::slot(primary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  const int64_t secondary = vals[ring_hash_slot_secondary(token, hash_size)];
  if (secondary >= 0 && Entry::token(secondary) == token) {
    const int32_t slot = Entry::slot(secondary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  if (hash_degraded) {
    for (int32_t slot = 0; slot < HOT_BUFFER_SIZE; ++slot) {
      if (req_device_buffer_tokens[slot] == token) {
        return slot;
      }
    }
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t hot_cache_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token >= 0 && token < HOT_BUFFER_SIZE && req_device_buffer_tokens[token] == token) {
    return token;
  }
  return ring_hash_lookup<HOT_BUFFER_SIZE>(keys, vals, hash_size, token, req_device_buffer_tokens, hash_degraded);
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_insert_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t packed = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  int64_t old = keys[primary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(keys + primary_slot, packed);
    return primary_slot;
  }
  if (old < 0 && atomic_cas_i64(keys + primary_slot, old, packed) == old) {
    return primary_slot;
  }
  old = vals[secondary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(vals + secondary_slot, packed);
    return secondary_slot;
  }
  if (old < 0 && atomic_cas_i64(vals + secondary_slot, old, packed) == old) {
    return secondary_slot;
  }

  int64_t current = packed;
  bool use_secondary = false;
  for (int32_t kick = 0; kick < 64; ++kick) {
    const int32_t current_token = Entry::token(current);
    int64_t* table = use_secondary ? vals : keys;
    const int32_t slot =
        use_secondary ? ring_hash_slot_secondary(current_token, hash_size) : ring_hash_slot(current_token, hash_size);
    const int64_t displaced = atomic_exch_i64(table + slot, current);
    if (displaced < 0 || Entry::token(displaced) == current_token) {
      return slot;
    }
    current = displaced;
    use_secondary = !use_secondary;
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ void ring_hash_erase_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t expected = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  if (atomic_cas_i64(keys + primary_slot, expected, HASH_DELETED) == expected) {
    return;
  }
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  atomic_cas_i64(vals + secondary_slot, expected, HASH_DELETED);
}

#ifdef USE_ROCM
template <int ITEM_SIZE_BYTES>
__device__ __forceinline__ void
transfer_item_warp(int32_t lane_id, const void* __restrict__ src_addr, void* __restrict__ dst_addr) {
  const auto src = static_cast<const char*>(src_addr);
  auto dst = static_cast<char*>(dst_addr);

  constexpr int64_t word_count = ITEM_SIZE_BYTES / static_cast<int64_t>(sizeof(uint64_t));
  const auto src_words = reinterpret_cast<const uint64_t*>(src);
  auto dst_words = reinterpret_cast<uint64_t*>(dst);
  for (int64_t i = lane_id; i < word_count; i += WARP_SIZE) {
    dst_words[i] = src_words[i];
  }

  constexpr int64_t tail_start = word_count * static_cast<int64_t>(sizeof(uint64_t));
  for (int64_t i = tail_start + lane_id; i < ITEM_SIZE_BYTES; i += WARP_SIZE) {
    dst[i] = src[i];
  }
}

#else
template <int ITEM_SIZE_BYTES>
__device__ __forceinline__ void transfer_item_warp(int32_t lane_id, const void* src_addr, void* dst_addr) {
  // Issue the 512B body and 64B edge loads before either store so both host
  // reads can remain in flight. Rows alternate between 0B and 64B offsets in
  // a 128B transaction, so place the body on the aligned side of each row.
  if constexpr (ITEM_SIZE_BYTES == 576) {
    const auto src = static_cast<const char*>(src_addr);
    auto dst = static_cast<char*>(dst_addr);
    const bool edge_first = (reinterpret_cast<uintptr_t>(src_addr) & 127u) == 64u;
    const int32_t body_offset = edge_first ? 64 : 0;
    const int32_t edge_offset = edge_first ? 0 : 512;
    uint64_t body_lo, body_hi;
    uint64_t edge_lo, edge_hi;
    const auto body_src = reinterpret_cast<const uint64_t*>(src + body_offset + lane_id * 16);
    auto body_dst = reinterpret_cast<uint64_t*>(dst + body_offset + lane_id * 16);
    asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(body_lo), "=l"(body_hi) : "l"(body_src) : "memory");
    if (lane_id < 4) {
      const auto edge_src = reinterpret_cast<const uint64_t*>(src + edge_offset + lane_id * 16);
      asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(edge_lo), "=l"(edge_hi) : "l"(edge_src) : "memory");
    }
    asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(body_dst), "l"(body_lo), "l"(body_hi) : "memory");
    if (lane_id < 4) {
      auto edge_dst = reinterpret_cast<uint64_t*>(dst + edge_offset + lane_id * 16);
      asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(edge_dst), "l"(edge_lo), "l"(edge_hi) : "memory");
    }
    return;
  }

  // 128-bit bulk transfer via paired 64-bit loads (avoids alignment issues with uint4)
  constexpr int total_pairs = ITEM_SIZE_BYTES / 16;  // number of 16-byte chunks
  {
    const uint64_t* __restrict__ src = static_cast<const uint64_t*>(src_addr);
    uint64_t* __restrict__ dst = static_cast<uint64_t*>(dst_addr);
    for (int j = lane_id; j < total_pairs; j += WARP_SIZE) {
      uint64_t lo, hi;
      const uint64_t* s = src + j * 2;
      asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "l"(s) : "memory");
      uint64_t* d = dst + j * 2;
      asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(d), "l"(lo), "l"(hi) : "memory");
    }
  }

  // Tail: 64-bit for remaining 8-byte chunk (if item_size not multiple of 16)
  constexpr int tail_8B = (ITEM_SIZE_BYTES - total_pairs * 16) / 8;
  if (tail_8B > 0 && lane_id < tail_8B) {
    const uint64_t* __restrict__ src8 =
        reinterpret_cast<const uint64_t*>(static_cast<const char*>(src_addr) + total_pairs * 16);
    uint64_t* __restrict__ dst8 = reinterpret_cast<uint64_t*>(static_cast<char*>(dst_addr) + total_pairs * 16);
    uint64_t tmp;
    asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(tmp) : "l"(src8 + lane_id) : "memory");
    asm volatile("st.global.cg.b64 [%0],%1;" ::"l"(dst8 + lane_id), "l"(tmp) : "memory");
  }
}

#endif

__device__ __forceinline__ int first_set_lane(BallotMask mask) {
#ifdef USE_ROCM
  return __ffsll(static_cast<unsigned long long>(mask)) - 1;
#else
  return __ffs(mask) - 1;
#endif
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ bool try_get_extra_page_device_loc(
    int32_t token_idx,
    int64_t seq_len,
    const int32_t* __restrict__ req_device_buffer_tokens,
    const int32_t* __restrict__ req_device_buffer_locs,
    int64_t page_size,
    int32_t* __restrict__ out_loc) {
  int64_t slot = -1;
  if (static_cast<int64_t>(token_idx) >= seq_len - page_size) {
    if (page_size == 4) {
      const int4 page_tokens = *reinterpret_cast<const int4*>(req_device_buffer_tokens + HOT_BUFFER_SIZE);
      if (page_tokens.x == token_idx) {
        slot = HOT_BUFFER_SIZE;
      } else if (page_tokens.y == token_idx) {
        slot = HOT_BUFFER_SIZE + 1;
      } else if (page_tokens.z == token_idx) {
        slot = HOT_BUFFER_SIZE + 2;
      } else if (page_tokens.w == token_idx) {
        slot = HOT_BUFFER_SIZE + 3;
      }
    } else {
      for (int64_t candidate_slot = HOT_BUFFER_SIZE; candidate_slot < HOT_BUFFER_SIZE + page_size; candidate_slot++) {
        if (req_device_buffer_tokens[candidate_slot] == token_idx) {
          slot = candidate_slot;
          break;
        }
      }
    }
  }

  if (slot < HOT_BUFFER_SIZE || slot >= HOT_BUFFER_SIZE + page_size) {
    return false;
  }
  const int32_t loc = req_device_buffer_locs[slot];
  if (loc < 0) {
    return false;
  }
  *out_loc = loc;
  return true;
}

// Flatten all speculative steps. Each lane resolves one occurrence; the warp
// cooperatively copies only lanes that won a unique-miss claim.
template <int BLOCK_SIZE, int NUM_TOP_K, int HOT_BUFFER_SIZE, int ITEM_SIZE_BYTES, int NUM_STEPS, bool RecordMissPlan>
__global__ __launch_bounds__(BLOCK_SIZE) void load_cache_to_device_buffer_spec_gather_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ device_buffer_tokens,
    const int64_t* __restrict__ host_cache_locs,
    int32_t* __restrict__ device_buffer_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    int32_t* __restrict__ top_k_device_locs,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ seq_lens,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t plan_stride,
    int64_t page_size) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  if (bid >= num_real_reqs[0]) {
    if constexpr (RecordMissPlan) {
      if (blockIdx.y == 0 && tid == 0) {
        miss_count_out[bid] = 0;
      }
    }
    for (int64_t i = tid; i < total_occurrences; i += BLOCK_SIZE)
      req_top_k_device_locs[i] = 0;
    return;
  }

  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  const int64_t total_warps = static_cast<int64_t>(gridDim.y) * NUM_WARPS;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.y) * NUM_WARPS + warp_id;
  const int64_t occ = static_cast<int64_t>(lane_id) * total_warps + global_warp;
  const int64_t rid = req_pool_indices[bid];
  const int64_t buffer_offset = rid * buffer_stride_0;
#ifdef HCU_L2_KV
  if (tid==0 && blockIdx.y==0) {
    int* row=miss_workspace.shared+rid*L2_WORDS;
    row[0]=(row[0] & 0x0fffffff)+1;
#ifdef HCU_HS_BUDGET
    const int lid=miss_workspace.layer;
    // Q12 reuse score, bounded to avoid integer overflow. Reset with pool.
    int observations=row[40+lid];
    if (observations>0)
      row[4+lid]=int((int64_t(row[52+lid])*4096)/observations);
#endif
  }
#endif

  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
#ifdef HCU_HISPARSE_SHARED_SCRATCH
  int32_t* req_scratch_locs = miss_workspace.locs + bid * miss_workspace.loc_stride;
#else
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
#endif
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  auto* req_scratch_table = reinterpret_cast<unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = req_scratch_table + total_occurrences;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * total_occurrences;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t cache_epoch = RingState::next_epoch(cache_state.ring_state[rid]);
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;

  int32_t token = -1;
  int32_t loc = -1;
  int32_t cache_slot = -1;
  bool copy_owner = false;
  int32_t miss_idx = -1;
  int64_t src_loc = -1;
  bool needs_cache_lookup = false;
  if (occ < total_occurrences) {
    const int64_t step = occ / NUM_TOP_K;
    token = req_top_k_tokens[occ];
    const int64_t seq_len = static_cast<int64_t>(seq_lens[bid * NUM_STEPS + step]);
    if (token >= 0 && token < seq_len) {
      int32_t direct_loc = -1;
      if (try_get_extra_page_device_loc<HOT_BUFFER_SIZE>(
              token, seq_len, req_device_buffer_tokens, req_device_buffer_locs, page_size, &direct_loc)) {
        loc = direct_loc;
      } else {
        needs_cache_lookup = true;
      }
    }
  }

  // The flattened occurrence mapping places the same top-k position from
  // different speculative steps in one warp. Stable hits only need one Ring lookup.
  int32_t lookup_owner_lane = lane_id;
  bool reuse_owner_loc = false;
#ifndef HCU_DISABLE_REUSE_POLICY
  if (total_warps <= NUM_TOP_K && NUM_TOP_K % total_warps == 0) {
    const int32_t lanes_per_step = static_cast<int32_t>(NUM_TOP_K / total_warps);
    if (lanes_per_step > 0 && NUM_STEPS * lanes_per_step <= WARP_SIZE) {
      lookup_owner_lane = lane_id % lanes_per_step;
      const int32_t owner_token = hcu_hisparse_spec_shfl_i32(token, lookup_owner_lane);
      const int32_t owner_needs_lookup =
          hcu_hisparse_spec_shfl_i32(needs_cache_lookup ? 1 : 0, lookup_owner_lane);
      reuse_owner_loc =
          needs_cache_lookup && lane_id != lookup_owner_lane && owner_needs_lookup != 0 && owner_token == token;
    }
  }

#endif
  if (needs_cache_lookup && !reuse_owner_loc) {
    cache_slot = hot_cache_lookup<HOT_BUFFER_SIZE>(
        req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, token, req_device_buffer_tokens, hash_degraded);
    if (cache_slot >= 0) {
      loc = req_device_buffer_locs[cache_slot];
    } else {
      src_loc = req_host_cache_locs[token];
      if (src_loc >= 0) {
        int32_t hash_pos = hash_slot(token, static_cast<int>(total_occurrences));
        const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
        const auto token_bits = static_cast<uint32_t>(token);
        const auto packed = epoch_bits | token_bits;
        for (int64_t attempt = 0; attempt < total_occurrences; ++attempt) {
          auto old = atomicCAS(req_scratch_table + hash_pos, 0ull, 0ull);
          if (static_cast<uint32_t>(old >> 32) != static_cast<uint32_t>(scratch_epoch)) {
            const auto claimed = atomicCAS(req_scratch_table + hash_pos, old, packed);
            if (claimed == old) {
              const int32_t unique_idx = atomicAdd(req_work_count, 1);
              if constexpr (RecordMissPlan) {
                miss_idx = unique_idx;
              }
              req_compact_hash_positions[unique_idx] = hash_pos;
#ifdef HCU_HS_PACK
              miss_idx = unique_idx;
#endif
#ifdef HCU_L2_KV
              req_scratch_tokens[8*total_occurrences+unique_idx]=-1;
              miss_idx=unique_idx;
#endif
              __threadfence();
              atomicExch(req_scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(unique_idx));
              if (unique_idx < miss_workspace.loc_stride) {
                loc = req_scratch_locs[unique_idx];
                copy_owner = loc >= 0;
              }
              break;
            }
            continue;
          }
          if (static_cast<uint32_t>(old) == token_bits) {
            auto index_entry = atomicCAS(req_scratch_indices + hash_pos, 0ull, 0ull);
            while (static_cast<uint32_t>(index_entry >> 32) != static_cast<uint32_t>(scratch_epoch)) {
              index_entry = atomicCAS(req_scratch_indices + hash_pos, 0ull, 0ull);
            }
            const int32_t unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
            if (unique_idx < miss_workspace.loc_stride) {
              loc = req_scratch_locs[unique_idx];
            }
            break;
          }
          hash_pos = next_hash_slot(hash_pos, static_cast<int>(total_occurrences));
        }
      }
    }
  }

  const int32_t owner_loc = hcu_hisparse_spec_shfl_i32(loc, lookup_owner_lane);
  const int32_t owner_cache_slot = hcu_hisparse_spec_shfl_i32(cache_slot, lookup_owner_lane);
  if (reuse_owner_loc) {
    loc = owner_loc;
    cache_slot = owner_cache_slot;
  }
#ifdef HCU_HS_WAVE
  // Only the owner needs to reference this slot. Distinct positions can
  // still collide, so retain the epoch exchange and count only transitions.
  const bool first = cache_slot >= 0 && !reuse_owner_loc &&
                     mark_cache_epoch(req_cache_ref_bits + cache_slot, cache_epoch);
  const BallotMask marks = hcu_hisparse_spec_ballot(first);
  if (lane_id == 0 && marks) atomicAdd(req_union_hit_count, __popcll(marks));
#else
  if (cache_slot >= 0) {
    if (mark_cache_epoch(req_cache_ref_bits + cache_slot, cache_epoch)) {
      atomicAdd(req_union_hit_count, 1);
    }
  }
#endif
#ifdef HCU_HS_AUDIT
  if constexpr (NUM_STEPS == 7) {
    const BallotMask reused = hcu_hisparse_spec_ballot(reuse_owner_loc);
    if (!lane_id && reused && miss_workspace.metadata_stride>=10*14336+16)
      atomicAdd(req_scratch_tokens+10*14336+6,__popcll(reused));
  }
#endif
  if (occ < total_occurrences) {
    req_top_k_device_locs[occ] = loc;
  }

#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_IO_OVERLAP)
  if constexpr (NUM_STEPS == 7 && NUM_TOP_K == 2048 &&
                (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                ITEM_SIZE_BYTES == 656 && !RecordMissPlan) {
    if (occ < total_occurrences && miss_workspace.metadata_stride >= total_occurrences * 8) {
      auto* plan = req_scratch_tokens + 5 * total_occurrences;
      const bool aligned = ((reinterpret_cast<uintptr_t>(host_cache_k) |
                             reinterpret_cast<uintptr_t>(device_buffer_k)) & 15u) == 0;
      const bool defer = copy_owner && aligned;
#ifdef HCU_L2_KV
      if (miss_idx>=0 && miss_idx<miss_workspace.loc_stride) {
        plan[miss_idx] = loc;
        reinterpret_cast<int64_t*>(plan + total_occurrences)[miss_idx] = defer ? src_loc : -1;
        req_scratch_tokens[9*total_occurrences+miss_idx]=token;
      }
#else
#ifdef HCU_HS_PACK
      if (miss_idx >= 0 && miss_idx < miss_workspace.loc_stride) {
        plan[miss_idx] = loc;
        reinterpret_cast<int64_t*>(plan + total_occurrences)[miss_idx] = defer ? src_loc : -1;
      }
#else
      if (defer) plan[occ] = loc;
      reinterpret_cast<int64_t*>(plan + total_occurrences)[occ] = defer ? src_loc : -1;
#endif
#endif
      if (defer) copy_owner = false;
    }
  }
#endif
  BallotMask copy_mask = hcu_hisparse_spec_ballot(copy_owner);
  while (copy_mask != 0) {
    const int owner_lane = first_set_lane(copy_mask);
    const int32_t copy_token = hcu_hisparse_spec_shfl_i32(token, owner_lane);
    const int32_t copy_loc = hcu_hisparse_spec_shfl_i32(loc, owner_lane);
    const int64_t copy_src_loc = hcu_hisparse_spec_shfl_i64(src_loc, owner_lane);
    if (copy_token >= 0 && copy_loc >= 0 && copy_src_loc >= 0) {
      if constexpr (RecordMissPlan) {
        const int32_t copy_miss_idx = hcu_hisparse_spec_shfl_i32(miss_idx, owner_lane);
        if (lane_id == owner_lane) {
          miss_src_out[bid * plan_stride + copy_miss_idx] = copy_src_loc;
          miss_dst_out[bid * plan_stride + copy_miss_idx] = copy_loc;
        }
      }
      const auto src_k = static_cast<const char*>(host_cache_k) + copy_src_loc * ITEM_SIZE_BYTES;
      auto dst_k = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(copy_loc) * ITEM_SIZE_BYTES;
#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_VECTOR_GATHER)
      if constexpr (ITEM_SIZE_BYTES == 656 &&
                    (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                    NUM_TOP_K == 2048) {
        if (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(dst_k)) & 15u) == 0) {
          if (lane_id < 41) {
            reinterpret_cast<uint4*>(dst_k)[lane_id] = reinterpret_cast<const uint4*>(src_k)[lane_id];
          }
        } else {
          transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_k, dst_k);
        }
      } else
#endif
      {
        transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_k, dst_k);
      }
    }
    copy_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
  }
}

#if defined(USE_ROCM) && defined(__gfx936__) && !defined(HCU_HISPARSE_LEGACY_VICTIM)
template <int HOT>
__device__ __forceinline__ int32_t assign_fallback_victim(
    int32_t* refs, int32_t epoch, int32_t cursor, bool pending) {
  constexpr int waves = 512 / WARP_SIZE;
  constexpr int chunks = HOT / WARP_SIZE;
  constexpr int rounds = HOT / 512;
  static_assert(HOT == 2048 || HOT == 4096 || HOT == 8192 || HOT == 16384);
  static_assert(WARP_SIZE == 64);
  __shared__ int32_t counts[chunks + waves];
  __shared__ int total;
  __shared__ uint16_t slots[512];
  const int tid = threadIdx.x;
  const int lane = tid % WARP_SIZE;
  const int wave = tid / WARP_SIZE;
  const BallotMask below = (BallotMask{1} << lane) - 1;
  const BallotMask requests = hcu_hisparse_spec_ballot(pending);
  const int local_rank = __popcll(requests & below);
  if (lane == 0) counts[chunks + wave] = __popcll(requests);

  bool available[rounds];
  int offsets[rounds];
#pragma unroll
  for (int i = 0; i < rounds; ++i) {
    const int slot = (cursor + tid + i * 512) & (HOT - 1);
    available[i] = refs[slot] != epoch;
    const BallotMask mask = hcu_hisparse_spec_ballot(available[i]);
    offsets[i] = __popcll(mask & below);
    if (lane == 0) counts[i * waves + wave] = __popcll(mask);
  }
  __syncthreads();

  if (wave == 0) {
    constexpr int passes = (chunks + WARP_SIZE - 1) / WARP_SIZE;
    int carry = 0;
#pragma unroll
    for (int p = 0; p < passes; ++p) {
      const int idx = p * WARP_SIZE + lane;
      const int value = idx < chunks ? counts[idx] : 0;
      int sum = value;
#pragma unroll
      for (int delta = 1; delta < WARP_SIZE; delta <<= 1) {
        const int prev = __shfl_up(sum, delta, WARP_SIZE);
        if (lane >= delta) sum += prev;
      }
      if (idx < chunks) counts[idx] = carry + sum - value;
      carry += __shfl(sum, WARP_SIZE - 1, WARP_SIZE);
    }
    if (lane == 0) total = carry;
  }
  if (wave == 1) {
    const int value = lane < waves ? counts[chunks + lane] : 0;
    int sum = value;
#pragma unroll
    for (int delta = 1; delta < waves; delta <<= 1) {
      const int prev = __shfl_up(sum, delta, WARP_SIZE);
      if (lane >= delta) sum += prev;
    }
    if (lane < waves) counts[chunks + lane] = sum - value;
  }
  __syncthreads();

  const int rank = counts[chunks + wave] + local_rank;
#pragma unroll
  for (int i = 0; i < rounds; ++i) {
    const int pos = counts[i * waves + wave] + offsets[i];
    if (available[i] && pos < 512) slots[pos] = (cursor + tid + i * 512) & (HOT - 1);
  }
  __syncthreads();
  if (!pending || rank >= total) return -1;
  const int slot = slots[rank];
  refs[slot] = epoch;
  return slot;
}
#endif

template <int NUM_TOP_K, int HOT_BUFFER_SIZE, int ITEM_SIZE_BYTES, int NUM_STEPS, bool RecordMissPlan, bool USE_PDL>
__global__ __launch_bounds__(512) void load_cache_to_device_buffer_spec_commit_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ top_k_device_locs,
    int32_t* __restrict__ device_buffer_tokens,
    int32_t* __restrict__ device_buffer_locs,
    const int64_t* __restrict__ host_cache_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    const int64_t* __restrict__ req_pool_indices,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t plan_stride) {
  device::PDLWaitPrimary<USE_PDL>();
  const int bid = blockIdx.x;
  if (bid >= num_real_reqs[0]) return;

  const int lane_id = threadIdx.x % WARP_SIZE;
  const int64_t rid = req_pool_indices[bid];
  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_IO_OVERLAP)
#ifdef HCU_HS_PACK
  // One arrival per CTA. Keep the unique count in the low word until the
  // final arrival. No inter-CTA spin and no race with the metadata CTA reset.
  static_assert(NUM_STEPS == 7 && NUM_TOP_K == 2048 && !RecordMissPlan);
  __shared__ int hs_batch_count;
  if (threadIdx.x == 0) {
    int* count=miss_workspace.counters + miss_workspace.counter_capacity + rid;
    const unsigned prior=atomicAdd(count,1<<16);
    hs_batch_count=prior & 65535;
    if ((prior>>16)+1 == gridDim.y) atomicExch(count,0);
  }
  __syncthreads();
#endif
  if (blockIdx.y != 0) {
    if constexpr (NUM_STEPS == 7 && NUM_TOP_K == 2048 &&
                  (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                  ITEM_SIZE_BYTES == 656 && !RecordMissPlan) {
      if (miss_workspace.metadata_stride >= total_occurrences * 8) {
        auto* plan = miss_workspace.metadata + rid * miss_workspace.metadata_stride + 5 * total_occurrences;
        auto* sources = reinterpret_cast<int64_t*>(plan + total_occurrences);
        const int wave = (blockIdx.y - 1) * 8 + threadIdx.x / WARP_SIZE;
#ifdef HCU_L2_KV
        const int copies=min(int(miss_workspace.loc_stride),
            miss_workspace.counters[miss_workspace.counter_capacity+rid]);
#else
#ifdef HCU_HS_PACK
        const int copies=min(int(miss_workspace.loc_stride),hs_batch_count);
#else
        constexpr int copies=total_occurrences;
#endif
#endif
        for (int i = wave; i < copies; i += (gridDim.y - 1) * 8) {
          const int64_t entry = hcu_hisparse_spec_shfl_i64(lane_id == 0 ? sources[i] : 0, 0);
          if (entry >= 0) {
            const int dst = plan[i];
              const auto* src_ptr = static_cast<const uint4*>(host_cache_k) + entry * 41;
#ifdef HCU_L2_KV
              int* row=miss_workspace.shared+rid*L2_WORDS;
              int hit=lane_id==0 ? l2_find(row,miss_workspace.layer,plan[4*total_occurrences+i]) : -1;
              hit=hcu_hisparse_spec_shfl_i32(hit,0);
              if(hit>=0) src_ptr=reinterpret_cast<const uint4*>(row+L2_HEAD+2*L2_N)+hit*41;
#endif
            if (lane_id < 41) {
              auto* dst_ptr = static_cast<uint4*>(device_buffer_k) + int64_t(dst) * 41;
              dst_ptr[lane_id] = src_ptr[lane_id];
            }
          }
        }
      }
    }
    return;
  }
#elif defined(HCU_HISPARSE_IO_OVERLAP)
  if (blockIdx.y != 0) return;
#endif
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t packed_ring_state = cache_state.ring_state[rid];
  const int32_t cache_epoch = RingState::next_epoch(packed_ring_state);
  const int32_t clock_cursor = RingState::cursor(packed_ring_state);
  const int64_t buffer_offset = rid * buffer_stride_0;
  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
#ifdef HCU_HISPARSE_SHARED_SCRATCH
  int32_t* req_scratch_locs = miss_workspace.locs + bid * miss_workspace.loc_stride;
#else
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
#endif
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  const auto* req_scratch_table = reinterpret_cast<const unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = reinterpret_cast<unsigned long long*>(req_scratch_tokens) + total_occurrences;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * total_occurrences;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
#if defined(HCU_HS_PACK) && defined(USE_ROCM) && defined(__gfx936__)
  const int32_t miss_count = hs_batch_count;
#else
  const int32_t miss_count = *req_work_count;
#endif
  const int32_t union_hit_count = *req_union_hit_count;
  const bool scratch_overflow = miss_count > miss_workspace.loc_stride;
  const int64_t compact_iterations = (miss_count + blockDim.x - 1) / blockDim.x;
  const bool lock_free_single_pass = compact_iterations == 1;

  // The union fast path can preserve every token needed by this speculative group.
  // Its victim selection below partitions the ring by miss ordinal, avoiding
  // a full hot-cache scan while keeping all current union hits protected.
  __shared__ int32_t s_use_union_clock;
  __shared__ int32_t s_approx_admission_budget;
  __shared__ int32_t s_hash_degraded;
  if (threadIdx.x == 0) {
    s_use_union_clock = miss_count + union_hit_count <= HOT_BUFFER_SIZE;
    const int32_t mandatory_direct_misses =
        scratch_overflow ? miss_count - static_cast<int32_t>(miss_workspace.loc_stride) : 0;
    s_approx_admission_budget =
        s_use_union_clock ? 0
                          : (scratch_overflow ? max(0, HOT_BUFFER_SIZE - union_hit_count - mandatory_direct_misses)
                                              : HOT_BUFFER_SIZE);
    s_hash_degraded = hash_degraded;
  }
  __syncthreads();
#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_REUSE)
  constexpr bool reuse_shape =
      (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
      NUM_STEPS == 7 && NUM_TOP_K == 2048 && ITEM_SIZE_BYTES == 656;
#ifdef HCU_DISABLE_REUSE_POLICY
  constexpr bool reuse = false;
#else
  const bool reuse = reuse_shape && !s_use_union_clock && !scratch_overflow && blockDim.x == 512;
#endif
  __shared__ uint16_t candidates[reuse_shape ? HOT_BUFFER_SIZE : 1];
  __shared__ int cold_count, warm_count;
  if (reuse && threadIdx.x == 0) cold_count = warm_count = 0;
#else
  constexpr bool reuse = false;
#endif
  if (!s_use_union_clock) {
    // The complete union is already available from hot + scratch for this
    // attention call. Only the cache update is approximate: keep the most
    // recent speculative working set and avoid replaying four LRU passes.
    if (!scratch_overflow) {
      for (int32_t slot = threadIdx.x; slot < HOT_BUFFER_SIZE; slot += blockDim.x) {
#ifdef HCU_HISPARSE_SHARED_SCRATCH
        if (reuse) {
          req_cache_ref_bits[slot] = req_cache_ref_bits[slot] == cache_epoch ? -1 : 0;
        }
#else
        req_cache_ref_bits[slot] = reuse && req_cache_ref_bits[slot] == cache_epoch ? -1 : 0;
#endif
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      *req_union_hit_count = 0;
    }
    __syncthreads();
    constexpr int64_t admission_step = NUM_STEPS > APPROX_ADMISSION_STEPS ? NUM_STEPS - APPROX_ADMISSION_STEPS : 0;
    int64_t admission_start = admission_step * NUM_TOP_K;
#if defined(USE_ROCM) && defined(__gfx936__) && !defined(HCU_HISPARSE_SINGLE_ROW)
    if constexpr ((HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                  NUM_TOP_K == 2048 && NUM_STEPS == 7 && ITEM_SIZE_BYTES == 656) {
      constexpr int64_t admit_steps = HOT_BUFFER_SIZE == 4096 ? 2 : (HOT_BUFFER_SIZE == 8192 ? 4 : 7);
      if (!scratch_overflow) admission_start = (NUM_STEPS - admit_steps) * NUM_TOP_K;
    }
#endif
    for (int64_t occ = admission_start + threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0) {
        continue;
      }
      const int32_t slot = hot_cache_lookup<HOT_BUFFER_SIZE>(
          req_ring_hash_keys,
          req_ring_hash_vals,
          cache_state.hash_size,
          token,
          req_device_buffer_tokens,
          s_hash_degraded != 0);
      if (slot >= 0) {
        mark_cache_epoch(req_cache_ref_bits + slot, cache_epoch);
        continue;
      }
      const int32_t unique_idx = scratch_union_lookup(
          req_scratch_table,
          req_scratch_indices,
          static_cast<int32_t>(total_occurrences),
          static_cast<uint32_t>(scratch_epoch),
          token);
      if (unique_idx >= 0 && unique_idx < miss_workspace.loc_stride) {
        const int32_t old_metadata = atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_CLAIM_FLAG);
        if ((old_metadata & COMPACT_APPROX_CLAIM_FLAG) == 0) {
          const int32_t admission_ordinal = atomicAdd(req_union_hit_count, 1);
          if (admission_ordinal < s_approx_admission_budget) {
            const int rank_bits = reuse ? admission_ordinal << COMPACT_HASH_BITS : 0;
            atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_ADMIT_FLAG | rank_bits);
          }
        }
      }
    }
    __syncthreads();
  }

#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_REUSE)
  if (reuse) {
    const int lane = threadIdx.x % WARP_SIZE;
    const BallotMask below = (BallotMask{1} << lane) - 1;
    for (int slot = threadIdx.x; slot < HOT_BUFFER_SIZE; slot += 512) {
      const int ref = req_cache_ref_bits[slot];
      const BallotMask cold = hcu_hisparse_spec_ballot(ref == 0);
      const BallotMask warm = hcu_hisparse_spec_ballot(ref == -1);
      int lo = 0, hi = 0;
      if (lane == 0) {
        lo = atomicAdd(&cold_count, __popcll(cold));
        hi = atomicAdd(&warm_count, __popcll(warm));
      }
      lo = __shfl(lo, 0, WARP_SIZE);
      hi = __shfl(hi, 0, WARP_SIZE);
      if (ref == 0) candidates[lo + __popcll(cold & below)] = slot;
      if (ref == -1) candidates[(HOT_BUFFER_SIZE - 1) - hi - __popcll(warm & below)] = slot;
#ifdef HCU_HISPARSE_SHARED_SCRATCH
      if (ref == -1) req_cache_ref_bits[slot] = cache_epoch;
#else
      if (ref == -1) req_cache_ref_bits[slot] = 0;
#endif
    }
    __syncthreads();
  }
#endif
  for (int64_t iteration = 0; iteration < compact_iterations; ++iteration) {
#ifdef HCU_HS_SAFE
    if (iteration && s_use_union_clock) __syncthreads();
#endif
    const int64_t compact_idx = threadIdx.x + iteration * blockDim.x;
    bool copy_owner = false;
    int64_t copy_src_loc = -1;
    int32_t copy_dst_loc = -1;
#ifdef HCU_HISPARSE_SHARED_SCRATCH
    bool admit_copy_owner = false;
    int32_t admit_src_loc = -1;
    int32_t admit_dst_loc = -1;
#endif
    int64_t hash_pos = -1;
    int32_t token = -1;
    int32_t unique_idx = -1;
    int32_t victim = -1;
    bool direct_overflow = false;
    bool rotate_compact = false;

    if (compact_idx < miss_count) {
      const int32_t compact_entry = req_compact_hash_positions[compact_idx];
      hash_pos = compact_entry & COMPACT_HASH_MASK;
      const auto packed = req_scratch_table[hash_pos];
      const auto index_entry = req_scratch_indices[hash_pos];
      if (static_cast<uint32_t>(packed >> 32) == static_cast<uint32_t>(scratch_epoch) &&
          static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
        token = static_cast<int32_t>(static_cast<uint32_t>(packed));
        unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
        direct_overflow = scratch_overflow && unique_idx >= miss_workspace.loc_stride;
        const bool approximate_admission = !s_use_union_clock && (compact_entry & COMPACT_APPROX_ADMIT_FLAG) != 0;
        rotate_compact = unique_idx < miss_workspace.loc_stride && (s_use_union_clock || approximate_admission);

#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_REUSE)
        if (reuse && rotate_compact) {
          const int rank = (compact_entry >> COMPACT_HASH_BITS) & (HOT_BUFFER_SIZE - 1);
#ifdef HCU_HISPARSE_SHARED_SCRATCH
          victim = rank < cold_count ? candidates[rank] : -1;
#else
          victim = candidates[rank < cold_count ? rank : (HOT_BUFFER_SIZE - 1) - (rank - cold_count)];
#endif
        } else
#endif
        if ((direct_overflow || rotate_compact) && s_use_union_clock) {
          uint32_t oldest_age = 0;
          const int32_t partition_size = (HOT_BUFFER_SIZE - 1 - compact_idx) / miss_count + 1;
          const int32_t sample_count = min(partition_size, CLOCK_VICTIM_SAMPLES);
          for (int32_t sample = 0; sample < sample_count; ++sample) {
            const int32_t partition_offset = sample * partition_size / sample_count;
            const int32_t linear = compact_idx + partition_offset * miss_count;
            const int32_t candidate = (clock_cursor + linear) % HOT_BUFFER_SIZE;
            const int32_t ref_epoch = req_cache_ref_bits[candidate];
            if (ref_epoch == cache_epoch) {
              continue;
            }
            const uint32_t age =
                (static_cast<uint32_t>(cache_epoch) - static_cast<uint32_t>(ref_epoch)) & RingState::EPOCH_MASK;
            if (victim < 0 || age > oldest_age) {
              victim = candidate;
              oldest_age = age;
            }
          }
          if (victim >= 0) {
#ifdef HCU_HS_SAFE
            // A previous wave may still be claiming fallback victims from
            // a later partition. Publish the reservation atomically and
            // retry through the existing fallback if its epoch changed.
            if (atomicExch(req_cache_ref_bits + victim, cache_epoch)==cache_epoch)
              victim = -1;
#else
            req_cache_ref_bits[victim] = cache_epoch;
#endif
          }
        } else if (direct_overflow || rotate_compact) {
          const int32_t scratch_capacity = static_cast<int32_t>(miss_workspace.loc_stride);
          const int32_t victim_count = direct_overflow ? miss_count - scratch_capacity : miss_count;
          const int32_t victim_ordinal = direct_overflow ? unique_idx - scratch_capacity : unique_idx;
          for (int32_t linear = victim_ordinal; linear < HOT_BUFFER_SIZE; linear += victim_count) {
            const int32_t candidate = static_cast<int32_t>(
                (static_cast<uint32_t>(linear) * 2654435761u + static_cast<uint32_t>(cache_epoch)) % HOT_BUFFER_SIZE);
            const int32_t observed = req_cache_ref_bits[candidate];
            if (observed == cache_epoch) {
              continue;
            }
            if (lock_free_single_pass) {
              req_cache_ref_bits[candidate] = cache_epoch;
              victim = candidate;
              break;
            }
            if (atomicCAS(req_cache_ref_bits + candidate, observed, cache_epoch) == observed) {
              victim = candidate;
              break;
            }
          }
        }
      }
    }

    // Ring partitions are disjoint. Mark their direct choices before the rare
    // fallback probes globally for a partition that had no available slot.
#if defined(USE_ROCM) && defined(__gfx936__) && !defined(HCU_HISPARSE_LEGACY_VICTIM)
    bool used_fast_fallback = false;
    if constexpr (HOT_BUFFER_SIZE == 2048 || HOT_BUFFER_SIZE == 4096 ||
                  HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) {
      if (!scratch_overflow && blockDim.x == 512 &&
          (!s_use_union_clock || union_hit_count >= HOT_BUFFER_SIZE / 2)) {
        used_fast_fallback = true;
        const bool pending = rotate_compact && victim < 0;
        if (!reuse && __syncthreads_or(pending)) {
          const int fallback = assign_fallback_victim<HOT_BUFFER_SIZE>(
              req_cache_ref_bits, cache_epoch, clock_cursor, pending);
          if (pending) victim = fallback;
          __syncthreads();
        }
      }
    }
    if (!used_fast_fallback)
#endif
    {
      __syncthreads();

      if ((direct_overflow || rotate_compact) && victim < 0) {
        const uint32_t start =
            (static_cast<uint32_t>(clock_cursor) + static_cast<uint32_t>(compact_idx) * 2654435761u) % HOT_BUFFER_SIZE;
        for (int32_t attempt = 0; attempt < HOT_BUFFER_SIZE; ++attempt) {
          const int32_t candidate =
              static_cast<int32_t>((start + static_cast<uint32_t>(attempt) * 2654435761u) % HOT_BUFFER_SIZE);
          const int32_t observed = req_cache_ref_bits[candidate];
          if (observed == cache_epoch) {
            continue;
          }
          if (atomicCAS(req_cache_ref_bits + candidate, observed, cache_epoch) == observed) {
            victim = candidate;
            break;
          }
        }
      }
    }

    if (direct_overflow || rotate_compact) {
      if (victim >= 0) {
        const int32_t old_loc = req_device_buffer_locs[victim];
        const int32_t new_loc = direct_overflow ? old_loc : req_scratch_locs[unique_idx];
        if (new_loc >= 0 && old_loc >= 0) {
          const int32_t old_token = req_device_buffer_tokens[victim];
#ifdef HCU_L2_KV
          if (rotate_compact) req_scratch_tokens[8*total_occurrences+unique_idx] = old_token;
#endif
          req_device_buffer_tokens[victim] = token;
          req_cache_ref_bits[victim] = cache_epoch;
          if (rotate_compact) {
#ifdef HCU_HISPARSE_SHARED_SCRATCH
            // M2 Shared Scratch: keep req_device_buffer_locs[victim] (old_loc) and
            // global shared req_scratch_locs[unique_idx] (new_loc) permanently fixed.
            // Copy 656B KV on-device HBM->HBM from scratch -> victim slot.
            admit_src_loc = new_loc;
            admit_dst_loc = old_loc;
            admit_copy_owner = true;
#else
            req_device_buffer_locs[victim] = new_loc;
            req_scratch_locs[unique_idx] = old_loc;
#endif
          } else {
            const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
            atomicExch(req_scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(old_loc));
            copy_src_loc = req_host_cache_locs[token];
            copy_dst_loc = old_loc;
            copy_owner = copy_src_loc >= 0;
          }
          ring_hash_erase_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, old_token, victim);
          const int32_t inserted_slot = ring_hash_insert_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, token, victim);
          if (inserted_slot < 0) {
            atomicExch(&s_hash_degraded, 1);
          }
        }
      } else if (direct_overflow) {
        const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
        atomicExch(req_scratch_indices + hash_pos, epoch_bits | UINT32_MAX);
      }
    }

    BallotMask copy_mask = hcu_hisparse_spec_ballot(copy_owner);
    while (copy_mask != 0) {
      const int owner_lane = first_set_lane(copy_mask);
      const int64_t src_loc = hcu_hisparse_spec_shfl_i64(copy_src_loc, owner_lane);
      const int32_t dst_loc = hcu_hisparse_spec_shfl_i32(copy_dst_loc, owner_lane);
      if (src_loc >= 0 && dst_loc >= 0) {
        if constexpr (RecordMissPlan) {
          const int32_t miss_idx = hcu_hisparse_spec_shfl_i32(unique_idx, owner_lane);
          if (lane_id == owner_lane) {
            miss_src_out[bid * plan_stride + miss_idx] = src_loc;
            miss_dst_out[bid * plan_stride + miss_idx] = dst_loc;
          }
        }
        const auto src_k = static_cast<const char*>(host_cache_k) + src_loc * ITEM_SIZE_BYTES;
        auto dst_k = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(dst_loc) * ITEM_SIZE_BYTES;
        transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_k, dst_k);
      }
      copy_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
    }
#ifdef HCU_HISPARSE_SHARED_SCRATCH
    BallotMask admit_mask = hcu_hisparse_spec_ballot(admit_copy_owner);
    while (admit_mask != 0) {
      const int owner_lane = first_set_lane(admit_mask);
      const int32_t a_src = hcu_hisparse_spec_shfl_i32(admit_src_loc, owner_lane);
      const int32_t a_dst = hcu_hisparse_spec_shfl_i32(admit_dst_loc, owner_lane);
      if (a_src >= 0 && a_dst >= 0) {
        const auto src_v = static_cast<const char*>(device_buffer_k) + static_cast<int64_t>(a_src) * ITEM_SIZE_BYTES;
        auto dst_v = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(a_dst) * ITEM_SIZE_BYTES;
#if defined(USE_ROCM) && defined(__gfx936__) && defined(HCU_HISPARSE_VECTOR_GATHER)
        if constexpr (ITEM_SIZE_BYTES == 656) {
          if (((reinterpret_cast<uintptr_t>(src_v) | reinterpret_cast<uintptr_t>(dst_v)) & 15u) == 0) {
            if (lane_id < 41) {
              reinterpret_cast<uint4*>(dst_v)[lane_id] = reinterpret_cast<const uint4*>(src_v)[lane_id];
            }
          } else {
            transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_v, dst_v);
          }
        } else
#endif
        {
          transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_v, dst_v);
        }
      }
      admit_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
    }
#endif
  }

  __syncthreads();
  if (scratch_overflow) {
    for (int64_t occ = threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      if (req_top_k_device_locs[occ] >= 0) {
        continue;
      }
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0) {
        continue;
      }

      int32_t hash_pos = hash_slot(token, static_cast<int>(total_occurrences));
      for (int64_t attempt = 0; attempt < total_occurrences; ++attempt) {
        const auto packed = req_scratch_table[hash_pos];
        if (static_cast<uint32_t>(packed >> 32) != static_cast<uint32_t>(scratch_epoch)) {
          break;
        }
        if (static_cast<uint32_t>(packed) == static_cast<uint32_t>(token)) {
          const auto index_entry = req_scratch_indices[hash_pos];
          if (static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
            const uint32_t resolved_loc = static_cast<uint32_t>(index_entry);
            if (resolved_loc != UINT32_MAX) {
              req_top_k_device_locs[occ] = static_cast<int32_t>(resolved_loc);
            }
          }
          break;
        }
        hash_pos = next_hash_slot(hash_pos, static_cast<int>(total_occurrences));
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    miss_workspace.counters[rid] = miss_count;
#ifdef HCU_KV_REPORT
    // Reserved tail, disjoint from the largest 7 x 2048 union and IO plan.
    // One writer per live request, no atomics on the per-token path.
    if (miss_workspace.metadata_stride >= 10*14336+16) {
      int* ctr = req_scratch_tokens + 10*14336;
      if constexpr (NUM_STEPS == 1) {
        ctr[0]++; ctr[1]+=miss_count; ctr[2]+=union_hit_count;
      }
#ifdef HCU_HISPARSE_REUSE
      if constexpr (NUM_STEPS == 7) {
        ctr[3]++; ctr[4]+=miss_count; ctr[5]+=union_hit_count;
      }
#endif
    }
#endif
#ifdef HCU_L2_KV
    int* row=miss_workspace.shared+rid*L2_WORDS;
    int layer=miss_workspace.layer;
    row[1]+=miss_count;
    row[40+layer]+=miss_count;
#ifdef HCU_L2_FIXED
    for(int j=0;j<12;++j) row[16+j]=L2_N/12+(j<L2_N%12);
#else
#ifdef HCU_HS_BUDGET
    // Read hit totals after the IO CTAs finish (in the next gather).
    // Avoid concurrent reads here; the per-layer score is updated there.
    (void)layer;
#else
    row[4+layer]=(7*row[4+layer]+miss_count+4)/8;
#endif
    int sum=0;
    for(int j=0;j<12;++j) sum+=row[4+j]+64;
    for(int j=0;j<12;++j) {
      row[16+j]=L2_N*(row[4+j]+64)/sum;
    }
#endif
#endif
    if constexpr (RecordMissPlan) {
      miss_count_out[bid] = miss_count;
    }
#if !defined(HCU_L2_KV) && !defined(HCU_HS_PACK)
    *req_work_count = 0;
#endif
    *req_union_hit_count = 0;
    *req_scratch_generation =
        static_cast<int32_t>(static_cast<uint32_t>(scratch_epoch) | (s_hash_degraded != 0 ? HASH_DEGRADED_FLAG : 0));
    const int32_t next_cursor =
        miss_count > 0 ? (clock_cursor + min(miss_count, HOT_BUFFER_SIZE)) % HOT_BUFFER_SIZE : clock_cursor;
    cache_state.ring_state[rid] = RingState::pack(cache_epoch, next_cursor);
  }
}

template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    int ITEM_SIZE_BYTES,
    int NUM_STEPS,
    bool RecordMissPlan,
    bool USE_PDL>
void load_cache_to_device_buffer_spec(
    tvm::ffi::TensorView top_k_tokens,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView device_buffer_locs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView top_k_device_locs,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView cache_index,
    tvm::ffi::TensorView cache_policy,
    tvm::ffi::TensorView scratch_locs,
    tvm::ffi::TensorView scratch_state,
    tvm::ffi::TensorView num_real_reqs,
    int64_t page_size,
    tvm::ffi::TensorView miss_src_out,
    tvm::ffi::TensorView miss_dst_out,
    tvm::ffi::TensorView miss_count_out
#ifdef HCU_L2_KV
    , tvm::ffi::TensorView shared_kv, int64_t ordinal
#endif
    ) {
  using namespace host;

  static_assert(NUM_STEPS >= 1 && NUM_STEPS <= 8, "HiSparse speculative swap requires 1-8 steps.");
  static_assert(NUM_TOP_K >= 1024, "HiSparse speculative swap requires top_k >= 1024.");
  static_assert(NUM_STEPS * NUM_TOP_K <= 16384, "HiSparse speculative swap supports at most 16384 occurrences.");

  const int64_t bs = top_k_tokens.shape()[0];
  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  RuntimeCheck(top_k_tokens.ndim() == 3, "speculative top_k_tokens must have shape [batch, steps, top_k].");
  RuntimeCheck(top_k_device_locs.ndim() == 3, "speculative output must have shape [batch, steps, top_k].");
  RuntimeCheck(top_k_tokens.shape()[1] == NUM_STEPS, "top_k_tokens step dimension mismatch.");
  RuntimeCheck(top_k_tokens.shape()[2] == NUM_TOP_K, "top_k_tokens top-k dimension mismatch.");
  RuntimeCheck(
      cache_index.ndim() == 3 && cache_index.shape()[1] == 2,
      "speculative cache_index must have shape [num_requests, 2, hash_size].");
  const int64_t ring_hash_size = cache_index.shape()[2];
  RuntimeCheck(
      ring_hash_size > 0 && (ring_hash_size & (ring_hash_size - 1)) == 0, "ring hash capacity must be a power of two.");
#ifdef HCU_HISPARSE_SHARED_SCRATCH
  RuntimeCheck(
      scratch_locs.ndim() == 2 && scratch_locs.shape()[0] >= bs && scratch_locs.shape()[1] > 0,
      "shared scratch_locs must have shape [>= batch, scratch_capacity].");
  const int64_t num_request_slots = cache_index.shape()[0];
#else
  RuntimeCheck(
      scratch_locs.ndim() == 2 && scratch_locs.shape()[1] > 0,
      "speculative scratch_locs must have shape [num_requests, scratch_capacity].");
  const int64_t num_request_slots = scratch_locs.shape()[0];
  RuntimeCheck(
      cache_index.shape()[0] >= num_request_slots,
      "speculative cache_index request capacity is smaller than scratch_locs.");
#endif
  RuntimeCheck(
      cache_policy.ndim() == 2 && cache_policy.shape()[0] >= num_request_slots + 1 &&
          cache_policy.shape()[1] >= HOT_BUFFER_SIZE,
      "speculative cache_policy must contain one CLOCK control row and one reference-epoch row per request.");
  RuntimeCheck(
      scratch_state.ndim() == 2 && scratch_state.shape()[0] >= num_request_slots + 1 &&
          scratch_state.shape()[1] >= 4 * num_request_slots && scratch_state.shape()[1] >= 5 * total_occurrences,
      "speculative scratch_state must contain one counter row and one miss-metadata row per request.");
  RuntimeCheck(scratch_state.strides()[0] % 2 == 0, "speculative scratch metadata stride must be 64-bit aligned.");

  const int64_t host_stride = host_cache_locs.shape()[1];
  RuntimeCheck(
      host_stride <= PackedRingEntry<HOT_BUFFER_SIZE>::TOKEN_CAPACITY,
      "speculative packed ring metadata supports sequence lengths up to ",
      PackedRingEntry<HOT_BUFFER_SIZE>::TOKEN_CAPACITY,
      ", got ",
      host_stride);
  const int64_t buffer_stride_0 = device_buffer_tokens.strides()[0];
  const int64_t top_k_tokens_stride = top_k_tokens.strides()[0];
  const int64_t top_k_device_locs_stride = top_k_device_locs.strides()[0];
  const int64_t cache_index_stride_0 = cache_index.strides()[0];
  const int64_t cache_index_stride_1 = cache_index.strides()[1];
  const int64_t cache_policy_stride_0 = cache_policy.strides()[0];
  const int64_t scratch_stride_0 = scratch_locs.strides()[0];
  const int64_t scratch_state_stride_0 = scratch_state.strides()[0];
  int64_t* const miss_src_ptr = RecordMissPlan ? static_cast<int64_t*>(miss_src_out.data_ptr()) : nullptr;
  int32_t* const miss_dst_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_dst_out.data_ptr()) : nullptr;
  int32_t* const miss_count_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_count_out.data_ptr()) : nullptr;
  const int64_t plan_stride = RecordMissPlan ? miss_src_out.strides()[0] : 0;
  if constexpr (RecordMissPlan) {
    RuntimeCheck(
        miss_src_out.ndim() == 2 && miss_src_out.shape()[0] >= bs && miss_src_out.shape()[1] >= total_occurrences,
        "speculative miss_src must have shape [batch, >= steps * top_k].");
    RuntimeCheck(
        miss_dst_out.ndim() == 2 && miss_dst_out.shape()[0] >= bs && miss_dst_out.shape()[1] >= total_occurrences,
        "speculative miss_dst must have shape [batch, >= steps * top_k].");
    RuntimeCheck(
        miss_count_out.ndim() == 1 && miss_count_out.shape()[0] >= bs,
        "speculative miss_count must have shape [batch].");
    RuntimeCheck(miss_dst_out.strides()[0] == plan_stride, "speculative miss_src/miss_dst row strides differ.");
  }

  // Preserve the device kernels' independent restrict-qualified views while
  // exposing only four packed tensors through FFI. Row 0 is the control
  // plane; request-owned rows begin at row 1.
  auto* cache_index_ptr = static_cast<int64_t*>(cache_index.data_ptr());
  auto* cache_policy_ptr = static_cast<int32_t*>(cache_policy.data_ptr());
  auto* scratch_state_ptr = static_cast<int32_t*>(scratch_state.data_ptr());
  const SpecCacheState cache_state{
      cache_index_ptr,
      cache_index_ptr + cache_index_stride_1,
      cache_policy_ptr,
      cache_policy_ptr + cache_policy_stride_0,
      cache_index_stride_0,
      ring_hash_size,
      cache_policy_stride_0};
  const SpecMissWorkspace miss_workspace{
      static_cast<int32_t*>(scratch_locs.data_ptr()),
      scratch_state_ptr + scratch_state_stride_0,
      scratch_state_ptr,
      scratch_stride_0,
      scratch_state_stride_0,
      num_request_slots
#ifdef HCU_L2_KV
      ,static_cast<int32_t*>(shared_kv.data_ptr()),static_cast<int32_t>(ordinal)
#endif
      };
#ifdef HCU_L2_KV
  static_assert(NUM_STEPS==7 && NUM_TOP_K==2048 && ITEM_SIZE_BYTES==656 && !RecordMissPlan);
  RuntimeCheck(ordinal>=0 && ordinal<12 && shared_kv.ndim()==2 &&
               shared_kv.shape()[0]>=num_request_slots && shared_kv.shape()[1]==L2_WORDS &&
               shared_kv.strides()[0]==L2_WORDS && shared_kv.strides()[1]==1 &&
               scratch_state_stride_0>=10*total_occurrences,"invalid L2 layout");
#endif
  auto cuda_device = SymbolicDevice{};
  cuda_device.set_options<kDLCUDA>();
  TensorMatcher({bs}).with_dtype<int64_t>().with_device(cuda_device).verify(req_pool_indices);
  TensorMatcher({bs * NUM_STEPS}).with_dtype<int32_t>().with_device(cuda_device).verify(seq_lens);
  const auto device = cuda_device.unwrap();
  const void* const host_cache_k_ptr = runtime::get_device_accessible_ptr(host_cache_k);

  const uint32_t tiles = static_cast<uint32_t>((total_occurrences + BLOCK_SIZE - 1) / BLOCK_SIZE);
#if defined(HCU_HISPARSE_IO_OVERLAP)
  constexpr bool wide = BLOCK_SIZE == 64 &&
                        (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                        NUM_STEPS == 7 && NUM_TOP_K == 2048 && ITEM_SIZE_BYTES == 656;
#ifdef HCU_HS_MAP
  // 256 waves x 8 lanes per step = 2048 positions, 56 / 64 lanes used.
  // The identical position in each subsequent step has the same wave id.
  static_assert(HCU_HS_MAP==256 || HCU_HS_MAP==512 || HCU_HS_MAP==1024);
  const uint32_t gather_tiles = wide ? HCU_HS_MAP : tiles;
#else
  const uint32_t gather_tiles = wide && bs == 1 ? 768 : tiles;
#endif
#else
  const uint32_t gather_tiles = tiles;
#endif
  LaunchKernel(dim3(static_cast<uint32_t>(bs), gather_tiles), BLOCK_SIZE, device)(
      load_cache_to_device_buffer_spec_gather_kernel<
          BLOCK_SIZE,
          NUM_TOP_K,
          HOT_BUFFER_SIZE,
          ITEM_SIZE_BYTES,
          NUM_STEPS,
          RecordMissPlan>,
      static_cast<const int32_t*>(top_k_tokens.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      static_cast<const int64_t*>(host_cache_locs.data_ptr()),
      static_cast<int32_t*>(device_buffer_locs.data_ptr()),
      host_cache_k_ptr,
      device_buffer_k.data_ptr(),
      static_cast<int32_t*>(top_k_device_locs.data_ptr()),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      cache_state,
      miss_workspace,
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      miss_src_ptr,
      miss_dst_ptr,
      miss_count_ptr,
      buffer_stride_0,
      host_stride,
      top_k_tokens_stride,
      top_k_device_locs_stride,
      plan_stride,
      page_size);

  uint32_t commit_tiles = 1;
#if defined(HCU_HISPARSE_IO_OVERLAP)
  if constexpr (NUM_STEPS == 7 && NUM_TOP_K == 2048 &&
                (HOT_BUFFER_SIZE == 4096 || HOT_BUFFER_SIZE == 8192 || HOT_BUFFER_SIZE == 16384) &&
                ITEM_SIZE_BYTES == 656 && !RecordMissPlan) {
    if (scratch_state_stride_0 >= total_occurrences * 8) {
#ifdef HCU_HS_CTA
      commit_tiles = 1 + HCU_HS_CTA;
#else
      commit_tiles = 25;
#endif
    }
  }
#endif
  LaunchKernel(dim3(static_cast<uint32_t>(bs), commit_tiles), 512, device)
      .enable_pdl(USE_PDL)(
          load_cache_to_device_buffer_spec_commit_kernel<
              NUM_TOP_K,
              HOT_BUFFER_SIZE,
              ITEM_SIZE_BYTES,
              NUM_STEPS,
              RecordMissPlan,
              USE_PDL>,
          static_cast<const int32_t*>(top_k_tokens.data_ptr()),
          static_cast<int32_t*>(top_k_device_locs.data_ptr()),
          static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
          static_cast<int32_t*>(device_buffer_locs.data_ptr()),
          static_cast<const int64_t*>(host_cache_locs.data_ptr()),
          host_cache_k_ptr,
          device_buffer_k.data_ptr(),
          static_cast<const int64_t*>(req_pool_indices.data_ptr()),
          cache_state,
          miss_workspace,
          static_cast<const int32_t*>(num_real_reqs.data_ptr()),
          miss_src_ptr,
          miss_dst_ptr,
          miss_count_ptr,
          top_k_tokens_stride,
          top_k_device_locs_stride,
          buffer_stride_0,
          host_stride,
          plan_stride);
#ifdef HCU_L2_KV
#ifdef HCU_HS_BUDGET
  LaunchKernel(dim3(static_cast<uint32_t>(bs),(HCU_HS_BUDGET+3)/4),256,device)(
#else
  LaunchKernel(dim3(static_cast<uint32_t>(bs),64),256,device)(
#endif
      l2_store_victims,miss_workspace,static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),device_buffer_k.data_ptr());
#endif
}

}  // namespace sglang
