// Adapted from S3 indexer.hip. Sampling changes cost only, never the result.
#include "common.h"
#include <cstdlib>
#include <type_traits>

namespace {
// A trace of a collect launch alone cannot distinguish shortlist-only rows.
__device__ unsigned long long histogram_rows[2];
__device__ unsigned long long radix_pass_rows[5];
__device__ unsigned long long pivot_rows;
__device__ unsigned long long shortlist_rows;
#if RSI_TOPK_BASELINE
#define COLLECT_KERNEL w3_topk_collect
#define BASELINE_SELECTOR 1
#else
#define COLLECT_KERNEL w3_topk_collect_histogram
#define BASELINE_SELECTOR 0
#endif

constexpr u32 K = 2048, CAP = 6144, SAMPLE = 4096;
constexpr int ITEMS = CAP / 512;
struct Rows {
    const float *scores;
    const int *lengths, *starts, *offsets, *requests, *pages;
    int *out, *raw;
    u32 *count, *scratch;
    int64_t stride, page_stride;
    u32 width, page_rows, page_cols, page_size, mode, split, pitch;

    DEV u32 start(u32 r) const { return starts ? u32(starts[r]) : 0; }
    DEV u32 length(u32 r) const {
        u32 n = lengths[r], s = start(r);
        return s <= width && n <= width - s ? n : 0;
    }
    DEV void emit(u32 r, u32 slot, int id) const {
        const size_t at = size_t(r) * K + slot;
        if (raw) raw[at] = id;
        int64_t mapped = id;
        if (id >= 0 && mode) {
            u32 req = requests ? u32(requests[r]) : r;
            u32 col = u32(id) / page_size;
            int pg = req < page_rows && col < page_cols
                         ? pages[size_t(req) * page_stride + col] : -1;
            mapped = mode == 2 ? int64_t(pg) : int64_t(pg) * page_size + id % page_size;
        } else if (id >= 0 && offsets) {
            mapped += offsets[r];
        }
        out[at] = mapped >= 0 && mapped <= INT_MAX ? int(mapped) : -1;
    }
};

DEV u32 key(float x) {
    u32 v = x == 0 ? 0 : __float_as_uint(x);
    if (v == 0xff800000u) return 0;
    if ((v & 0x7fffffffu) > 0x7f800000u) return 1;  // NaNs last, zero reserved
    return v ^ (int(v) < 0 ? ~0u : 0x80000000u);
}

template <int W> DEV u32 reduce(u32 v, int bit, u32 *s) {
    s += (bit & 1) * W;
#pragma unroll
    for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
    if ((threadIdx.x & 63) == 0) s[threadIdx.x / 64] = v;
    __syncthreads();
    u32 total = 0;
#pragma unroll
    for (int i = 0; i < W; ++i) total += s[i];
    return total;
}

DEV u32 prefix(u32 v) {
#pragma unroll
    for (u32 d = 1; d < 64; d <<= 1) {
        u32 prev = __shfl_up(v, d, 64);
        if ((threadIdx.x & 63) >= d) v += prev;
    }
    return v;
}

DEV u32 pack_mask(float threshold, bool all, float4 v, u32 valid) {
    u32 mask = all ? valid : valid & (u32(v.x >= threshold) | (u32(v.y >= threshold) << 1) |
                                     (u32(v.z >= threshold) << 2) | (u32(v.w >= threshold) << 3));
    if (all || threshold == -INFINITY) {
        mask &= u32(v.x != -INFINITY) | (u32(v.y != -INFINITY) << 1) |
                (u32(v.z != -INFINITY) << 2) | (u32(v.w != -INFINITY) << 3);
    }
    return mask;
}

// One allocation per nonempty wave. Use a scalar prologue/tail ONLY for
// boundary packs, even when the first logical score is unaligned.
template <u32 Step = 1, class Entry>
DEV bool append(Entry *buf, u32 *counter, float threshold, bool all, u32 base, float4 v, u32 valid) {
    // Sparse packs usually have at most one hit. Count those lanes with
    // one ballot, and pay for additional ballots only for multi-hit packs.
    const u32 mask = pack_mask(threshold, all, v, valid);
    unsigned long long live = __ballot(mask != 0);
    if (!live) return false;
    u32 lane = threadIdx.x & 63, count = __popc(mask);
    unsigned long long lower = (1ull << lane) - 1;
    if constexpr (std::is_same_v<Entry, u32>) {
        if (__any(count > 1)) {
            unsigned long long hits[4];
            u32 total = 0;
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                hits[j] = __ballot((mask >> j) & 1);
                total += __popcll(hits[j]);
            }
            const u32 start = !lane ? atomicAdd(counter, total) : 0;
            u32 first = __shfl(start, 0, 64);
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                const u32 pos = first + __popcll(hits[j] & lower);
                if (((mask >> j) & 1) && pos < CAP) buf[pos] = base + j * Step;
                first += __popcll(hits[j]);
            }
            return first >= CAP;
        }
    }
    u32 total = __popcll(live), rank = __popcll(live & lower);
    if (!std::is_same_v<Entry, u32> && __any(count > 1)) {
#pragma unroll
        for (u32 j = 2; j <= 4; ++j) {
            unsigned long long more = __ballot(count >= j);
            total += __popcll(more);
            rank += __popcll(more & lower);
        }
    }
    u32 at = !lane ? atomicAdd(counter, total) : 0;
    const u32 first = __shfl(at, 0, 64);
    u32 pos = first + rank;
    if (mask && pos < CAP) {
        float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (((mask >> j) & 1) && pos < CAP) {
                if constexpr (std::is_same_v<Entry, u32>) buf[pos++] = base + j * Step;
                else buf[pos++] = make_uint2(key(a[j]), base + j * Step);
            }
        }
    }
    return first + total >= CAP;
}

DEV u32 refine_sample(const u32 (&sample)[16], u32 cut, u32 rank, u32 &ge, u32 *hist) {
    const u32 lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    u32 mask = 0xfffff000u;
#pragma unroll 1
    for (int shift = 6; shift >= 0; shift -= 6) {
        u32 hits = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 k = sample[j];
            auto match = __ballot((k & mask) == cut);
#pragma unroll
            for (int b = 0; b < 6; ++b) {
                auto ones = __ballot((k >> (shift + b)) & 1u);
                match &= (((63 - lane) >> b) & 1u) ? ones : ~ones;
            }
            hits += __popcll(match);
            if ((j & 1) && j != 15) __builtin_amdgcn_sched_barrier(0);
        }
        hist[wave * 64 + lane] = hits;
        __syncthreads();
        const u32 total = hist[lane] + hist[64 + lane] + hist[128 + lane] + hist[192 + lane];
        const u32 incl = prefix(total);
        const int winner = __ffsll(__ballot(incl >= rank)) - 1;
        const u32 before = __shfl(incl - total, winner, 64);
        ge -= __shfl(incl, 63, 64) - __shfl(incl, winner, 64);
        rank -= before;
        cut |= (63u - winner) << shift;
        mask |= 63u << shift;
        __syncthreads();
    }
    return cut;
}

template <int SampleMode, bool Segmented>
DEV u32 sample_key(const float *x, u32 n, u32 *sums, bool &dense) {
    u32 t = threadIdx.x;
    u32 sample[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if constexpr (SampleMode == 0) {
            sample[j] = key(x[(uint64_t(j) * n >> 4) + t]);
        } else {
            // Each wave reads one contiguous 64-column strip. n > CAP
            // guarantees at least 96 columns per stratum, including the last.
            const u32 s = 4 * j + (t >> 6);
            const u32 base = SampleMode == 1 ? (uint64_t(s) * n >> 6)
                                             : (uint64_t(2 * s + 1) * n >> 7) - 32;
            sample[j] = key(x[base + (t & 63)]);
        }
    }
    // 56th sample at 256K as in S3. Use more precision for narrow distributions.
    u32 rank = (3584u * SAMPLE + n - 1) / n;
    u32 pivot = 0, ge = SAMPLE, above = 0;
#pragma unroll 1
    for (int bit = 31; bit >= 12; --bit) {
        u32 probe = pivot | (1u << bit), hits = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) hits += sample[j] >= probe;
        const u32 total = reduce<4>(hits, bit, sums);
        if (total >= rank) {
            pivot = probe;
            ge = total;
        } else {
            above = total;
        }
    }
    if constexpr (Segmented) {
        if (uint64_t(ge) * n > CAP * SAMPLE && pivot > 1) {
            __shared__ u32 hist[256];
            pivot = refine_sample(sample, pivot, rank - above, ge, hist);
            dense = uint64_t(ge) * n > CAP * SAMPLE;
        }
    }
    return pivot;
}

struct PivotMaps {
    u32 *gt, *eq;
    uint2 *counts;
    u32 pitch;
};

DEV u32 part_span(u32 n, u32 split) {
    return ((n + 63) / 64 + split - 1) / split * 64;
}

template <bool Segmented>
DEV void filter_maps(Rows p, PivotMaps maps, u32 r, u32 part, const float *x, u32 n,
                     uint2 *buf, u32 *counter, float threshold, bool all, u32 *sums, float pivot) {
    const u32 t = threadIdx.x, w = t / 64, lane = t & 63;
    const u32 span = part_span(n, p.split);
    const u32 begin = part * span, end = min(n, begin + span);
    const bool valid_pivot = key(pivot) > 1;
    u32 gt = 0, eq = 0;
    for (u32 base = begin + w * 256; base < end; base += 1024) {
        float4 v = {};
        u32 valid = 0;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            u32 first = base + j * 64;
            u32 i = first + lane;
            float value = i < end ? x[i] : -INFINITY;
            if (j == 0) v.x = value;
            if (j == 1) v.y = value;
            if (j == 2) v.z = value;
            if (j == 3) v.w = value;
            valid |= u32(i < end && (!Segmented || value > pivot)) << j;
            auto greater = __ballot(valid_pivot && value > pivot);
            auto equal = __ballot(valid_pivot && value == pivot);
            gt += __popcll(greater);
            eq += __popcll(equal);
            if (!lane && first < end) {
                size_t at = size_t(r) * maps.pitch + first / 32;
                maps.gt[at] = u32(greater);
                maps.gt[at + 1] = u32(greater >> 32);
                maps.eq[at] = u32(equal);
                maps.eq[at + 1] = u32(equal >> 32);
            }
        }
        append<64>(buf, counter, threshold, all, base + lane, v, valid);
    }
    __syncthreads();
    if (!lane) {
        sums[w] = gt;
        sums[4 + w] = eq;
    }
    __syncthreads();
    if (!t) {
        maps.counts[size_t(r) * p.split + part] =
            make_uint2(sums[0] + sums[1] + sums[2] + sums[3],
                       sums[4] + sums[5] + sums[6] + sums[7]);
    }
}

template <bool FilterPivot, int SampleMode, bool Segmented = false>
DEV void filter(Rows p, PivotMaps maps) {
    u32 r = blockIdx.x / p.split, part = blockIdx.x % p.split;
    u32 t = threadIdx.x, n = p.length(r);
    if (n <= CAP) {
        if (!part && !t) p.count[r] = n;
        return;
    }
    const float *x = p.scores + size_t(r) * p.stride + p.start(r);
    __shared__ u32 sums[8], local;
    if (!t) local = 0;
    bool dense = false;
    u32 pivot = sample_key<SampleMode, Segmented>(x, n, sums, dense);
    // Undo the monotone key once, before scanning. Rounding down the
    // -infinity bucket can yield a NaN encoding. Only pivot 0 admits NaNs.
    float threshold = pivot <= 0x007fffffu ? -INFINITY :
                      __uint_as_float(pivot ^ (pivot >> 31 ? 0x80000000u : ~0u));
    auto *buf = reinterpret_cast<uint2 *>(p.scratch + size_t(r) * p.pitch);
    u32 *counter = p.split == 1 ? &local : p.count + r;
    if (FilterPivot || dense) {
        filter_maps<Segmented>(p, maps, r, part, x, n, buf, counter, threshold, pivot == 0, sums,
                    Segmented ? threshold : x[n / 2]);
        if (p.split == 1 && !t) p.count[r] = local;
        return;
    }
    __shared__ u32 staged[Segmented ? CAP : 1];
    if constexpr (Segmented) {
        if (!part && !t) maps.counts[size_t(r) * p.split] = make_uint2(UINT_MAX, 0);
    }
    u32 head = (0u - u32(uintptr_t(x) >> 2)) & 3, packs = (n - head) / 4;
    bool full = false;
    u32 excess = 0;
    for (u32 i = part * 256 + t; i < packs; i += p.split * 256) {
        float4 v = reinterpret_cast<const float4 *>(x + head)[i];
        if constexpr (Segmented) {
            if (full) excess += __popc(pack_mask(threshold, pivot == 0, v, 15));
            else full = append(staged, &local, threshold, pivot == 0, head + i * 4, v, 15);
        } else
            append(buf, counter, threshold, pivot == 0, head + i * 4, v, 15);
    }
    u32 tail = head + 4 * packs;
    if (!part && t < 64 && (head || tail != n)) {
        u32 id = t < head ? t : tail + t - head;
        float4 v = {};
        if (id < n) v.x = x[id];
        if constexpr (Segmented)
            append(staged, &local, threshold, pivot == 0, id, v, id < n);
        else
            append(buf, counter, threshold, pivot == 0, id, v, id < n);
    }
    if constexpr (Segmented) {
        if (__any(excess != 0)) {
            const u32 sum = prefix(excess);
            if ((t & 63) == 63) atomicAdd(&local, sum);
        }
        __syncthreads();
        if (!t) sums[0] = p.split == 1 ? 0 : atomicAdd(p.count + r, local);
        if (!t && p.split == 1) p.count[r] = local;
        __syncthreads();
        const u32 first = sums[0];
        if (first + local > CAP) return;
        for (u32 j = t; j < local; j += 256) {
            const u32 id = staged[j];
            buf[first + j] = make_uint2(key(x[id]), id);
        }
    } else if (p.split == 1) {
        __syncthreads();
        if (!t) p.count[r] = local;
    }
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter(Rows p) {
    filter<false, 0>(p, {});
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter_64x64(Rows p) {
    filter<false, 1>(p, {});
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter_64x64_mid(Rows p) {
    filter<false, 2>(p, {});
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter_pivot(Rows p, PivotMaps maps) {
    filter<true, 0>(p, maps);
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter_pivot_64x64(Rows p, PivotMaps maps) {
    filter<true, 1>(p, maps);
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_filter_pivot_64x64_mid(Rows p, PivotMaps maps) {
    filter<true, 2>(p, maps);
}

template <int Mode>
__global__ __launch_bounds__(256) void w3_topk_filter_segmented(Rows p, PivotMaps maps) {
    filter<false, Mode, true>(p, maps);
}

// Exact radix selection. On the fast path all 12 pairs stay in registers.
// In the slow path read the original values, never a truncated shortlist.
template <bool Full, bool SkipCommon = false>
DEV void select(const float *x, u32 n, u32 count, u32 *bits, u32 *sums) {
    const u32 t = threadIdx.x;
    uint2 a[ITEMS];
    if constexpr (!Full) {
#pragma unroll
        for (u32 j = 0; j < ITEMS; ++j) {
            u32 i = t + j * 512;
            a[j] = i >= count ? make_uint2(0, n)
                   : n <= CAP ? make_uint2(key(x[i]), i)
                              : reinterpret_cast<const uint2 *>(bits)[i];
        }
    }
    u32 cut = 0, size = 0;
    int high = 31;
    if constexpr (SkipCommon) {
        const u32 ref = n <= CAP ? key(x[0]) : bits[0];
        u32 diff = 0;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j)
            if (a[j].y < n) diff |= ref ^ a[j].x;
#pragma unroll
        for (int d = 32; d; d >>= 1) diff |= __shfl_xor(diff, d, 64);
        if (!(t & 63)) sums[t / 64] = diff;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) diff |= sums[j];
        high = 31 - __clz(diff | 1u);
        cut = ref & (~0u << high << 1);
        if (cut) size = count;
        __syncthreads();
    }
#pragma unroll 1
    for (int bit = high; bit >= 0; --bit) {
        u32 probe = cut | (1u << bit), hits = 0;
        if constexpr (Full) {
            for (u32 i = t; i < n; i += 512) hits += key(x[i]) >= probe;
        } else {
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) hits += a[j].x >= probe;
        }
        u32 total = reduce<8>(hits, bit, sums);
        if (total >= K) { cut = probe; size = total; }
        if (total == K) break;
    }
    u32 last = n - 1;
    if (size > K) {
        __syncthreads();
        u32 low = 0;
#pragma unroll 1
        for (int bit = 31 - __clz(n); bit >= 0; --bit) {
            u32 mid = low | (1u << bit), hits = 0;
            if constexpr (Full) {
                for (u32 i = t; i < n; i += 512) {
                    u32 k = key(x[i]);
                    hits += k > cut || (k == cut && i < mid);
                }
            } else {
#pragma unroll
                for (int j = 0; j < ITEMS; ++j)
                    hits += a[j].x > cut || (a[j].x == cut && a[j].y < mid);
            }
            if (reduce<8>(hits, bit, sums) < K) low = mid;
        }
        last = low;
    }
    __syncthreads();
    for (u32 i = t; i < (SkipCommon ? (n + 63) / 64 * 2 : (n + 31) / 32); i += 512) bits[i] = 0;
    __syncthreads();
    if constexpr (Full) {
        for (u32 i = t; i < n; i += 512) {
            u32 k = key(x[i]);
            if (k && (k > cut || (k == cut && i <= last))) atomicOr(bits + i / 32, 1u << (i % 32));
        }
    } else {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            u32 i = a[j].y;
            if (a[j].x && (a[j].x > cut || (a[j].x == cut && i <= last)))
                atomicOr(bits + i / 32, 1u << (i % 32));
        }
    }
}

// Cold path only. Select one key byte per scan, carrying the residual
// one-based rank within the selected bucket. No assumptions about the sample.
// Eight wave-private histograms, reused as the tie scan's wave totals.
DEV void select_long(const float *x, u32 n, u32 *bits, u32 *hist, u32 *sums) {
    const u32 t = threadIdx.x, w = t / 64, lane = t & 63;
    const u32 span = ((n + 511) / 512) * 64;
    const u32 begin = w * span, end = min(n, begin + span);
    const u32 pivot = key(x[n / 2]);
    u32 cut = 0, mask = 0, need = K, equal = 0, before = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (u32 j = t; j < 2048; j += 512) hist[j] = 0;
        __syncthreads();
        u32 gt = 0, eq = 0;
        for (u32 base = begin; base < end; base += 64) {
            u32 i = base + lane;
            u32 k = i < end ? key(x[i]) : 0;
            if (shift == 24) {
                gt += k > pivot;
                eq += k == pivot && k != 0;
            }
            bool hit = i < end && (k & mask) == cut;
            u32 bin = (k >> shift) & 255;
            // Collapse the common exponent / all-tie case into one update.
            u32 first = __shfl(bin, 0, 64);
            auto same = __ballot(hit && bin == first);
            if (!lane && same) atomicAdd(hist + w * 256 + first, u32(__popcll(same)));
            if (hit && bin != first) atomicAdd(hist + w * 256 + bin, 1u);
        }
        if (shift == 24) {
            gt = prefix(gt);
            eq = prefix(eq);
            if (lane == 63) {
                sums[w] = gt;
                sums[8 + w] = eq;
            }
            __syncthreads();
            gt = eq = 0;
#pragma unroll
            for (u32 j = 0; j < 8; ++j) {
                gt += sums[j];
                eq += sums[8 + j];
            }
            if (gt < K && K - gt <= eq) {
                cut = pivot;
                need = K - gt;
                equal = eq;
                for (u32 j = 0; j < w; ++j) before += sums[8 + j];
                break;
            }
        }
        __syncthreads();
        // Descending scan of 256 counts. Each lane owns one bin.
        u32 hits = 0, incl = 0;
        if (t < 256) {
#pragma unroll
            for (int j = 0; j < 8; ++j) hits += hist[j * 256 + 255 - t];
            incl = prefix(hits);
            if (lane == 63) sums[w] = incl;
        }
        __syncthreads();
        if (t < 256) {
            for (u32 j = 0; j < w; ++j) incl += sums[j];
            if (incl >= need && incl - hits < need) {
                sums[4] = 255 - t;
                sums[5] = need - (incl - hits);
                sums[6] = hits;
            }
        }
        __syncthreads();
        const u32 bin = sums[4];
        cut |= bin << shift;
        mask |= 255u << shift;
        need = sums[5];
        equal = sums[6];
        if (!shift || equal == need) {
            if (equal > need)
                for (u32 j = 0; j < w; ++j) before += hist[j * 256 + bin];
            break;
        }
        __syncthreads();
    }
    // Stable tie break by original column, irrespective of filter append order.
    // Each wave owns whole consecutive 64-bit words, including the padded tail.
    for (u32 base = begin; base < end; base += 64) {
        u32 i = base + lane, k = i < end ? key(x[i]) : 0;
        bool chosen = k && k >= cut;
        if (equal > need) {
            auto ties = __ballot(k == cut);
            u32 order = before + __popcll(ties & ((1ull << lane) - 1));
            chosen = k && (k > cut || (k == cut && order < need));
            before += __popcll(ties);
        }
        auto take = __ballot(chosen);
        if (!lane) {
            bits[base / 32] = u32(take);
            bits[base / 32 + 1] = u32(take >> 32);
        }
    }
}

constexpr u32 RADIX_BINS = 256, RADIX_PARTS = 32;
struct RadixState {
    u32 cut, need, kept, before[RADIX_PARTS];
};
constexpr u32 RADIX_HEADER = sizeof(RadixState) / sizeof(u32);

DEV bool needs_radix(Rows p, PivotMaps maps, u32 r) {
    const u32 count = p.count[r];
    if (count > CAP) return true;
    if (count >= K || p.length(r) <= CAP) return false;
    const uint2 *counts = maps.counts + size_t(r) * p.split;
    if (counts[0].x == UINT_MAX) return true;
    u32 total = count;
    for (u32 j = 0; j < p.split; ++j) total += counts[j].y;
    return total < K;
}

constexpr u32 HIST_STRIPES = 32, HIST_WORDS = RADIX_BINS / 2 * HIST_STRIPES;
constexpr u32 HIST_TILE = 49152;
static_assert(HIST_TILE < (1u << 16));

DEV void add_digit(u32 k, u32 mask, u32 cut, u32 shift, u32 *hist, u32 stripe) {
    if ((k & mask) == cut) {
        const u32 bin = (k >> shift) & 255;
        atomicAdd(hist + (bin >> 1) * HIST_STRIPES + stripe, 1u << ((bin & 1) * 16));
    }
}

DEV void radix_hist(const float *x, u32 begin, u32 end, u32 shift,
                    u32 cut, u32 *out, u32 *hist) {
    const u32 t = threadIdx.x, stripe = t % HIST_STRIPES;
    const u32 mask = 0xffffff00u << shift;
    u32 hits = 0;
    for (u32 base = begin; base < end; base += HIST_TILE) {
        const u32 stop = min(end, base + HIST_TILE);
#pragma unroll
        for (u32 j = t; j < HIST_WORDS; j += 256) hist[j] = 0;
        __syncthreads();
        const u32 head = (0u - u32(uintptr_t(x + base) >> 2)) & 3;
        const u32 first = min(stop, base + head), packs = (stop - first) / 4;
        for (u32 i = t; i < packs; i += 256) {
            const f4 v = reinterpret_cast<const f4 *>(x + first)[i];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                add_digit(key(v[j]), mask, cut, shift, hist, stripe);
        }
        const u32 edge = t < head ? base + t : first + packs * 4 + t - head;
        if (edge < stop) add_digit(key(x[edge]), mask, cut, shift, hist, stripe);
        __syncthreads();
        u32 pair = 0;
#pragma unroll
        for (u32 j = 0; j < HIST_STRIPES; j += 2)
            pair += hist[(t >> 1) * HIST_STRIPES + (stripe + j) % HIST_STRIPES];
        pair += __shfl_xor(pair, 1, 64);
        hits += (pair >> ((t & 1) * 16)) & 65535;
        if (stop < end) __syncthreads();
    }
    out[t] = hits;
}

struct RadixBucket {
    u32 bin, remaining, size, earlier_greater, earlier_equal;
};

DEV void radix_bucket(const u32 *in, u32 parts, u32 part, u32 need,
                      u32 *s, RadixBucket &bucket) {
    const u32 t = threadIdx.x, w = t >> 6, bin = 255 - t;
    u32 hits = 0, earlier = 0;
    for (u32 j = 0; j < parts; ++j) {
        const u32 n = in[j * RADIX_BINS + bin];
        hits += n;
        earlier += j < part ? n : 0;
    }
    u32 incl = prefix(hits), prior = prefix(earlier);
    if ((t & 63) == 63) {
        s[w] = incl;
        s[4 + w] = prior;
    }
    __syncthreads();
#pragma unroll
    for (u32 j = 0; j < 3; ++j) {
        incl += j < w ? s[j] : 0;
        prior += j < w ? s[4 + j] : 0;
    }
    if (incl >= need && incl - hits < need) {
        bucket = {bin, need - (incl - hits), hits, prior - earlier, earlier};
    }
    __syncthreads();
}

DEV void radix_ties(const float *x, u32 begin, u32 end, u32 cut, u32 need,
                    u32 before, u32 *bits, u32 *s) {
    const u32 t = threadIdx.x, w = t >> 6, lane = t & 63;
    for (u32 base = begin; base < end; base += 256) {
        const u32 i = base + t, k = i < end ? key(x[i]) : 0;
        const auto ties = __ballot(k == cut);
        if (!lane) s[w] = __popcll(ties);
        __syncthreads();
        u32 order = before + __popcll(ties & ((1ull << lane) - 1));
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            order += j < w ? s[j] : 0;
            before += s[j];
        }
        const auto chosen = __ballot(k && (k > cut || (k == cut && order < need)));
        if (!lane && i < end) {
            bits[i / 32] = u32(chosen);
            bits[i / 32 + 1] = u32(chosen >> 32);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void w3_topk_radix_segmented(
        Rows p, PivotMaps maps, u32 parts, u32 pass, bool trace) {
    const u32 r = blockIdx.x / parts, part = blockIdx.x % parts;
    if (!needs_radix(p, maps, r)) return;
    const u32 t = threadIdx.x, n = p.length(r);
    const u32 span = part_span(n, parts), begin = part * span, end = min(n, begin + span);
    const float *x = p.scores + size_t(r) * p.stride + p.start(r);
    const size_t offset = size_t(r) * maps.pitch;
    u32 *src = ((pass & 1) ? maps.gt : maps.eq) + offset;
    u32 *dst = ((pass & 1) ? maps.eq : maps.gt) + offset;
    const auto *in = reinterpret_cast<const RadixState *>(src);
    auto *out = reinterpret_cast<RadixState *>(dst);
    u32 *bits = p.scratch + size_t(r) * p.pitch;
    if (pass && in->kept) {
        if (!part && !t) out->kept = in->kept;
        return;
    }
    if (trace && !part && !t) atomicAdd(radix_pass_rows + pass, 1ULL);
    __shared__ u32 hist[HIST_WORDS], s[8], next;
    __shared__ RadixBucket bucket;
    u32 cut = 0, need = K, before = 0;
    if (pass) {
        const u32 *bins = parts == 1 ? bits : src + RADIX_HEADER;
        radix_bucket(bins, parts, part, in->need, s, bucket);
        cut = in->cut | (bucket.bin << (32 - pass * 8));
        need = bucket.remaining;
        before = in->before[part] + bucket.earlier_greater;
        const u32 count = K - need + bucket.size;
        if (count <= CAP) {
            if (!part && !t) out->kept = count;
            if (!t) next = before + bucket.earlier_equal;
            __syncthreads();
            if (begin >= end) return;
            auto *pairs = reinterpret_cast<uint2 *>(bits);
            const u32 head = (0u - u32(uintptr_t(x) >> 2)) & 3;
            const u32 first = min(end, begin + head), packs = (end - first) / 4;
            const float threshold = cut <= 0x007fffffu ? -INFINITY :
                __uint_as_float(cut ^ (cut >> 31 ? 0x80000000u : ~0u));
            for (u32 i = t; i < packs; i += 256) {
                const float4 v = reinterpret_cast<const float4 *>(x + first)[i];
                append(pairs, &next, threshold, cut <= 1, first + i * 4, v, 15);
            }
            if (t < 64) {
                const u32 id = t < head ? begin + t : first + packs * 4 + t - head;
                float4 v = {};
                if (id < end) v.x = x[id];
                append(pairs, &next, threshold, cut <= 1, id, v, id < end);
            }
            return;
        }
        if (pass == 4) {
            if (!part && !t) out->kept = 0;
            radix_ties(x, begin, end, cut, need, bucket.earlier_equal, bits, s);
            return;
        }
    }
    if (!t) {
        out->before[part] = before;
        if (!part) {
            out->cut = cut;
            out->need = need;
            out->kept = 0;
        }
    }
    u32 *bins = parts == 1 ? bits : dst + RADIX_HEADER + part * RADIX_BINS;
    radix_hist(x, begin, end, 24 - pass * 8, cut, bins, hist);
}

DEV u32 id_slot(u32 i) {
    return i ^ ((i >> 5) & 31);
}

DEV bool emit_pivot(Rows p, PivotMaps maps, u32 r, u32 n, u32 *sums, u32 *ids) {
    const u32 w = threadIdx.x / 64, lane = threadIdx.x & 63;
    const u32 parts = (p.split + 7) / 8, first = w * parts;
    const u32 last = min(first + parts, p.split);
    u32 gt = 0, eq = 0;
    for (u32 part = first; part < last; ++part) {
        uint2 count = maps.counts[size_t(r) * p.split + part];
        gt += count.x;
        eq += count.y;
    }
    if (!lane) {
        sums[w] = gt;
        sums[8 + w] = eq;
    }
    __syncthreads();
    u32 total_gt = 0, total_eq = 0, before_gt = 0, before_eq = 0;
#pragma unroll
    for (u32 j = 0; j < 8; ++j) {
        total_gt += sums[j];
        total_eq += sums[8 + j];
        if (j < w) {
            before_gt += sums[j];
            before_eq += sums[8 + j];
        }
    }
    if (total_gt >= K || total_gt + total_eq < K) return false;
    const u32 need = K - total_gt;
    u32 base = before_gt + min(before_eq, need);
    u32 left = min(eq, need - min(before_eq, need));
    const u32 limit = base + gt + left;
    const u32 span = part_span(n, p.split) / 32;
    const u32 end = min(last * span, (n + 31) / 32);
    for (u32 j = first * span; j < end && base < limit; j += 64) {
        u32 i = j + lane;
        size_t at = size_t(r) * maps.pitch + i;
        u32 word = i < end && gt ? maps.gt[at] : 0;
        if (left) {
            u32 ties = i < end ? maps.eq[at] : 0;
            u32 len = __popc(ties), incl = prefix(len);
            if (incl - len >= left) {
                ties = 0;
            } else if (incl > left) {
                u32 rest = ties;
                for (u32 k = incl - len; k < left; ++k) rest &= rest - 1;
                ties ^= rest;
            }
            word |= ties;
            left -= min(left, __shfl(incl, 63, 64));
        }
        u32 len = __popc(word), incl = prefix(len), pos = base + incl - len;
        base += __shfl(incl, 63, 64);
        while (word) {
            ids[id_slot(pos++)] = i * 32 + __ffs(word) - 1;
            word &= word - 1;
        }
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < K; i += 512) p.emit(r, i, ids[id_slot(i)]);
    return true;
}

template <bool FilterPivot, bool Segmented = false>
DEV void collect(Rows p, bool trace, PivotMaps maps) {
    u32 r = blockIdx.x, t = threadIdx.x, w = t / 64, lane = t & 63;
    u32 n = p.length(r), count = p.count[r];
    if (!n) {
        for (u32 i = t; i < K; i += 512) p.emit(r, i, -1);
        return;
    }
    __shared__ u32 sums[16], ids[FilterPivot || Segmented ? K : 1];
    if constexpr (FilterPivot || Segmented) {
        if (n > CAP && (!Segmented ||
                (count < K && maps.counts[size_t(r) * p.split].x != UINT_MAX))) {
            if (emit_pivot(p, maps, r, n, sums, ids)) {
                if (trace && !t) atomicAdd(&pivot_rows, 1ULL);
                return;
            }
            __syncthreads();
        }
    }
    const float *x = p.scores + size_t(r) * p.stride + p.start(r);
    u32 *bits = p.scratch + size_t(r) * p.pitch;
    if (n <= K) {
        for (u32 base = w * 64; base < n; base += 512) {
            u32 i = base + lane;
            auto live = __ballot(i < n && key(x[i]) != 0);
            if (!lane) {
                bits[base / 32] = u32(live);
                bits[base / 32 + 1] = u32(live >> 32);
            }
        }
    } else if constexpr (Segmented) {
        const bool slow = count < K || count > CAP;
        if (trace && !t) {
            if (slow) atomicAdd(&histogram_rows[count > CAP], 1ULL);
            else atomicAdd(&shortlist_rows, 1ULL);
        }
        if (slow) {
            const auto *state = reinterpret_cast<const RadixState *>(maps.gt + size_t(r) * maps.pitch);
            count = state->kept;
        }
        if (count) select<false, true>(x, n, count, bits, sums);
    } else if (count < K || count > CAP) {
        if constexpr (BASELINE_SELECTOR && !FilterPivot) {
            select<true>(x, n, count, bits, sums);
        } else {
            __shared__ u32 hist[8 * 256];
            select_long(x, n, bits, hist, sums);
            if (trace && !t) atomicAdd(&histogram_rows[count > CAP], 1ULL);
        }
    } else {
        select<false, FilterPivot>(x, n, count, bits, sums);
        if (trace && !t) atomicAdd(&shortlist_rows, 1ULL);
    }
    __syncthreads();
    // A wave owns a contiguous range. Prefix the eight wave totals once,
    // then stream the bitmap, with no fixed bound on the number of words.
    using Word = std::conditional_t<Segmented, unsigned long long, u32>;
    constexpr u32 width = sizeof(Word) * 8;
    const auto *bitmap = reinterpret_cast<const Word *>(bits);
    const u32 words = (n + width - 1) / width, span = ((words + 511) / 512) * 64;
    u32 begin = span * w, end = min(begin + span, words), total = 0;
    for (u32 i = begin + lane; i < end; i += 64)
        total += Segmented ? __popcll(bitmap[i]) : __popc(bitmap[i]);
    total = prefix(total);
    if (lane == 63) sums[w] = total;
    __syncthreads();
    u32 base = 0;
    for (u32 i = 0; i < w; ++i) base += sums[i];
    if (w == 7) {
        const u32 kept = base + sums[7];
        if (!lane && n <= K) p.count[r] = kept;
        for (u32 i = kept + lane; i < K; i += 64) {
            if constexpr (Segmented) ids[i] = UINT_MAX;
            else p.emit(r, i, -1);
        }
    }
    for (u32 j = begin; j < end; j += 64) {
        const u32 i = j + lane;
        Word word = i < end ? bitmap[i] : 0;
        const u32 len = Segmented ? __popcll(word) : __popc(word);
        const u32 incl = prefix(len);
        u32 pos = base + incl - len;
        base += __shfl(incl, 63, 64);
        if constexpr (Segmented) {
            auto dense = __ballot(len > 16);
            while (dense) {
                const u32 owner = __ffsll(dense) - 1;
                const auto mask = __shfl(word, owner, 64);
                const u32 start = __shfl(pos, owner, 64);
                const u32 rank = __popcll(mask & ((1ull << lane) - 1));
                if ((mask >> lane) & 1) ids[start + rank] = (j + owner) * 64 + lane;
                dense &= dense - 1;
            }
            if (len > 16) word = 0;
        }
        while (word) {
            const int first = Segmented ? __ffsll(static_cast<unsigned long long>(word)) : __ffs(u32(word));
            const u32 id = i * width + first - 1;
            if constexpr (Segmented) ids[pos++] = id;
            else p.emit(r, pos++, id);
            word &= word - 1;
        }
    }
    if constexpr (Segmented) {
        __syncthreads();
        for (u32 i = t; i < K; i += 512) p.emit(r, i, int(ids[i]));
    }
}

extern "C" __global__ __launch_bounds__(512) void COLLECT_KERNEL(Rows p, bool trace) {
    collect<false>(p, trace, {});
}

extern "C" __global__ __launch_bounds__(512) void w3_topk_collect_pivot(Rows p, bool trace, PivotMaps maps) {
    collect<true>(p, trace, maps);
}

extern "C" __global__ __launch_bounds__(512) void w3_topk_collect_segmented(
        Rows p, bool trace, PivotMaps maps) {
    collect<false, true>(p, trace, maps);
}
} // namespace

// Read only at profiler boundaries, outside capture and steady-state replay.
extern "C" int topk_reset_slow_counts() {
    const unsigned long long zero[2] = {};
    return hipMemcpyToSymbol(HIP_SYMBOL(histogram_rows), zero, sizeof(zero));
}

extern "C" int topk_slow_counts(unsigned long long *out) {
    return hipMemcpyFromSymbol(out, HIP_SYMBOL(histogram_rows), 2 * sizeof(*out));
}

extern "C" int topk_radix_pass_rows(unsigned long long *out) {
    return hipMemcpyFromSymbol(out, HIP_SYMBOL(radix_pass_rows), sizeof(radix_pass_rows));
}

extern "C" int topk_histogram_rows(unsigned long long *out) {
    unsigned long long counts[2];
    int status = topk_slow_counts(counts);
    if (!status) *out = counts[0] + counts[1];
    return status;
}

extern "C" int topk_pivot_rows(unsigned long long *out) {
    return hipMemcpyFromSymbol(out, HIP_SYMBOL(pivot_rows), sizeof(*out));
}

extern "C" int topk_shortlist_rows(unsigned long long *out) {
    return hipMemcpyFromSymbol(out, HIP_SYMBOL(shortlist_rows), sizeof(*out));
}

extern "C" size_t topk_bytes(int rows, int width) {
    if (rows <= 0 || width < 0) return 0;
    u32 pitch = (u32(width) + 63) / 64 * 2;
    return size_t(rows) * (pitch > CAP * 2 ? pitch : CAP * 2) * sizeof(u32);
}

// mode: 0 ragged, 1 physical token slot, 2 physical page number.
// Explicit storage per in-flight stream/graph. No device allocation or host sync.
template <bool FilterPivot, bool Segmented = false>
static int launch(const float *scores, const int *lengths, const int *starts,
                  const int *offsets, const int *requests, const int *pages,
                  int *out, int *raw, u32 *counts, u32 *ws, size_t bytes,
                  int rows, int width, int64_t stride, int page_rows, int page_cols,
                  int64_t page_stride, int page_size, int mode, hipStream_t stream,
                  int sample_mode, bool trace) {
    if (rows == 0) return hipSuccess;
    if (rows < 0 || width < 0 || stride < width || (width && !scores) || !lengths ||
        !out || !counts || !ws || (uintptr_t(ws) & 7) || bytes < topk_bytes(rows, width) ||
        mode < 0 || mode > 2 || page_size <= 0 || page_rows < 0 || page_cols < 0 ||
        page_stride < page_cols || (mode && page_rows && page_cols && !pages) ||
        stride > INT64_MAX / 4 / rows || (page_rows && page_stride > INT64_MAX / 4 / page_rows))
        return hipErrorInvalidValue;
    size_t vec = size_t(rows) * 4, ids = vec * K;
    Span spans[] = {{ws, bytes}, {counts, vec}, {out, ids}, {raw, ids},
                    {scores, width ? ((rows - 1) * size_t(stride) + width) * 4 : 0},
                    {lengths, vec}, {starts, vec}, {offsets, vec}, {requests, vec},
                    {pages, page_rows ? ((page_rows - 1) * size_t(page_stride) + page_cols) * 4 : 0}};
    if (aliases(spans, 4)) return hipErrorInvalidValue;
    int dev, cu;
    hipError_t err = hipGetDevice(&dev);
    if (err != hipSuccess) return err;
    err = hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev);
    if (err != hipSuccess) return err;
    u32 split = 1;
    const int64_t blocks = Segmented ? 2LL * cu : cu;
    while (int64_t(rows) * split < blocks && u32(width) / split >= 32768) split *= 2;
    PivotMaps maps{};
    if constexpr (FilterPivot || Segmented) {
        if (u32(width) > CAP) {
            size_t candidates = topk_bytes(rows, width);
            u32 pitch = (u32(width) + 63) / 64 * 2;
            size_t words = size_t(rows) * pitch;
            if (bytes < candidates + (words + size_t(rows) * split) * sizeof(uint2))
                return hipErrorInvalidValue;
            u32 *gt = ws + candidates / sizeof(u32);
            maps = {gt, gt + words, reinterpret_cast<uint2 *>(gt + 2 * words), pitch};
        }
    }
    if (split > 1 && (err = hipMemsetAsync(counts, 0, vec, stream)) != hipSuccess) return err;
    Rows p{scores, lengths, starts, offsets, requests, pages, out, raw, counts, ws, stride,
           page_stride, u32(width), u32(page_rows), u32(page_cols), u32(page_size), u32(mode),
           split, u32(topk_bytes(rows, width) / vec)};
    if constexpr (Segmented) {
        if (sample_mode == 0)
            w3_topk_filter_segmented<0><<<rows * split, 256, 0, stream>>>(p, maps);
        else if (sample_mode == 1)
            w3_topk_filter_segmented<1><<<rows * split, 256, 0, stream>>>(p, maps);
        else
            w3_topk_filter_segmented<2><<<rows * split, 256, 0, stream>>>(p, maps);
    } else if constexpr (!FilterPivot) {
        if (sample_mode == 0)
            w3_topk_filter<<<rows * split, 256, 0, stream>>>(p);
        else if (sample_mode == 1)
            w3_topk_filter_64x64<<<rows * split, 256, 0, stream>>>(p);
        else
            w3_topk_filter_64x64_mid<<<rows * split, 256, 0, stream>>>(p);
    } else {
        if (sample_mode == 0)
            w3_topk_filter_pivot<<<rows * split, 256, 0, stream>>>(p, maps);
        else if (sample_mode == 1)
            w3_topk_filter_pivot_64x64<<<rows * split, 256, 0, stream>>>(p, maps);
        else
            w3_topk_filter_pivot_64x64_mid<<<rows * split, 256, 0, stream>>>(p, maps);
    }
    err = hipGetLastError();
    if (err != hipSuccess) return err;
    if constexpr (Segmented) {
        if (u32(width) > CAP) {
            const u32 capacity = (maps.pitch - RADIX_HEADER) / RADIX_BINS;
            const u32 target = (2 * u32(cu) + rows - 1) / rows;
            const u32 minimum = (u32(width) + HIST_TILE - 1) / HIST_TILE;
            const u32 wanted = target > minimum ? target : minimum;
            const u32 limit = capacity < RADIX_PARTS ? capacity : RADIX_PARTS;
            const u32 parts = limit ? (wanted < limit ? wanted : limit) : 1;
            for (u32 pass = 0; pass <= 4; ++pass) {
                w3_topk_radix_segmented<<<rows * parts, 256, 0, stream>>>(p, maps, parts, pass, trace);
                err = hipGetLastError();
                if (err != hipSuccess) return err;
            }
        }
        w3_topk_collect_segmented<<<rows, 512, 0, stream>>>(p, trace, maps);
    } else if constexpr (FilterPivot)
        w3_topk_collect_pivot<<<rows, 512, 0, stream>>>(p, trace, maps);
    else
        COLLECT_KERNEL<<<rows, 512, 0, stream>>>(p, trace);
    return hipGetLastError();
}

__global__ void glm_map_topk(Rows p) {
    for (u32 i = threadIdx.x; i < K; i += blockDim.x)
        p.emit(blockIdx.x, i, p.out[size_t(blockIdx.x) * K + i]);
}

extern "C" int map_exact_topk(int *out, const int *requests, const int *pages,
                              int rows, int page_rows, int page_cols, int64_t page_stride,
                              int page_size, hipStream_t stream) {
    Rows p{};
    p.out = out;
    p.requests = requests;
    p.pages = pages;
    p.page_rows = page_rows;
    p.page_cols = page_cols;
    p.page_stride = page_stride;
    p.page_size = page_size;
    p.mode = 1;
    glm_map_topk<<<rows, 256, 0, stream>>>(p);
    return hipGetLastError();
}

extern "C" int topk_v3(const float *scores, const int *lengths, const int *starts,
                    const int *offsets, const int *requests, const int *pages,
                    int *out, int *raw, u32 *counts, u32 *ws, size_t bytes,
                    int rows, int width, int64_t stride, int page_rows, int page_cols,
                    int64_t page_stride, int page_size, int mode, hipStream_t stream,
                    int filter_pivot, int sample_mode, int trace) {
    if (filter_pivot < 0 || filter_pivot > 2 || sample_mode < 0 || sample_mode > 2 ||
        trace < 0 || trace > 1) return hipErrorInvalidValue;
    auto fn = filter_pivot == 2 ? launch<false, true> : filter_pivot ? launch<true> : launch<false>;
    return fn(scores, lengths, starts, offsets, requests, pages, out, raw, counts,
              ws, bytes, rows, width, stride, page_rows, page_cols, page_stride,
              page_size, mode, stream, sample_mode, trace);
}

extern "C" int topk(const float *scores, const int *lengths, const int *starts,
                    const int *offsets, const int *requests, const int *pages,
                    int *out, int *raw, u32 *counts, u32 *ws, size_t bytes,
                    int rows, int width, int64_t stride, int page_rows, int page_cols,
                    int64_t page_stride, int page_size, int mode, hipStream_t stream) {
    static const bool trace = [] {
        const char *value = std::getenv("RSI_TRACE_TOPK");
        return value && value[0] == '1' && !value[1];
    }();
    return launch<false>(scores, lengths, starts, offsets, requests, pages, out, raw, counts,
                         ws, bytes, rows, width, stride, page_rows, page_cols, page_stride,
                         page_size, mode, stream, 0, trace);
}
