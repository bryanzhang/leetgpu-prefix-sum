// Single-pass inclusive prefix sum with decoupled look-back (Merrill & Garland, NVIDIA NVR-2016-002).
// One kernel, input read once: each block scans its tile, publishes the tile's sum, looks back over earlier tiles
// for the sum of everything before it, publishes that prefix too, and writes its outputs.
#include <cuda_runtime.h>

constexpr int THREADS = 256;
constexpr int ITEMS = 8;                // consecutive elements per thread (two float4 loads)
constexpr int TILE = THREADS * ITEMS;   // 2048 elements per block
constexpr int WARPS = THREADS / 32;
constexpr int MAX_N = 100000000;
constexpr int MAX_TILES = (MAX_N + TILE - 1) / TILE;
constexpr unsigned FULL = 0xffffffffu;

// Tile status word: high 32 bits = (epoch << 2) | flag, low 32 bits = the float value.
//   flag 0 (or an older epoch): nothing published yet in this solve() call
//   FLAG_AGGREGATE: value = sum of this tile alone
//   FLAG_PREFIX:    value = sum of this tile and every tile before it
// Flag and value travel in one 64-bit store, so a reader can never see a new flag with an old value; with separate
// words the writer would need a __threadfence() between value and flag, and the reader the mirror of it.
// Entries left by an earlier call carry an older epoch and read as "not yet", so the array is never cleared.
constexpr unsigned FLAG_AGGREGATE = 1;
constexpr unsigned FLAG_PREFIX = 2;
__device__ unsigned long long g_status[MAX_TILES];
__device__ unsigned int g_next_tile;  // tile tickets; reset to 0 by the block that takes the last one

__device__ __forceinline__ void publish(int tile, unsigned epoch, unsigned flag, float value) {
    const unsigned long long word = (unsigned long long)((epoch << 2) | flag) << 32 | __float_as_uint(value);
    *reinterpret_cast<volatile unsigned long long*>(&g_status[tile]) = word;  // volatile: straight to L2
}

__device__ __forceinline__ float warp_inclusive_scan(float v) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const float u = __shfl_up_sync(FULL, v, d);
        if (lane >= d) v += u;
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d /= 2) v += __shfl_xor_sync(FULL, v, d);
    return v;
}

// Called by all 32 lanes of warp 0 of a tile > 0. Returns the sum of all elements before `tile`.
// The window covers 32 predecessors at once: lane i reads tile - 1 - i, so lane 0 is the nearest.
//   - wait until no tile in the window is still unpublished;
//   - take the nearest one that has published its prefix (P): it already covers everything before it;
//   - add that prefix and the tile sums (A) of the tiles between it and us, and stop;
//   - if all 32 only have A, add all 32 and slide the window 32 tiles further back.
__device__ float look_back(int tile, unsigned epoch) {
    const int lane = threadIdx.x % 32;
    float exclusive = 0.0f;
    for (int base = tile - 1;; base -= 32) {
        const int t = base - lane;
        unsigned flag;
        float value;
        do {
            if (t < 0) {  // before the first tile: an empty prefix
                flag = FLAG_PREFIX;
                value = 0.0f;
            } else {
                const unsigned long long s = *reinterpret_cast<volatile unsigned long long*>(&g_status[t]);
                const unsigned tag = static_cast<unsigned>(s >> 32);
                flag = (tag >> 2) == epoch ? (tag & 3u) : 0u;
                value = __uint_as_float(static_cast<unsigned>(s));
            }
        } while (__any_sync(FULL, flag == 0));
        const unsigned prefix_lanes = __ballot_sync(FULL, flag == FLAG_PREFIX);
        const int stop = prefix_lanes ? __ffs(prefix_lanes) - 1 : 31;  // nearest P, or the whole window
        exclusive += warp_sum(lane <= stop ? value : 0.0f);
        if (prefix_lanes) return exclusive;
    }
}

__global__ void __launch_bounds__(THREADS) scan_decoupled(const float* input, float* output, int n, int num_tiles,
                                                          unsigned epoch) {
    __shared__ int s_tile;
    __shared__ float s_warp[WARPS];
    __shared__ float s_tile_prefix;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    // 1. Tile id from a ticket, not blockIdx.x: tickets go out in the order blocks start, so every tile before ours
    //    belongs to a block that is already running (or done) and publishes its sum without waiting on anyone.
    //    With blockIdx.x a resident block could spin on a predecessor that never gets an SM: deadlock.
    if (threadIdx.x == 0) {
        const int t = atomicAdd(&g_next_tile, 1u);
        if (t == num_tiles - 1) g_next_tile = 0;  // all tickets taken: ready for the next call
        s_tile = t;
    }
    __syncthreads();
    const int tile = s_tile;

    // 2. Each thread loads 8 consecutive elements and scans them in registers.
    const int first = tile * TILE + threadIdx.x * ITEMS;
    float v[ITEMS];
    if (first + ITEMS <= n) {
        const float4 a = reinterpret_cast<const float4*>(input + first)[0];
        const float4 b = reinterpret_cast<const float4*>(input + first)[1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) v[i] = first + i < n ? input[first + i] : 0.0f;
    }
#pragma unroll
    for (int i = 1; i < ITEMS; ++i) v[i] += v[i - 1];

    // 3. Scan of the thread totals: within each warp by shuffles, then warp 0 scans the 8 warp totals.
    const float thread_inclusive = warp_inclusive_scan(v[ITEMS - 1]);
    if (lane == 31) s_warp[warp] = thread_inclusive;
    __syncthreads();

    // 4. Warp 0: tile sum -> publish A (P for tile 0) -> look back -> publish P.
    if (warp == 0) {
        const float w = lane < WARPS ? s_warp[lane] : 0.0f;
        const float w_inclusive = warp_inclusive_scan(w);
        const float tile_sum = __shfl_sync(FULL, w_inclusive, WARPS - 1);
        float tile_prefix = 0.0f;  // sum of everything before this tile
        if (tile == 0) {
            if (lane == 0) publish(0, epoch, FLAG_PREFIX, tile_sum);
        } else {
            if (lane == 0) publish(tile, epoch, FLAG_AGGREGATE, tile_sum);  // early: successors may be waiting
            tile_prefix = look_back(tile, epoch);
            if (lane == 0) publish(tile, epoch, FLAG_PREFIX, tile_prefix + tile_sum);
        }
        if (lane < WARPS) s_warp[lane] = w_inclusive - w;  // exclusive warp offsets inside the tile
        if (lane == 0) s_tile_prefix = tile_prefix;
    }
    __syncthreads();

    // 5. Output = tile prefix + warp offset + thread offset inside the warp + the thread's own running sum.
    const float offset = s_tile_prefix + s_warp[warp] + (thread_inclusive - v[ITEMS - 1]);
    if (first + ITEMS <= n) {
        reinterpret_cast<float4*>(output + first)[0] = make_float4(v[0] + offset, v[1] + offset, v[2] + offset, v[3] + offset);
        reinterpret_cast<float4*>(output + first)[1] = make_float4(v[4] + offset, v[5] + offset, v[6] + offset, v[7] + offset);
    } else {
#pragma unroll
        for (int i = 0; i < ITEMS; ++i)
            if (first + i < n) output[first + i] = v[i] + offset;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;
    static unsigned epoch = 0;
    epoch = (epoch + 1) & 0x3fffffffu;  // 30 bits; 0 is reserved for "never written"
    if (epoch == 0) epoch = 1;
    const int tiles = (N + TILE - 1) / TILE;
    scan_decoupled<<<tiles, THREADS>>>(input, output, N, tiles, epoch);
}
