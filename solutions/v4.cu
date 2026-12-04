#include <cuda_runtime.h>

const int MAX_N = 100000000;
const int MAX_WARPS = (MAX_N + 31) / 32;

// Level 0 (warp sums) is never stored: prefix_sum scans the warp sums of its block in shared memory.
// Levels 4 and up are never reached: for N <= 1e8 the up-sweep stops once level 3 (<= 96 nodes) fits in one block.
__device__ float l1_sums[(MAX_WARPS + 31) / 32];
__device__ float l2_sums[((MAX_WARPS + 31) / 32 + 31) / 32];
__device__ float l3_sums[(((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32];
__device__ float* g_tree_sums[] = { nullptr, l1_sums, l2_sums, l3_sums };

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__inline__ __device__ float warp_inclusive_scan(float v) {
    const int lane_id = threadIdx.x % 32;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const float u = __shfl_up_sync(0xffffffff, v, offset);
        if (lane_id >= offset) {
            v += u;
        }
    }
    return v;
}

// Up-sweep: v1, minus the level-0 write, plus a bound on the warp-sum write (the last block's tail warps wrote past the level).
__global__ void reduce_tree_sums(const float* input, int N, int level) {
    if (level > 0) {
        input = g_tree_sums[level - 1];
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    __shared__ float s_sums[32];

    float my_sum = (tid < N ? input[tid] : 0.0f);
    my_sum = warp_reduce_sum(my_sum);
    if (lane_id == 0) {
        s_sums[threadIdx.x / 32] = my_sum;
        if (level > 0 && tid / 32 < (N + 31) / 32) {
            g_tree_sums[level][tid / 32] = my_sum;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        N = (N + 31) / 32;  // warps
        my_sum = ((blockIdx.x * blockDim.x / 32) + lane_id < N ? s_sums[lane_id] : 0.0f);
        my_sum = warp_reduce_sum(my_sum);
        if (lane_id == 0) {
            g_tree_sums[level + 1][tid / 1024] = my_sum;  // block
        }
    }
}

// Root of the down-sweep: one block turns the top level (n <= 1024 nodes) into exclusive prefix sums, in place.
__global__ void scan_top_level(int level, int n) {
    __shared__ float s_warp[32];
    const int tid = threadIdx.x, warp_id = tid / 32, lane_id = tid % 32;
    float* nodes = g_tree_sums[level];
    const float v = tid < n ? nodes[tid] : 0.0f;
    const float inc = warp_inclusive_scan(v);
    if (lane_id == 31) {
        s_warp[warp_id] = inc;
    }
    __syncthreads();
    if (warp_id == 0) {
        const float w = s_warp[lane_id];
        s_warp[lane_id] = warp_inclusive_scan(w) - w;
    }
    __syncthreads();
    if (tid < n) {
        nodes[tid] = s_warp[warp_id] + inc - v;
    }
}

// Down-sweep one level: node offset = parent's exclusive prefix + sum of its left siblings.
// One warp per 32 siblings; level + 1 already holds exclusive prefixes.
__global__ void downsweep_level(int level, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* nodes = g_tree_sums[level];
    const float v = i < n ? nodes[i] : 0.0f;
    const float parent = i < n ? g_tree_sums[level + 1][i / 32] : 0.0f;
    const float exc = warp_inclusive_scan(v) - v;
    if (i < n) {
        nodes[i] = parent + exc;
    }
}

// Level 1 holds each block's exclusive prefix; warp offsets inside the block are scanned in shared memory.
__global__ void prefix_sum(const float* input, float* output, int N) {
    __shared__ float s_warp[32];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_id = threadIdx.x / 32, lane_id = threadIdx.x % 32;
    const float block_offset = gridDim.x > 1 ? g_tree_sums[1][blockIdx.x] : 0.0f;

    const float my_value = warp_inclusive_scan(tid < N ? input[tid] : 0.0f);
    if (lane_id == 31) {
        s_warp[warp_id] = my_value;
    }
    __syncthreads();
    if (warp_id == 0) {
        const float w = s_warp[lane_id];
        s_warp[lane_id] = warp_inclusive_scan(w) - w;
    }
    __syncthreads();
    if (tid < N) {
        output[tid] = block_offset + s_warp[warp_id] + my_value;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    // Up-sweep until one block can scan the level: level - 1 then has kernel_N <= 1024 nodes.
    int level = 0;
    int kernel_N = N;
    for (; kernel_N > 1024; level += 2, kernel_N = ((kernel_N + 31) / 32 + 31) / 32) {
        reduce_tree_sums<<<(kernel_N + 1023) / 1024, 1024>>>(input, kernel_N, level);
    }
    // Down-sweep: from the top level down to level 1 (block prefixes).
    if (level > 0) {
        scan_top_level<<<1, 1024>>>(level - 1, kernel_N);
        for (int l = level - 2; l >= 1; --l) {
            int n = N;
            for (int k = 0; k <= l; ++k) {
                n = (n + 31) / 32;
            }
            downsweep_level<<<(n + 1023) / 1024, 1024>>>(l, n);
        }
    }
    prefix_sum<<<(N + 1023) / 1024, 1024>>>(input, output, N);
}
