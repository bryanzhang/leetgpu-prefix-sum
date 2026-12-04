#include <cuda_runtime.h>

const int MAX_N = 100000000;
const int MAX_WARPS = (MAX_N + 31) / 32;

__device__ float l0_sums[MAX_WARPS];
__device__ float l1_sums[(MAX_WARPS + 31) / 32];
__device__ float l2_sums[((MAX_WARPS + 31) / 32 + 31) / 32];
__device__ float l3_sums[(((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32];
__device__ float l4_sums[((((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32];
__device__ float l5_sums[(((((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32];
__device__ float* g_tree_sums[] = { l0_sums, l1_sums, l2_sums, l3_sums, l4_sums, l5_sums };
__device__ unsigned int g_blocks_done = 0;  // reset to 0 by the last block of every call

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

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
        g_tree_sums[level][tid / 32] = my_sum;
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

    // The last block to finish computes the levels above level + 1, instead of further launches.
    // Thread 0 wrote this block's sum above: make it visible to the other blocks, then take a ticket.
    __shared__ bool s_last;
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(&g_blocks_done, 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    if (threadIdx.x == 0) {
        g_blocks_done = 0;  // every other block has taken its ticket: ready for the next call
    }
    // One warp per parent node; __ldcg reads from L2, past this SM's L1, the sums other blocks wrote.
    for (int lv = level + 1, n = gridDim.x; n > 1; ++lv, n = (n + 31) / 32) {
        for (int node = warp_id; node < (n + 31) / 32; node += blockDim.x / 32) {
            const int child = node * 32 + lane_id;
            my_sum = warp_reduce_sum(child < n ? __ldcg(&g_tree_sums[lv][child]) : 0.0f);
            if (lane_id == 0) {
                g_tree_sums[lv + 1][node] = my_sum;
            }
        }
        __syncthreads();
    }
}

__global__ void prefix_sum(const float* input, float* output, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int global_warp_id = tid / 32;
    float sum = 0.0f;
    int curr_level = 0;
    for (int tid_mask = global_warp_id; tid_mask != 0; tid_mask >>= 5, ++curr_level) {
        for (int i = 0; i < (tid_mask & 31); ++i) {
            sum += g_tree_sums[curr_level][(tid_mask & ~31) + i];
        }
    }

    float my_value = (tid < N ? input[tid] : 0.0f);
    auto lane_id = (threadIdx.x % 32);
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        float v = __shfl_up_sync(0xffffffff, my_value, offset);
	if (lane_id >= offset) {
	    my_value += v;
	}
    }
    if (tid < N) {
        output[tid] = sum + my_value;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    reduce_tree_sums<<<(N + 1023) / 1024, 1024>>>(input, N, 0);  // all levels in one launch
    prefix_sum<<<(N + 1023) / 1024, 1024>>>(input, output, N);
}
