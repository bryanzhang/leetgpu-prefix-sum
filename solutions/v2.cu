#include <cuda_runtime.h>

const int MAX_N = 100000000;
const int MAX_WARPS = (MAX_N + 31) / 32;

__device__ __align__(16) float l0_sums[MAX_WARPS];
__device__ __align__(16) float l1_sums[(MAX_WARPS + 31) / 32];
__device__ __align__(16) float l2_sums[((MAX_WARPS + 31) / 32 + 31) / 32];
__device__ __align__(16) float l3_sums[(((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32];
__device__ __align__(16) float l4_sums[((((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32];
__device__ __align__(16) float l5_sums[(((((MAX_WARPS + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32 + 31) / 32];
__device__ float* g_tree_sums[] = { l0_sums, l1_sums, l2_sums, l3_sums, l4_sums, l5_sums };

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

    // 256 threads x 4 floats = 1024 floats per block. 8 lanes cover 32 floats, i.e. one level-0 node.
    float my_sum = 0.0f;
    if (tid * 4 + 3 < N) {
        const float4 v = reinterpret_cast<const float4*>(input)[tid];
        my_sum = v.x + v.y + v.z + v.w;
    } else {
        for (int i = tid * 4; i < N; ++i) my_sum += input[i];  // the tail: no reads past N
    }
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    if (lane_id % 8 == 0) {
        s_sums[threadIdx.x / 8] = my_sum;
        if (tid / 8 < (N + 31) / 32) g_tree_sums[level][tid / 8] = my_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        N = (N + 31) / 32;  // warps
        my_sum = (blockIdx.x * 32 + lane_id < N ? s_sums[lane_id] : 0.0f);  // 32 level-0 nodes per block
        my_sum = warp_reduce_sum(my_sum);
        if (lane_id == 0) {
            g_tree_sums[level + 1][blockIdx.x] = my_sum;  // block: 1024 floats
        }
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
    int kernel_N = N;
    for (int level = 0; kernel_N > 1;level += 2, kernel_N = ((kernel_N + 31) / 32 + 31) / 32) {
        reduce_tree_sums<<<(kernel_N + 1023) / 1024, 256>>>(input, kernel_N, level);
    }
    prefix_sum<<<(N + 1023) / 1024, 1024>>>(input, output, N);
}
