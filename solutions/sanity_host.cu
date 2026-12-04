// Harness self-check only, not a GPU solution: copies the input to the host and computes the prefix sum
// there, sequentially in double. It must pass every test; its timing is meaningless.
#include <cuda_runtime.h>

#include <vector>

extern "C" void solve(const float* input, float* output, int N) {
    std::vector<float> a(N);
    cudaMemcpy(a.data(), input, N * sizeof(float), cudaMemcpyDeviceToHost);
    double acc = 0;
    for (int i = 0; i < N; ++i) a[i] = static_cast<float>(acc += a[i]);
    cudaMemcpy(output, a.data(), N * sizeof(float), cudaMemcpyHostToDevice);
}
