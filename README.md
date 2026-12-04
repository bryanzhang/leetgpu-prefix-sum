# leetgpu-prefix-sum

A local stand-in for the LeetGPU [Prefix Sum](https://leetgpu.com/challenges/prefix-sum) judge, for
iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu                 # like "Run": compile + the example test
./submit.sh solutions/v1.cu              # like "Submit": 6 functional tests, the performance test, occupancy, resource usage
./submit.sh solutions/v1.cu functional   # only the functional tests (or perf: only the performance test)
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/16_prefix_sum/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float* output, int N)`: the inclusive prefix
  sum, `output[i] = input[0] + ... + input[i]`.
- Every element must pass `|got - ref| <= 0.01 + 0.01 * |ref|` (`torch.allclose`).
- The 6 functional tests: [1, 2, 3, 4]; [5, -2, 3, 1, -4]; [42]; 1..8; 1024 zeros; 2025 values in
  U(-10, 10).
- Performance test: N = 250,000 in U(-100, 100). That is 1 MB read and 1 MB written, about 1.3 us at
  peak bandwidth, so the time goes to kernel launches and to passing the running sum between blocks,
  not to memory traffic. The constraints allow N up to 100,000,000.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: whatever this machine has (the first line of the output); LeetGPU runs on an A100 80GB.
  On earlier problems this small, LeetGPU's times were about 0.02 ms higher than local ones.
- **Reference**: the exact prefix sum (accumulated in double, rounded to float once). LeetGPU compares
  against `torch.cumsum`, which is itself an FP32 parallel scan with its own rounding. The margin is
  wide: on the performance test, adding all 250,000 values one after another in FP32 uses at most 5%
  of the allowed error, and a three-kernel block scan 0.2%, so the two references should agree on any
  reasonable kernel. Each PASS line shows the element closest to its tolerance (`worst output[i]`,
  `|diff|` against `allowed`).
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ but the sizes
  and distributions are the same.
- **Output**: LeetGPU allocates it with `torch.empty`. Here it is set to NaN before every call, so an
  element that is never written always fails.
- **Out-of-bounds guards**: `input` has 1 MB of NaN before and after it, so using a value read before
  `input[0]` (say `input[i - 1]` at i = 0) puts NaN into the output. Values read past
  `input[N - 1]` can only reach outputs beyond N in an inclusive scan, so those reads go unnoticed
  here: run `./debug.sh`. `output` has sentinel floats before and after it that are checked after
  every call, so writing outside it fails. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so
  that compute-sanitizer sees the real buffer bounds.
- **Timing**: per the LeetGPU README, the score is the median of 15 timed runs, each with fresh
  inputs and an L2 flush, timing `solve()` plus a device sync; that is closest to *L2 cold* here.
  Here each call is timed with CUDA events on the default stream, twice: *L2 warm* (repeated calls)
  and *L2 cold* (L2 flushed before every call), median of 20 each. Before timing, `solve()` runs at
  least 5 times and for at least 300 ms: a rented A100 idles at 210 MHz, and with only a few short
  warmup calls the first measurements run before the clocks have ramped up.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared memory
  requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times with
  CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the grid, block
  and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of waves,
  and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance counters,
  which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is skipped under
  compute-sanitizer, which does not allow a second CUPTI subscriber.

## Self-check

```bash
./submit.sh solutions/starter.cu       # official empty starter: must fail
./submit.sh solutions/sanity_host.cu   # prefix sum on the CPU in double: must pass (timing meaningless)
```
