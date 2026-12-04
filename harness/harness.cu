// Local stand-in for the LeetGPU "Prefix Sum" judge (challenges/medium/16_prefix_sum).
//
// Mirrors challenge.py:
//   signature   extern "C" void solve(const float* input, float* output, int N)
//   reference   output = torch.cumsum(input, dim=0): the inclusive prefix sum
//   tolerance   every element: |got - ref| <= atol + rtol * |ref|, atol = rtol = 0.01 (torch.allclose).
//               Here ref is the exact prefix sum (accumulated in double, then rounded to float); LeetGPU's ref is
//               torch.cumsum's own FP32 parallel scan. The margin is wide: a sequential FP32 sum of the whole
//               performance test uses at most 5% of the allowed error.
//   output      allocated with torch.empty: never assume it starts at 0. Here it is filled with NaN before every
//               call, so an element that is never written fails.
//   tests       the example, the 6 functional tests (N = 4, 5, 1, 8, 1024 zeros, 2025 in U(-10, 10)) and the
//               performance test (N = 250,000 in U(-100, 100)). Random values come from std::mt19937_64, not torch,
//               so they differ from LeetGPU's exact numbers but follow the same distributions and sizes.
//
// Out-of-bounds guards (turned off by ./debug.sh so compute-sanitizer sees the real bounds):
//   - input has 1 MB of NaN before and after it. Using a value read before input[0] (input[-1], ...) puts NaN into
//     the output. Values read past input[N - 1] only reach outputs beyond N in an inclusive scan, so those reads
//     go unnoticed here: ./debug.sh finds them.
//   - output has 255 sentinel floats before and after it, checked after every call, so writing outside it fails.
//
// Usage: harness example | functional | perf | submit

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cupti.h>
#include <cxxabi.h>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

extern "C" void solve(const float* input, float* output, int N);

namespace {

constexpr double kAtol = 0.01;
constexpr double kRtol = 0.01;
constexpr int kPerfN = 250000;
constexpr int kWarmup = 5;                    // at least this many warmup calls ...
constexpr int kWarmupMs = 300;                // ... and at least this long, so the GPU clocks ramp up from idle
constexpr int kRuns = 20;
constexpr size_t kInputGuard = (1 << 20) / sizeof(float);  // NaN floats before and after input
constexpr size_t kOutputGuard = 255;                       // sentinel floats before and after output
constexpr uint32_t kSentinel = 0x7fc0dead;                 // a quiet NaN with a recognizable payload

bool g_guards = true;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Test {
    std::string name;
    std::vector<float> input;
};

std::vector<float> uniform(size_t n, float lo, float hi, uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

std::vector<Test> functional_tests() {
    std::vector<Test> t;
    t.push_back({"basic_example (N=4)", {1, 2, 3, 4}});
    t.push_back({"mixed_signs (N=5)", {5, -2, 3, 1, -4}});
    t.push_back({"single_element (N=1)", {42}});
    t.push_back({"power_of_two (N=8)", {1, 2, 3, 4, 5, 6, 7, 8}});
    t.push_back({"all_zeros (N=1024)", std::vector<float>(1024, 0.0f)});
    t.push_back({"random_large (N=2025)", uniform(2025, -10.0f, 10.0f, 1)});
    return t;
}

// The exact inclusive prefix sum: accumulated in double, rounded to float once per element.
std::vector<float> reference(const std::vector<float>& x) {
    std::vector<float> r(x.size());
    double acc = 0;
    for (size_t i = 0; i < x.size(); ++i) r[i] = static_cast<float>(acc += x[i]);
    return r;
}

// torch.allclose, element by element. Reports the element closest to (or furthest past) its tolerance.
struct Check {
    size_t mismatches = 0;
    size_t worst = 0;
    double worst_diff = 0, worst_allowed = 0, worst_ratio = -1;
};

Check compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Check c;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double allowed = kAtol + kRtol * std::fabs(static_cast<double>(ref[i]));
        const double diff = std::isfinite(got[i]) ? std::fabs(static_cast<double>(got[i]) - ref[i]) : INFINITY;
        if (!(diff <= allowed)) ++c.mismatches;
        if (diff / allowed > c.worst_ratio) {
            c.worst_ratio = diff / allowed;
            c.worst = i, c.worst_diff = diff, c.worst_allowed = allowed;
        }
    }
    return c;
}

struct DeviceBuffers {
    float* in_alloc = nullptr;
    float* out_alloc = nullptr;
    float* in = nullptr;  // what solve() gets
    float* out = nullptr;
    int n = 0;
    size_t in_guard = 0, out_guard = 0;
    explicit DeviceBuffers(const Test& t) : n(static_cast<int>(t.input.size())) {
        in_guard = g_guards ? kInputGuard : 0;
        out_guard = g_guards ? kOutputGuard : 0;
        check(cudaMalloc(&in_alloc, (n + 2 * in_guard) * sizeof(float)), "cudaMalloc(input)");
        in = in_alloc + in_guard;  // 1 MB offset: still 256-byte aligned
        check(cudaMemcpy(in, t.input.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy input");
        if (in_guard) {
            std::vector<float> g(in_guard, std::nanf(""));
            check(cudaMemcpy(in_alloc, g.data(), in_guard * sizeof(float), cudaMemcpyHostToDevice), "input guard");
            check(cudaMemcpy(in + n, g.data(), in_guard * sizeof(float), cudaMemcpyHostToDevice), "input guard");
        }
        // The output guard is rounded up to 256 floats before output, so output stays 1 KB aligned.
        const size_t front = out_guard ? 256 : 0;
        check(cudaMalloc(&out_alloc, (front + n + out_guard) * sizeof(float)), "cudaMalloc(output)");
        out = out_alloc + front;
        if (out_guard) {
            std::vector<uint32_t> s(front, kSentinel);
            check(cudaMemcpy(out_alloc, s.data(), front * sizeof(float), cudaMemcpyHostToDevice), "output guard");
            check(cudaMemcpy(out + n, s.data(), out_guard * sizeof(float), cudaMemcpyHostToDevice), "output guard");
        }
    }
    ~DeviceBuffers() {
        cudaFree(in_alloc);
        cudaFree(out_alloc);
    }
    void poison_output() { check(cudaMemset(out, 0xff, n * sizeof(float)), "poison output"); }  // 0xffffffff is a NaN
    std::vector<float> read_output() {
        std::vector<float> v(n);
        check(cudaMemcpy(v.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost), "read output");
        return v;
    }
    // Sentinel floats before and after output that solve() overwrote.
    int output_guard_overwritten() {
        if (!out_guard) return 0;
        std::vector<uint32_t> s(256 + out_guard);
        check(cudaMemcpy(s.data(), out_alloc, 256 * sizeof(float), cudaMemcpyDeviceToHost), "output guard");
        check(cudaMemcpy(s.data() + 256, out + n, out_guard * sizeof(float), cudaMemcpyDeviceToHost), "output guard");
        return static_cast<int>(std::count_if(s.begin(), s.end(), [](uint32_t x) { return x != kSentinel; }));
    }
};

// Calls solve() and surfaces launch and execution errors, which LeetGPU also reports.
bool call_solve(DeviceBuffers& b) {
    solve(b.in, b.out, b.n);
    cudaError_t launch = cudaGetLastError();
    cudaError_t exec = cudaDeviceSynchronize();
    if (launch != cudaSuccess || exec != cudaSuccess) {
        cudaError_t e = launch != cudaSuccess ? launch : exec;
        std::printf("  CUDA error: %s\n", cudaGetErrorString(e));
        // Errors such as illegal memory access poison the whole CUDA context: every later
        // CUDA call in this process fails, so the remaining tests cannot run.
        if (cudaPeekAtLastError() != cudaSuccess || e == cudaErrorIllegalAddress || e == cudaErrorLaunchFailure) {
            std::printf("  The CUDA context is now unusable; remaining tests skipped.\n"
                        "  Tip: find the faulting line with ./debug.sh <solution.cu> <test mode>\n");
            std::exit(1);
        }
        return false;
    }
    if (int over = b.output_guard_overwritten()) {
        std::printf("  solve() wrote outside output: %d of the %zu floats around it changed.\n"
                    "  Tip: ./debug.sh <solution.cu> <test mode> shows the faulting line.\n",
                    over, 256 + kOutputGuard);
        return false;
    }
    return true;
}

void print_vector(const char* label, const std::vector<float>& v) {
    std::printf("  %s: [", label);
    for (size_t i = 0; i < v.size(); ++i) std::printf(i ? ", %g" : "%g", v[i]);
    std::printf("]\n");
}

// Prints one PASS/FAIL line. Returns whether the output matches.
bool report(const Test& t, const std::vector<float>& got, const std::vector<float>& ref) {
    const Check c = compare(got, ref);
    const bool ok = c.mismatches == 0;
    std::printf("%s  %-28s worst output[%zu]: got=%.7g expected=%.7g |diff|=%.3g allowed=%.3g", ok ? "PASS" : "FAIL",
                t.name.c_str(), c.worst, got[c.worst], ref[c.worst], c.worst_diff, c.worst_allowed);
    if (!ok) std::printf("  mismatches=%zu/%zu", c.mismatches, ref.size());
    std::printf("\n");
    static bool hint_shown = false;
    if (!ok && !hint_shown && std::any_of(got.begin(), got.end(), [](float x) { return std::isnan(x); })) {
        hint_shown = true;
        std::printf("  NaN in the output: some elements were never written%s.\n",
                    g_guards ? ", or the kernel used a value read before input[0] (NaN guard; "
                               "./debug.sh <solution.cu> functional finds the line)"
                             : "");
    }
    return ok;
}

bool run_test(const Test& t, bool verbose) {
    DeviceBuffers b(t);
    b.poison_output();
    if (!call_solve(b)) {
        std::printf("FAIL  %s\n", t.name.c_str());
        return false;
    }
    const std::vector<float> got = b.read_output();
    const std::vector<float> ref = reference(t.input);
    const bool ok = report(t, got, ref);
    if (verbose && t.input.size() <= 64) {
        print_vector("input   ", t.input);
        print_vector("output  ", got);
        print_vector("expected", ref);
    }
    return ok;
}

struct GpuInfo {
    cudaDeviceProp prop{};
    double peak_gbs = 0;
};

GpuInfo gpu_info() {
    GpuInfo g;
    check(cudaGetDeviceProperties(&g.prop, 0), "cudaGetDeviceProperties");
    int mem_clock_khz = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    g.peak_gbs = 2.0 * mem_clock_khz * 1e3 * (g.prop.memoryBusWidth / 8) / 1e9;
    return g;
}

struct Stats {
    double median, min, max, mean;
};

Stats stats(std::vector<float> ms) {
    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (float x : ms) sum += x;
    size_t n = ms.size();
    double med = n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    return {med, ms.front(), ms.back(), sum / n};
}

// Times solve() with CUDA events on the default stream, like a judge wrapping the call.
// cold = flush L2 before every timed call by writing a buffer larger than L2.
Stats time_solve(DeviceBuffers& b, bool cold, size_t l2_bytes) {
    void* flush = nullptr;
    size_t flush_bytes = std::max<size_t>(l2_bytes * 2, 64 << 20);
    if (cold) check(cudaMalloc(&flush, flush_bytes), "cudaMalloc(flush)");
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    const auto warm_start = std::chrono::steady_clock::now();
    for (int i = 0; i < kWarmup || std::chrono::steady_clock::now() - warm_start < std::chrono::milliseconds(kWarmupMs);
         ++i) {
        b.poison_output();
        call_solve(b);
    }
    std::vector<float> ms;
    for (int i = 0; i < kRuns; ++i) {
        b.poison_output();
        if (cold) check(cudaMemsetAsync(flush, i & 0xff, flush_bytes), "flush L2");
        check(cudaEventRecord(start), "record");
        solve(b.in, b.out, b.n);
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "sync");
        check(cudaGetLastError(), "solve");
        float t;
        check(cudaEventElapsedTime(&t, start, stop), "elapsed");
        ms.push_back(t);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (flush) cudaFree(flush);
    return stats(ms);
}

// ---------------------------------------------------------------------------------------------
// Occupancy report. Achieved occupancy (Nsight Compute) needs GPU performance counters, which
// rented containers usually do not allow. Launch tracing through CUPTI (what nsys uses) does
// work, so for every kernel that solve() launches this records the launch configuration and the
// GPU time, then asks the CUDA occupancy API for the theoretical occupancy.

struct Launch {
    const void* func = nullptr;
    std::string name;
    dim3 grid, block;
    size_t dyn_smem = 0;
    uint32_t correlation = 0;
};

std::vector<Launch> g_launches;
std::map<uint32_t, uint64_t> g_kernel_ns;  // CUPTI correlation id -> kernel GPU time

void CUPTIAPI on_runtime_api(void*, CUpti_CallbackDomain, CUpti_CallbackId cbid, const void* data) {
    const auto* cb = static_cast<const CUpti_CallbackData*>(data);
    if (cb->callbackSite != CUPTI_API_ENTER) return;
    Launch l;
    l.correlation = cb->correlationId;
    switch (cbid) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000: {
            const auto* a = static_cast<const cudaLaunchKernel_v7000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000: {
            const auto* a = static_cast<const cudaLaunchCooperativeKernel_v9000_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->gridDim, l.block = a->blockDim, l.dyn_smem = a->sharedMem;
            break;
        }
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
        case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060: {
            const auto* a = static_cast<const cudaLaunchKernelExC_v11060_params*>(cb->functionParams);
            l.func = a->func, l.grid = a->config->gridDim, l.block = a->config->blockDim;
            l.dyn_smem = a->config->dynamicSmemBytes;
            break;
        }
        default:
            return;
    }
    l.name = cb->symbolName ? cb->symbolName : "?";  // only valid for launch callbacks
    g_launches.push_back(l);
}

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
    *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            const auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
            g_kernel_ns[k->correlationId] = k->end - k->start;
        }
    }
    std::free(buffer);
}

std::string kernel_name(const std::string& mangled) {
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status), std::free);
    std::string n = status == 0 && d ? d.get() : mangled;
    if (n.rfind("void ", 0) == 0) n = n.substr(5);  // template kernels demangle with the return type
    size_t paren = n.find('(');
    return paren == std::string::npos ? n : n.substr(0, paren);
}

std::string dims(dim3 d) {
    if (d.y == 1 && d.z == 1) return std::to_string(d.x);
    if (d.z == 1) return std::to_string(d.x) + "x" + std::to_string(d.y);
    return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z);
}

void run_occupancy(DeviceBuffers& b, const GpuInfo& g, double solve_ms) {
    constexpr int kCalls = 5;
    g_launches.clear();
    g_kernel_ns.clear();
    CUpti_SubscriberHandle sub;
    CUptiResult r = cuptiSubscribe(&sub, on_runtime_api, nullptr);
    if (r == CUPTI_SUCCESS) r = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    if (r != CUPTI_SUCCESS) {
        const char* why = nullptr;
        cuptiGetResultString(r, &why);
        std::printf("\nOccupancy report skipped: CUPTI unavailable (%s)\n", why ? why : "?");
        return;
    }
    cuptiEnableDomain(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    for (int i = 0; i < kCalls; ++i) {
        b.poison_output();
        call_solve(b);
    }
    cuptiActivityFlushAll(1);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiEnableDomain(0, sub, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiUnsubscribe(sub);

    // Group identical launches (same kernel and configuration), in launch order.
    struct Group {
        Launch l;
        std::vector<float> us;
        int launches = 0;
    };
    std::vector<Group> groups;
    for (const Launch& l : g_launches) {
        auto it = std::find_if(groups.begin(), groups.end(), [&](const Group& x) {
            return x.l.func == l.func && x.l.grid.x == l.grid.x && x.l.grid.y == l.grid.y && x.l.grid.z == l.grid.z &&
                   x.l.block.x == l.block.x && x.l.block.y == l.block.y && x.l.block.z == l.block.z &&
                   x.l.dyn_smem == l.dyn_smem;
        });
        if (it == groups.end()) it = groups.insert(groups.end(), Group{l, {}, 0});
        it->launches++;
        auto t = g_kernel_ns.find(l.correlation);
        if (t != g_kernel_ns.end()) it->us.push_back(t->second / 1e3f);
    }

    const cudaDeviceProp& p = g.prop;
    const int max_warps = p.maxThreadsPerMultiProcessor / 32;
    std::printf("\nOccupancy (theoretical: launch configuration + CUDA occupancy API; achieved occupancy needs\n"
                "Nsight Compute performance counters, which rented containers usually do not allow; GPU time is L2 warm)\n");
    std::printf("%-26s %6s %9s %6s %8s %5s %9s %-17s %10s %7s %8s %11s\n", "Kernel", "Calls", "Grid", "Block",
                "DynSmem", "Regs", "Blocks/SM", "Limited by", "Occupancy", "Waves", "GPU fill", "GPU time");
    double kernel_ms_per_call = 0;
    for (const Group& x : groups) {
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, x.l.func);
        const int threads = x.l.block.x * x.l.block.y * x.l.block.z;
        const int warps = (threads + 31) / 32;
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, x.l.func, threads, x.l.dyn_smem);

        // Each resource on its own, to name the limiter.
        const int by_blocks = p.maxBlocksPerMultiProcessor;
        const int by_threads = p.maxThreadsPerMultiProcessor / (warps * 32);
        const int regs_per_warp = (a.numRegs * 32 + 255) / 256 * 256;
        const int by_regs = a.numRegs ? p.regsPerMultiprocessor / regs_per_warp / warps : INT_MAX;
        const size_t smem_block = (a.sharedSizeBytes + x.l.dyn_smem + p.reservedSharedMemPerBlock + 127) / 128 * 128;
        const int by_smem = static_cast<int>(p.sharedMemPerMultiprocessor / smem_block);
        std::string limiter;
        auto add = [&](int v, const char* what) {
            if (v == per_sm) limiter += limiter.empty() ? what : std::string("+") + what;
        };
        add(by_threads, "threads");
        add(by_regs, "registers");
        add(by_smem, "shared mem");
        add(by_blocks, "block cap");
        if (per_sm == 0) limiter = "cannot launch";
        if (limiter.empty()) limiter = "?";

        const long long total_blocks = 1LL * x.l.grid.x * x.l.grid.y * x.l.grid.z;
        const long long capacity = 1LL * per_sm * p.multiProcessorCount;
        const double occupancy = 100.0 * per_sm * warps / max_warps;
        const double waves = capacity ? double(total_blocks) / capacity : 0;
        const double fill = capacity ? 100.0 * std::min(total_blocks, capacity) / capacity : 0;
        std::vector<float> us = x.us;
        double med_us = us.empty() ? 0 : stats(us).median;
        kernel_ms_per_call += med_us * 1e-3 * x.launches / kCalls;

        std::string name = kernel_name(x.l.name);
        if (name.size() > 26) name = name.substr(0, 23) + "...";
        std::printf("%-26s %6.0f %9s %6s %6zu B %5d %9d %-17s %9.0f%% %7.2f %7.1f%% %8.4f ms\n", name.c_str(),
                    double(x.launches) / kCalls, dims(x.l.grid).c_str(), dims(x.l.block).c_str(), x.l.dyn_smem,
                    a.numRegs, per_sm, limiter.c_str(), occupancy, waves, fill, med_us * 1e-3);
    }
    if (groups.empty()) {
        std::printf("(no kernel launches recorded)\n");
        return;
    }
    std::printf("Calls = launches per solve() call. Occupancy = resident warps per SM / %d when the SM is full.\n"
                "Waves = blocks / (Blocks/SM x %d SMs). GPU fill = share of the first wave's block slots that are used,\n"
                "so a small grid shows up as low GPU fill even when Occupancy is high.\n",
                max_warps, p.multiProcessorCount);
    std::printf("Kernel GPU time per solve() call: %.4f ms; solve() as timed above (L2 warm): %.4f ms;\n"
                "the difference is launch, memset and synchronization overhead.\n",
                kernel_ms_per_call, solve_ms);
}

bool run_perf() {
    GpuInfo g = gpu_info();
    std::printf("Performance test: N = 250,000, U(-100, 100)  (at least %d warmup calls and %d ms, then %d timed calls each)\n",
                kWarmup, kWarmupMs, kRuns);
    Test t{"performance (N=250000)", uniform(kPerfN, -100.0f, 100.0f, 8)};
    if (!run_test(t, false)) return false;
    const std::vector<float> ref = reference(t.input);
    DeviceBuffers b(t);
    const double bytes = 2.0 * 4.0 * kPerfN;  // read input once, write output once: 2 MB
    const char* label[2] = {"L2 warm (repeated calls)", "L2 cold (L2 flushed)  "};
    double warm_ms = 0;
    for (int cold = 0; cold < 2; ++cold) {
        Stats s = time_solve(b, cold, g.prop.l2CacheSize);
        if (!cold) warm_ms = s.median;
        std::printf("  %s  median %.4f ms  (min %.4f, mean %.4f, max %.4f)  effective %.0f GB/s = %.1f%% of peak\n",
                    label[cold], s.median, s.min, s.mean, s.max, bytes / (s.median * 1e-3) / 1e9,
                    100.0 * bytes / (s.median * 1e-3) / 1e9 / g.peak_gbs);
    }
    std::printf("  (effective bandwidth counts 2 MB: reading input once and writing output once, %.1f us at peak\n"
                "   bandwidth. The test is bound by kernel launches and cross-block synchronization, not bandwidth)\n",
                bytes / g.peak_gbs / 1e3);
    run_occupancy(b, g, warm_ms);
    b.poison_output();
    if (!call_solve(b)) return false;
    if (compare(b.read_output(), ref).mismatches) {
        std::printf("FAIL  output after timing runs is wrong (state leaking between calls?)\n");
        return false;
    }
    return true;
}

void print_gpu() {
    GpuInfo g = gpu_info();
    std::printf("GPU: %s, %d SMs, L2 %d MB, peak memory bandwidth %.0f GB/s\n", g.prop.name, g.prop.multiProcessorCount,
                g.prop.l2CacheSize >> 20, g.peak_gbs);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout and stderr in order when piped
    std::string mode = argc > 1 ? argv[1] : "submit";
    if (const char* e = std::getenv("HARNESS_GUARDS")) g_guards = std::strcmp(e, "0") != 0;
    print_gpu();
    if (!g_guards) std::printf("Out-of-bounds guards off (HARNESS_GUARDS=0)\n");
    if (mode == "example") return run_test({"example (N=4)", {1, 2, 3, 4}}, true) ? 0 : 1;
    bool ok = true;
    if (mode == "functional" || mode == "submit") {
        auto tests = functional_tests();
        int passed = 0;
        for (const auto& t : tests) passed += run_test(t, false);
        std::printf("Functional tests: %d/%zu passed\n", passed, tests.size());
        ok = passed == static_cast<int>(tests.size());
        if (!ok) return 1;
    }
    if (mode == "perf" || mode == "submit") ok = run_perf();
    return ok ? 0 : 1;
}
