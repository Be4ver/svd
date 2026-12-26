#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include "acl/acl.h"
#include "aclrtlaunch_batched_cgesvdj.h"
#include "panel.hpp"

namespace fs = std::filesystem;
using namespace bcj;
using Clock = std::chrono::steady_clock;

struct Config {
    int m, n, batch, device = 0, maxSweeps = 80, width = 0, warmup = 0, repeat = 1;
    float tol = 5e-7f;
    bool valuesOnly = false, withU = false, sort = true, planOnly = false;
    fs::path input = "input", output = "output";
};

static int Integer(const std::string& s)
{
    size_t used;
    int value = std::stoi(s, &used);
    if (used != s.size()) throw std::invalid_argument("invalid integer: " + s);
    return value;
}

static Config Parse(int argc, char** argv)
{
    if (argc < 4) throw std::invalid_argument(
        "usage: batched_cgesvdj_main m n batch [--device D] [--input-dir DIR] [--output-dir DIR] "
        "[--compute-u|--compute-q|--values-only] [--sort|--no-sort] [--max-sweeps N] "
        "[--tol X] [--panel-width W] [--warmup N] [--repeat N] [--plan-only]");
    Config c{Integer(argv[1]), Integer(argv[2]), Integer(argv[3])};
    for (int i = 4; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--compute-u" || key == "--compute-q") c.withU = true;
        else if (key == "--values-only") c.valuesOnly = true;
        else if (key == "--sort" || key == "--no-sort") c.sort = key == "--sort";
        else if (key == "--plan-only") c.planOnly = true;
        else {
            if (++i == argc) throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[i];
            if (key == "--input-dir") c.input = value;
            else if (key == "--output-dir") c.output = value;
            else if (key == "--device") c.device = Integer(value);
            else if (key == "--max-sweeps") c.maxSweeps = Integer(value);
            else if (key == "--panel-width") c.width = Integer(value);
            else if (key == "--repeat") c.repeat = Integer(value);
            else if (key == "--warmup") c.warmup = Integer(value);
            else if (key == "--tol") {
                size_t used;
                c.tol = std::stof(value, &used);
                if (used != value.size()) throw std::invalid_argument("invalid tolerance");
            } else throw std::invalid_argument("unknown option: " + key);
        }
    }
    if (c.m < 1 || c.n < 1 || c.m > 32 || c.n > 32 || c.batch < 1 || c.device < 0 ||
        c.maxSweeps < 1 || c.maxSweeps > 200 || c.repeat < 1 || c.repeat > 100 ||
        c.warmup < 0 || c.warmup > 100 || !(c.tol >= 1e-8f && c.tol <= 1e-2f))
        throw std::invalid_argument("invalid dimensions, batch, device, sweep, repeat or tolerance");
    if (c.valuesOnly && c.withU)
        throw std::invalid_argument("--values-only conflicts with --compute-u or --compute-q");
    return c;
}

static void Check(aclError code, const char* call)
{
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string(call) + " failed: ACL " + std::to_string(code));
}
#define ACL_CHECK(expr) Check((expr), #expr)

struct Runtime {
    int device = -1;
    aclrtStream stream = nullptr;
    aclrtEvent begin = nullptr, end = nullptr;
    Runtime() { ACL_CHECK(aclInit(nullptr)); }
    Runtime(const Runtime&) = delete;
    void Open(int id)
    {
        ACL_CHECK(aclrtSetDevice(id));
        device = id;
        ACL_CHECK(aclrtCreateStream(&stream));
        ACL_CHECK(aclrtCreateEvent(&begin));
        ACL_CHECK(aclrtCreateEvent(&end));
    }
    ~Runtime()
    {
        if (end) aclrtDestroyEvent(end);
        if (begin) aclrtDestroyEvent(begin);
        if (stream) aclrtDestroyStream(stream);
        if (device >= 0) aclrtResetDevice(device);
        aclFinalize();
    }
};

struct Buffer {
    void* ptr = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n)
    {
        if (n) ACL_CHECK(aclrtMalloc(&ptr, n, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) aclrtFree(ptr); }
    void Download(void* dst, size_t n) const
    {
        ACL_CHECK(aclrtMemcpy(dst, n, ptr, n, ACL_MEMCPY_DEVICE_TO_HOST));
    }
};

struct Metrics {
    std::vector<double> kernelMs;
    uint64_t cycles[TraceWords]{};
    int maxSweeps = 0, chunks = 0;

    void AddTrace(const Chunk& chunk, int panels, int workers, int first)
    {
        for (int j = 0; j < panels; ++j) {
            const auto* t = chunk.trace.data() + j * TraceWords;
            if (t[PanelId] != unsigned(j) || t[WorkerId] != unsigned(j % workers) ||
                !t[Sweeps] || t[Sweeps] > 200)
                throw std::runtime_error("invalid device completion record");
            if (t[LastRotations])
                throw std::runtime_error("Jacobi did not converge in panel " + std::to_string(first + j)
                    + " after " + std::to_string(t[Sweeps]) + " sweeps, last rotations="
                    + std::to_string(t[LastRotations]));
            maxSweeps = std::max(maxSweeps, int(t[Sweeps]));
            for (int f = LoadCycles; f <= StoreCycles; ++f) cycles[f] += t[f];
        }
        ++chunks;
    }

    std::string Json(const Config& c, const Plan& p, double wallMs) const
    {
        auto times = kernelMs;
        std::sort(times.begin(), times.end());
        double median = (times[times.size()/2] + times[(times.size()-1)/2]) * 0.5;
        std::ostringstream s;
        s << std::setprecision(9) << std::boolalpha
          << "{\n  \"m\": " << c.m << ", \"n\": " << c.n << ", \"batch\": " << c.batch
          << ", \"device\": " << c.device << ", \"compute_u\": " << c.withU
          << ", \"values_only\": " << c.valuesOnly << ", \"sort\": " << c.sort
          << ",\n  \"panel_width\": " << p.width << ", \"panels\": " << p.panels
          << ", \"chunks\": " << chunks << ", \"max_workers\": " << std::min(p.panels, kWorkers)
          << ", \"tol\": " << c.tol << ", \"converged\": true, \"max_sweeps_used\": " << maxSweeps
          << ",\n  \"last_run_aiv_cycles\": {\"load\": " << cycles[LoadCycles]
          << ", \"solve\": " << cycles[SolveCycles] << ", \"normalize\": " << cycles[NormalizeCycles]
          << ", \"store\": " << cycles[StoreCycles] << ", \"cross_core_wait\": 0},"
          << "\n  \"wall_ms\": " << wallMs << ", \"warmup\": " << c.warmup
          << ", \"median_kernel_ms\": " << median << ", \"kernel_ms\": [";
        for (size_t i = 0; i < kernelMs.size(); ++i) s << (i ? ", " : "") << kernelMs[i];
        s << "]\n}\n";
        return s.str();
    }
};

// Stage outputs in a private directory. Bad input or a failed sweep must not
// publish a partial batch or replace a previously successful run.
struct Results {
    fs::path root, stage;
    std::ofstream s, u, vh;

    explicit Results(const fs::path& dir) : root(dir), stage(dir / (".bcj-" + std::to_string(getpid())))
    {
        fs::create_directories(root);
        if (!fs::create_directory(stage)) throw std::runtime_error("output staging directory exists");
    }
    ~Results()
    {
        std::error_code ec;
        for (auto file : {"sigma.bin", "U.bin", "Vh.bin", "metrics.json"})
            fs::remove(stage / file, ec);
        fs::remove(stage, ec);
    }
    void Open(const Plan& p)
    {
        s.open(stage / "sigma.bin", std::ios::binary);
        if (p.withU) u.open(stage / "U.bin", std::ios::binary);
        if (p.vectors) vh.open(stage / "Vh.bin", std::ios::binary);
    }
    void Append(const Chunk& chunk, int count)
    {
        const auto& p = chunk.plan;
        s.write(reinterpret_cast<const char*>(chunk.sigma.data()), count * p.k * sizeof(float));
        if (p.withU) u.write(reinterpret_cast<const char*>(chunk.u.data()), count * p.m * p.k * sizeof(Complex));
        if (p.vectors) vh.write(reinterpret_cast<const char*>(chunk.vh.data()), count * p.k * p.n * sizeof(Complex));
        if (!s || !u || !vh) throw std::runtime_error("failed writing SVD output");
    }
    void Publish(const std::string& json)
    {
        for (auto file : {&s, &u, &vh}) {
            if (file->is_open()) file->close();
            if (!*file) throw std::runtime_error("cannot flush SVD output");
        }
        std::ofstream metrics(stage / "metrics.json");
        metrics << json;
        metrics.close();
        if (!metrics) throw std::runtime_error("cannot write metrics.json");
        for (auto name : {"sigma.bin", "U.bin", "Vh.bin", "metrics.json"}) {
            if (fs::exists(stage / name)) fs::rename(stage / name, root / name);
            else if (fs::is_regular_file(root / name)) fs::remove(root / name);
        }
    }
};

static void Run(const Config& c)
{
    const auto started = Clock::now();
    const Plan p(c.m, c.n, c.batch, c.valuesOnly, c.withU, c.width);
    std::cout << "BatchedCgesvdj " << c.m << 'x' << c.n << " batch=" << c.batch
              << " order=" << p.order << " row_length=" << p.length << " panel_width=" << p.width
              << " panels=" << p.panels << " chunk_panels=" << p.chunkPanels << '\n';
    if (c.planOnly) return;
    static_assert(sizeof(Complex) == 2 * sizeof(float));
    std::ifstream file(c.input / "A_batch.bin", std::ios::binary | std::ios::ate);
    const auto size = static_cast<int64_t>(c.batch) * p.m * p.n * sizeof(Complex);
    if (!file || file.tellg() != static_cast<std::streamoff>(size))
        throw std::runtime_error("missing or incorrectly sized A_batch.bin");
    file.seekg(0);
    Chunk chunk(p);
    Results result(c.output);
    result.Open(p);
    Runtime rt;
    rt.Open(c.device);
    Buffer input(chunk.packed.size() * sizeof(float)), output(p.vectors ? input.bytes : 0),
           sigma(chunk.rawNorms.size() * sizeof(float)), status(chunk.trace.size() * sizeof(uint64_t));
    Metrics metrics;
    metrics.kernelMs.resize(c.repeat);
    for (int first = 0; first < p.panels;) {
        const int panels = std::min(p.chunkPanels, p.panels - first);
        const int count = std::min(c.batch - first * p.width, panels * p.width);
        const int workers = std::min(kWorkers, panels);
        const int flags = int(p.vectors) | (int(p.normalize) << 1);
        const size_t bytes = panels * 2 * p.plane * sizeof(float);
        file.read(reinterpret_cast<char*>(chunk.input.data()), count * p.m * p.n * sizeof(Complex));
        if (!file) throw std::runtime_error("short read in A_batch.bin");
        chunk.Pack(count, panels);
        ACL_CHECK(aclrtMemcpy(input.ptr, input.bytes, chunk.packed.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        for (int rep = -c.warmup; rep < c.repeat; ++rep) {
            ACL_CHECK(aclrtMemset(status.ptr, status.bytes, 0xff, panels * TraceWords * sizeof(uint64_t)));
            ACL_CHECK(aclrtRecordEvent(rt.begin, rt.stream));
            ACL_CHECK(aclrtlaunch_batched_cgesvdj(workers, rt.stream, input.ptr, sigma.ptr,
                output.ptr, status.ptr, panels, workers, p.order, p.cols, p.length, p.width,
                c.maxSweeps, c.tol, flags));
            ACL_CHECK(aclrtRecordEvent(rt.end, rt.stream));
            ACL_CHECK(aclrtSynchronizeStream(rt.stream));
            float ms;
            ACL_CHECK(aclrtEventElapsedTime(&ms, rt.begin, rt.end));
            if (rep >= 0) metrics.kernelMs[rep] += ms;
        }
        status.Download(chunk.trace.data(), panels * TraceWords * sizeof(uint64_t));
        metrics.AddTrace(chunk, panels, workers, first);
        sigma.Download(chunk.rawNorms.data(), panels * p.normSize * sizeof(float));
        if (p.vectors) output.Download(chunk.packed.data(), bytes);
        chunk.Unpack(count, c.sort);
        result.Append(chunk, count);
        first += panels;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    const auto json = metrics.Json(c, p, ms);
    result.Publish(json);
    std::cout << json;
}

int main(int argc, char** argv)
{
    try {
        Run(Parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "BatchedCgesvdj: " << e.what() << '\n';
        return 1;
    }
}
