#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_batched_gesvdj_small.h"
#include "host_postprocess.hpp"
#include "small_path_contract.hpp"
#include "small_common.hpp"

using namespace batched_gesvdj;

static void Check(aclError code, const char* name)
{
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string(name) + " failed: ACL " + std::to_string(code));
}
#define ACL_CHECK(x) Check((x), #x)

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t size) : bytes(size)
    {
        if (bytes) ACL_CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~DeviceBuffer() { if (ptr) aclrtFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    void Upload(const void* source)
    { if (bytes) ACL_CHECK(aclrtMemcpy(ptr, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void Download(void* destination) const
    { if (bytes) ACL_CHECK(aclrtMemcpy(destination, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST)); }
};

struct Runtime {
    int device;
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    explicit Runtime(int id) : device(id)
    {
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device));
        ACL_CHECK(aclrtCreateContext(&context, device));
        ACL_CHECK(aclrtCreateStream(&stream));
    }
    ~Runtime()
    {
        if (stream) aclrtDestroyStream(stream);
        if (context) aclrtDestroyContext(context);
        aclrtResetDevice(device);
        aclFinalize();
    }
};

struct Config {
    int rows = 0, cols = 0, batch = 0, device = 0, block = 16, sweeps = 200, repeat = 5;
    float tol = std::numeric_limits<float>::epsilon();
    bool q = false, sort = true, fixed = false, planOnly = false;
    std::string input = "input", output = "output";
};

static int Integer(const char* value)
{
    size_t used = 0;
    const int result = std::stoi(value, &used);
    if (value[used]) throw std::runtime_error("invalid integer");
    return result;
}

static Config Parse(int argc, char** argv)
{
    if (argc < 4) throw std::runtime_error(
        "usage: batched_gesvdj_main m n batch [--device 0] [--compute-q] "
        "[--sort|--no-sort] [--max-sweeps N] [--tol X] [--fixed-sweeps] "
        "[--repeat N] [--input-dir DIR] [--output-dir DIR] [--plan-only]");
    Config c;
    c.rows = Integer(argv[1]); c.cols = Integer(argv[2]); c.batch = Integer(argv[3]);
    for (int i = 4; i < argc;) {
        const std::string option = argv[i++];
        if (option == "--compute-q" || option == "--compute-u") { c.q = true; continue; }
        if (option == "--sort") { c.sort = true; continue; }
        if (option == "--no-sort") { c.sort = false; continue; }
        if (option == "--fixed-sweeps") { c.fixed = true; continue; }
        if (option == "--plan-only") { c.planOnly = true; continue; }
        if (i == argc) throw std::runtime_error("missing value for " + option);
        const char* value = argv[i++];
        if (option == "--device") c.device = Integer(value);
        else if (option == "--block") c.block = Integer(value);
        else if (option == "--max-sweeps") c.sweeps = Integer(value);
        else if (option == "--repeat") c.repeat = Integer(value);
        else if (option == "--input-dir") c.input = value;
        else if (option == "--output-dir") c.output = value;
        else if (option == "--tol") c.tol = std::stof(value);
        else throw std::runtime_error("unknown option " + option);
    }
    if (c.rows < 1 || c.rows > 32 || c.cols < 1 || c.cols > 32 || c.batch < 1 ||
        c.device < 0 || c.device > 1 || c.block < 16 || c.block > 64 ||
        c.sweeps < 1 || c.sweeps > 200 || c.repeat < 1 || c.repeat > 100 ||
        !std::isfinite(c.tol) || c.tol < 1e-8f || c.tol > 1e-2f)
        throw std::runtime_error("only finite 1..32 by 1..32 batches are supported");
    return c;
}

template<class T> static void Write(const std::filesystem::path& path,
    const std::vector<T>& values)
{
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    if (!stream) throw std::runtime_error("cannot write " + path.string());
}

static std::vector<float> ReadInput(const Config& c)
{
    std::vector<float> data(static_cast<size_t>(c.batch) * c.rows * c.cols);
    std::ifstream input(std::filesystem::path(c.input) / "A_batch.bin", std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(data.size() * sizeof(float)))
        throw std::runtime_error("input/A_batch.bin missing or has the wrong size");
    input.seekg(0);
    input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
    if (!input || !std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("input contains nonfinite values or could not be read");
    return data;
}

static void Run(const Config& c)
{
    const int d = SmallGramOrderForRows(c.rows);
    const int width = SmallUbBatchWidth(d);
    const int residentWidth = SmallResidentTailWidth(d);
    const int queueDepth = 2 * width;
    const int queueSlots = 20 * queueDepth;
    const int syncLines = 140 + queueSlots;
    const size_t matrixBytes = static_cast<size_t>(c.batch) * d * 32 * sizeof(float);
    const size_t gramBytes = static_cast<size_t>(queueSlots) * d * d * sizeof(float);
    const size_t rotationBytes = gramBytes;
    const size_t qBytes = c.q ? static_cast<size_t>(c.batch) * d * d * sizeof(float) : 0;
    auto input = ReadInput(c);
    if (c.planOnly) {
        std::cout << "{\"small_batch\":true,\"rows_pad\":" << d
            << ",\"cols_pad\":32,\"small_ub_batch_matrices\":" << width
            << ",\"resident_tail_width\":" << residentWidth
            << ",\"queue_depth_per_core\":" << queueDepth
            << ",\"queue_slots\":" << queueSlots << "}\n";
        return;
    }

    Runtime runtime(c.device);
    int64_t aicCount = 0, aivCount = 0;
    ACL_CHECK(aclrtGetDeviceInfo(c.device, ACL_DEV_ATTR_AICORE_CORE_NUM, &aicCount));
    ACL_CHECK(aclrtGetDeviceInfo(c.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &aivCount));
    if (aicCount != 20 || aivCount != 40)
        throw std::runtime_error("BatchedGesvdj requires 910B3: 20 AIC / 40 AIV");

    DeviceBuffer inputDev(input.size() * sizeof(float)); inputDev.Upload(input.data());
    std::vector<uint32_t> residentGatherTemplates(8 * 8 * 32);
    for (int32_t residentCount = 1; residentCount <= 8; ++residentCount) {
        const size_t templateOffset = static_cast<size_t>(residentCount - 1) * 8 * 32;
        for (int32_t lane = 0; lane < 8; ++lane) {
            for (int32_t column = 0; column < 32; ++column) {
                residentGatherTemplates[templateOffset + lane * 32 + column] =
                    SmallResidentGatherLaneOffsetBytes(residentCount, lane, column);
            }
        }
    }
    DeviceBuffer residentGatherTemplatesDev(residentGatherTemplates.size() * sizeof(uint32_t));
    residentGatherTemplatesDev.Upload(residentGatherTemplates.data());
    DeviceBuffer matrix(matrixBytes), gram(gramBytes), rotations(rotationBytes),
        scales(static_cast<size_t>(c.batch) * 8 * sizeof(float)),
        sigma(static_cast<size_t>(c.batch) * c.rows * sizeof(float)),
        vt(input.size() * sizeof(float)), bout(input.size() * sizeof(float)),
        q(qBytes), qout(c.q ? static_cast<size_t>(c.batch) * c.rows * c.rows * sizeof(float) : 0),
        status(40 * 8 * sizeof(int32_t)), sync(static_cast<size_t>(syncLines) * 64);

    std::vector<float> kernelMs;
    aclrtEvent begin = nullptr, end = nullptr;
    ACL_CHECK(aclrtCreateEvent(&begin)); ACL_CHECK(aclrtCreateEvent(&end));
    std::cout << "BatchedGesvdj " << c.rows << 'x' << c.cols << " batch=" << c.batch
        << " gram=" << d << " ub_batch=" << width << " resident_tail_width="
        << residentWidth << " queue_depth=" << queueDepth << std::endl;
    for (int rep = 0; rep < c.repeat; ++rep) {
        ACL_CHECK(aclrtMemset(status.ptr, status.bytes, 0xff, status.bytes));
        ACL_CHECK(aclrtMemset(sync.ptr, sync.bytes, 0, sync.bytes));
        ACL_CHECK(aclrtRecordEvent(begin, runtime.stream));
        ACL_CHECK(aclrtlaunch_batched_gesvdj_small(20, runtime.stream,
            inputDev.ptr, matrix.ptr, gram.ptr, rotations.ptr, scales.ptr, sigma.ptr,
            vt.ptr, status.ptr, bout.ptr, q.ptr, qout.ptr, sync.ptr,
            residentGatherTemplatesDev.ptr, c.rows, c.cols, c.batch, d, queueDepth,
            c.sweeps, c.tol,
            c.fixed ? 1 : 0, c.q ? 1 : 0));
        ACL_CHECK(aclrtRecordEvent(end, runtime.stream));
        ACL_CHECK(aclrtSynchronizeStream(runtime.stream));
        float elapsed = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&elapsed, begin, end));
        kernelMs.push_back(elapsed);
    }
    ACL_CHECK(aclrtDestroyEvent(begin)); ACL_CHECK(aclrtDestroyEvent(end));

    std::vector<int32_t> states(40 * 8);
    status.Download(states.data());
    int maxSweeps = 0;
    int maxRemainingRotations = 0;
    bool converged = true;
    for (int worker = 0; worker < 40; ++worker) {
        const int32_t* state = states.data() + worker * 8;
        if (state[3] != kSmallWorkerDone || state[0] < 0 || state[0] > c.sweeps ||
            state[2] < 0 || (state[1] != 0 && state[1] != 1))
            throw std::runtime_error("invalid AIV completion or local AIC/AIV timeout");
        maxSweeps = std::max(maxSweeps, state[0]);
        converged = converged && state[1] != 0;
        maxRemainingRotations = std::max(maxRemainingRotations, state[4]);
    }
    int completed = 0;
    for (int worker = 0; worker < 40; ++worker) completed += states[worker * 8 + 2];
    if (completed != c.batch) throw std::runtime_error("small queue lost or duplicated matrices");

    std::filesystem::create_directories(c.output);
    std::vector<float> rawSigma(static_cast<size_t>(c.batch) * c.rows);
    std::vector<float> rawVt(input.size());
    std::vector<float> rotated(input.size());
    sigma.Download(rawSigma.data()); vt.Download(rawVt.data()); bout.Download(rotated.data());
    HostSvdRows output = PostprocessSvdRows(rawSigma, rawVt,
        c.rows, c.cols, c.batch, c.sort);
    Write(std::filesystem::path(c.output) / "B_rot.bin", rotated);
    Write(std::filesystem::path(c.output) / "sigma.bin", output.sigma);
    Write(std::filesystem::path(c.output) / "Vt.bin", output.vt);
    if (c.q) {
        std::vector<float> qoutHost(static_cast<size_t>(c.batch) * c.rows * c.rows);
        qout.Download(qoutHost.data());
        Write(std::filesystem::path(c.output) / "Q.bin", qoutHost);
        Write(std::filesystem::path(c.output) / "Q_order.bin", output.qOrder);
    } else {
        std::filesystem::remove(std::filesystem::path(c.output) / "Q.bin");
        std::filesystem::remove(std::filesystem::path(c.output) / "Q_order.bin");
    }

    std::ofstream metrics(std::filesystem::path(c.output) / "metrics.json");
    metrics << std::setprecision(9) << "{\"rows\":" << c.rows << ",\"cols\":" << c.cols
        << ",\"batch\":" << c.batch << ",\"compute_q\":" << (c.q ? "true" : "false")
        << ",\"sort_enabled\":" << (c.sort ? "true" : "false")
        << ",\"converged\":" << (converged ? "true" : "false")
        << ",\"completed_matrices\":" << completed
        << ",\"worker_completed_counts\":[";
    for (int worker = 0; worker < 40; ++worker)
        metrics << (worker ? "," : "") << states[worker * 8 + 2];
    metrics << "]"
        << ",\"sweeps\":" << maxSweeps << ",\"kernel_launches_per_run\":1"
        << ",\"max_remaining_rotations\":" << maxRemainingRotations
        << ",\"resident_gather_template_h2d_bytes\":"
        << residentGatherTemplatesDev.bytes
        << ",\"resident_gather_template_layout\":\"[tailCount=1..8][lane=0..7][column=0..31] uint32 byte offsets\""
        << ",\"launch_aic\":20,\"launch_aiv\":40,\"schedule\":\"resident_order8_gram_order16_32\""
        << ",\"stream_ms\":[";
    for (size_t i = 0; i < kernelMs.size(); ++i) metrics << (i ? "," : "") << kernelMs[i];
    metrics << "],\"group_sweeps\":[" << maxSweeps << "],\"l2_plan\":{\"small_batch\":true"
        << ",\"aiv_prelude_sweeps\":" << SmallGramPreludeSweepTarget(d)
        << ",\"small_ub_batch_matrices\":" << width << ",\"resident_tail_width\":" << residentWidth
        << ",\"small_queue_slots_per_core\":" << queueDepth << ",\"queue_slots\":" << queueSlots
        << ",\"rows_pad\":" << d << ",\"cols_pad\":32}}\n";
}

int main(int argc, char** argv)
{
    try { Run(Parse(argc, argv)); return 0; }
    catch (const std::exception& e) { std::cerr << "[ERROR] " << e.what() << '\n'; return 1; }
}
