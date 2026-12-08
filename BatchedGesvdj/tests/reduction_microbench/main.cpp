#include <algorithm>
#include <acl/acl.h>
#include <aclrtlaunch_reduction_microbench.h>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
constexpr int32_t kRows = 128;
constexpr int32_t kCols = 32;
constexpr int32_t kInputFloats = kRows * kCols;
constexpr int32_t kOutputFloats = 896;
constexpr int32_t kBlocks = 40;
constexpr int32_t kIterations = 256;
constexpr int32_t kSamples = 7;

void Check(aclError code, const char* name)
{
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string(name) + " failed with ACL error " +
            std::to_string(code));
}
#define ACL_CHECK(x) Check((x), #x)

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t size) : bytes(size)
    {
        ACL_CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~DeviceBuffer() { if (ptr) aclrtFree(ptr); }
    void Upload(const void* src)
    { ACL_CHECK(aclrtMemcpy(ptr, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void Download(void* dst) const
    { ACL_CHECK(aclrtMemcpy(dst, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST)); }
};

std::vector<float> MakeInput(bool crossTerm, std::vector<double>& expected)
{
    std::vector<float> input(kInputFloats);
    expected.assign(kRows, 0.0);
    for (int32_t row = 0; row < kRows; ++row) {
        for (int32_t col = 0; col < kCols; ++col) {
            const double u = std::sin((row + 1) * 0.137 + (col + 3) * 0.071) *
                (1.0 + (row % 7) * 0.03);
            const double v = std::cos((row + 2) * 0.091 - (col + 1) * 0.053) *
                (0.7 + (col % 5) * 0.04);
            const double product = crossTerm ? u * v : u * u;
            const float rounded = static_cast<float>(product);
            input[row * kCols + col] = rounded;
            expected[row] += static_cast<double>(rounded);
        }
    }
    return input;
}

double Median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void RunCase(int32_t device, int32_t mode, bool crossTerm,
    std::vector<float>& wholeReference)
{
    std::vector<double> expected;
    const auto input = MakeInput(crossTerm, expected);
    DeviceBuffer inputDev(input.size() * sizeof(float));
    DeviceBuffer outputDev(kBlocks * kOutputFloats * sizeof(float));
    inputDev.Upload(input.data());

    aclrtStream stream = nullptr;
    aclrtEvent begin = nullptr, end = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    ACL_CHECK(aclrtCreateEvent(&begin));
    ACL_CHECK(aclrtCreateEvent(&end));
    std::vector<double> timings;
    std::vector<float> result(kBlocks * kOutputFloats);
    for (int32_t sample = 0; sample < kSamples; ++sample) {
        ACL_CHECK(aclrtRecordEvent(begin, stream));
        ACL_CHECK(aclrtlaunch_reduction_microbench(kBlocks, stream,
            inputDev.ptr, outputDev.ptr, mode, kIterations));
        ACL_CHECK(aclrtRecordEvent(end, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        float elapsed = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&elapsed, begin, end));
        timings.push_back(elapsed);
        outputDev.Download(result.data());
    }
    ACL_CHECK(aclrtDestroyEvent(begin));
    ACL_CHECK(aclrtDestroyEvent(end));
    ACL_CHECK(aclrtDestroyStream(stream));

    double maxAbs = 0.0;
    double maxRel = 0.0;
    double maxWholeDiff = 0.0;
    for (int32_t row = 0; row < kRows; ++row) {
        const double actual = result[(mode == 0 ? 768 : 768) + row];
        maxAbs = std::max(maxAbs, std::abs(actual - expected[row]));
        maxRel = std::max(maxRel, std::abs(actual - expected[row]) /
            std::max(std::abs(expected[row]), 1.0e-8));
        if (mode == 0) wholeReference[row] = result[768 + row];
        else maxWholeDiff = std::max(maxWholeDiff,
            std::abs(actual - wholeReference[row]));
    }
    const bool accuracyPass = maxAbs <= 2.0e-5 &&
        (mode == 0 || maxWholeDiff <= 2.0e-5);
    std::cout << "mode=" << (mode == 0 ? "whole" : "block_pair")
        << " dataset=" << (crossTerm ? "cross" : "norm")
        << " median_ms=" << std::fixed << std::setprecision(6) << Median(timings)
        << " max_abs_error=" << std::scientific << std::setprecision(6) << maxAbs
        << " max_rel_error=" << maxRel
        << " max_vs_whole=" << maxWholeDiff << " accuracy="
        << (accuracyPass ? "PASS" : "FAIL") << " iterations=" << kIterations
        << " samples=" << kSamples << "\n";
    if (!accuracyPass)
        std::cerr << "accuracy check failed for " << (mode == 0 ? "whole" : "candidate")
            << "; diagnostic stage data follows.\n";
    if (!accuracyPass && mode != 0) {
        for (const auto [label, begin, length] : {
                 std::tuple<const char*, int, int>{"stage1", 0, 512},
                 {"stage2", 512, 256}, {"final", 768, 128}}) {
            int nonzero = 0, first = -1, last = -1;
            for (int i = 0; i < length; ++i) {
                if (std::abs(result[begin + i]) > 1.0e-8f) {
                    ++nonzero;
                    if (first < 0) first = i;
                    last = i;
                }
            }
            std::cout << "  " << label << " nonzero=" << nonzero
                << " first=" << first << " last=" << last << " samples:";
            for (int i = 0; i < length &&
                    (std::string(label) != "stage1" || i < 64); ++i)
                if (std::abs(result[begin + i]) > 1.0e-8f)
                    std::cout << ' ' << i << ':' << result[begin + i];
            std::cout << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc > 2) throw std::runtime_error("usage: reduction_microbench [device]");
        const int32_t device = argc == 2 ? std::stoi(argv[1]) : 0;
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(device));
        std::vector<float> wholeReference(kRows);
        RunCase(device, 0, false, wholeReference);
        RunCase(device, 1, false, wholeReference);
        RunCase(device, 0, true, wholeReference);
        RunCase(device, 1, true, wholeReference);
        ACL_CHECK(aclrtResetDevice(device));
        ACL_CHECK(aclFinalize());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "reduction microbenchmark failed: " << error.what() << "\n";
        return 1;
    }
}
