#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "gram_refinement_options.hpp"
#include "precision_tolerance.hpp"
#include "qr_auto_policy.hpp"
#include "pair_version_cache.hpp"
#include "pair_schedule_policy.hpp"
#include "mixed_final_q_policy.hpp"
#include "mp_pipeline_policy.hpp"
#include "stage3_profile_options.hpp"
#include "stage3_profile_export.hpp"
#ifndef SVD_ENABLE_GRAM_REFINEMENT
#define SVD_ENABLE_GRAM_REFINEMENT 1
#endif
#include "aclrtlaunch_blocked_jacobi_fused.h"

static void Check(aclError status, const char* what)
{
    if (status != ACL_SUCCESS) throw std::runtime_error(std::string(what) + ": ACL " + std::to_string(status));
}
#define ACL(call) Check((call), #call)

struct Runtime {
    int device; aclrtContext context = nullptr; aclrtStream stream = nullptr;
    explicit Runtime(int d) : device(d) {
        ACL(aclInit(nullptr)); ACL(aclrtSetDevice(device));
        ACL(aclrtCreateContext(&context, device)); ACL(aclrtCreateStream(&stream));
    }
    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (context) aclrtDestroyContext(context);
        aclrtResetDevice(device); aclFinalize();
    }
};

struct DeviceBuffer {
    void* ptr = nullptr; size_t bytes;
    explicit DeviceBuffer(size_t n) : bytes(n) { if (n) ACL(aclrtMalloc(&ptr, n, ACL_MEM_MALLOC_HUGE_FIRST)); }
    ~DeviceBuffer() { if (ptr) aclrtFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    void Upload(const void* src) { ACL(aclrtMemcpy(ptr, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void Download(void* dst) { ACL(aclrtMemcpy(dst, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST)); }
};

static int Integer(const char* value) {
    size_t used = 0; int n = std::stoi(value, &used);
    if (value[used] != '\0') throw std::runtime_error("invalid integer");
    return n;
}
struct Config {
    int device, rows, cols, batch, cores = 0, sweeps = 100, block = 0, local = 1, repeat = 1, pipelineJobs = 0;
    float tol = std::numeric_limits<float>::epsilon();
    bool fixed = false, overlap = true, computeU = false, gramL0c = true, rAccumulate = false;
    std::string input = "../input", output = "../output";
    std::string qr = "auto";
    std::string precision = "fp32";
    float fp16Tol = 1e-3f;
    std::string initQFile;
    int mpFp16MaxSweeps=40,mpFp16Block=0,mpFp32Block=0,mpDiagLocalSweeps=1;
    float mpFp16Tol=1e-2f;
    blocked_jacobi::MpQr1Precision mpQr1Precision=blocked_jacobi::DefaultMpQr1Precision();
    bool mpQr1PrecisionExplicit=false;
    bool computeVt=true, emitB=true;
    bool balanceHalf=true, lowCapSpecified=false, skipSpecified=false;
    int projectionSteps=0;
    bool omitSeed=false, accurateTail=false, noRefresh=false;
    int refreshAfter=0;
    bool IsIteration() const { return precision=="mixed" || precision=="fp32-iter"; }
    std::string mpStage1Stop="plateau";
    bool mpFp16BlockAuto=true,mpFp32BlockAuto=true;
    bool preserveSmallVt=false;
    bool skipUnchangedPairs=false;
    bool profileStage3=false;
    blocked_jacobi::PairSchedule pairSchedule=blocked_jacobi::PairSchedule::Auto;
    std::string mpFinalQNormalize="auto";
};

#include "block_selection.hpp"

static Config Parse(int argc, char** argv) {
    if (argc < 5) throw std::runtime_error(
        "usage: jacobi_svd_main device rows cols batch [coreNum(AIV)] [maxSweeps] "
        "[--compute-vt on|off] [--no-b-rot] [--block auto|16|32|64] [--local-sweeps 1] [--repeat 1] [--tol T (fp32/mixed: 2.98023223876953125e-7)] "
        "[--fixed-sweeps] [--no-overlap] [--pipeline-jobs 0(auto)|N] [--compute-u] [--gram-l0c|--gram-partials] "
        "[--r-accumulate] [--precision fp32|fp16|mixed|fp32-iter|mixed-toms25] [--projection-steps 1..8] [--omit-seed] [--no-refresh|--accurate-tail] [--refresh-after N] [--fp16-plain] [--fp16-tol 1e-3] "
        "[--init-q FILE] [--preserve-small-vt] [--mp-fp16-tol 1e-2] [--mp-fp16-max-sweeps N (mixed: 1, mixed-toms25: 40)] "
        "[--mp-qr1-precision fp16|fp32] [--mp-fp16-block auto|16|32|64] [--mp-fp32-block auto|16|32|64] "
        "[--mp-stage1-stop tol|plateau] "
        "[--diag-local-sweeps 1|2|3|4] [--mp-diag-local-sweeps 1|2|3|4] "
        "[--skip-unchanged-pairs] [--mp-skip-unchanged-pairs on|off] "
        "[--mp-final-q-normalize auto|on|off] [--profile-stage3] [--pair-schedule auto|static|sweep|balanced] "
        "[--qr auto|on|off] [--input-dir ../input] [--output-dir ../output]");
    Config c{Integer(argv[1]), Integer(argv[2]), Integer(argv[3]), Integer(argv[4])};
    // The cap is not a target. Stop at the first inactive sweep unless fixed.
    // An explicitly supplied maxSweeps below still takes precedence.
    if (std::max(c.rows, c.cols) > 4096) c.sweeps = 200;
    blocked_jacobi::PrecisionToleranceOptions toleranceOptions;
    int i = 5;
    if (i < argc && argv[i][0] != '-') c.cores = Integer(argv[i++]);
    if (i < argc && argv[i][0] != '-') c.sweeps = Integer(argv[i++]);
    while (i < argc) {
        std::string flag = argv[i++];
        if (flag == "--no-refresh") { c.noRefresh=true; continue; }
        if (flag == "--accurate-tail") { c.accurateTail=true; continue; }
        if (flag == "--omit-seed") { c.omitSeed=true; continue; }
        if (flag == "--fp16-plain") { c.balanceHalf=false; continue; }
        if (flag == "--fixed-sweeps") { c.fixed = true; continue; }
        if (flag == "--no-overlap") { c.overlap = false; continue; }
        if (flag == "--r-accumulate") { c.rAccumulate = true; continue; }
        if (flag == "--no-b-rot") { c.emitB=false; continue; }
        if (flag == "--compute-vt") {
            if (i==argc) throw std::runtime_error("--compute-vt needs on|off");
            std::string value=argv[i++];
            if (value!="on" && value!="off") throw std::runtime_error("--compute-vt needs on|off");
            c.computeVt=value=="on";
            continue;
        }
        if (flag == "--compute-u") { c.computeU = true; continue; }
        if (flag == "--preserve-small-vt") { c.preserveSmallVt = true; continue; }
        if (flag == "--skip-unchanged-pairs") { c.skipUnchangedPairs = true; continue; }
        if (flag == "--profile-stage3") { c.profileStage3 = true; continue; }
        if (flag == "--gram-l0c") { c.gramL0c = true; continue; }
        if (flag == "--gram-partials") { c.gramL0c = false; continue; }
        if (i == argc) throw std::runtime_error("missing value for " + flag);
        const char* value = argv[i++];
        if (flag == "--block") {
            c.block = std::string(value) == "auto" ? 0 : Integer(value);
            if (c.block == 0 && std::string(value) != "auto")
                throw std::runtime_error("--block must be auto, 16, 32 or 64");
        }
        else if (flag == "--local-sweeps") c.local = Integer(value);
        else if (flag == "--pair-schedule") {
            using blocked_jacobi::PairSchedule;
            const std::string name(value);
            if (name=="auto") c.pairSchedule=PairSchedule::Auto;
            else if (name=="static") c.pairSchedule=PairSchedule::Static;
            else if (name=="sweep") c.pairSchedule=PairSchedule::Sweep;
            else if (name=="balanced") c.pairSchedule=PairSchedule::Balanced;
            else throw std::runtime_error("--pair-schedule requires auto|static|sweep|balanced");
        }
        else if (flag == "--repeat") c.repeat = Integer(value);
        else if (flag == "--pipeline-jobs") c.pipelineJobs = Integer(value);
        else if (flag == "--tol" || flag == "--precision" || flag == "--fp16-tol")
            toleranceOptions.Parse(flag, value);
        else if (flag == "--qr") c.qr = value;
        else if (flag == "--input-dir") c.input = value;
        else if (flag == "--output-dir") c.output = value;
        else if (flag == "--init-q") c.initQFile = value;
        else if (flag == "--mp-fp16-tol") {
            size_t used=0; c.mpFp16Tol=std::stof(value,&used);
            if(value[used]) throw std::runtime_error("invalid --mp-fp16-tol");
        }
        else if (flag == "--mp-fp16-max-sweeps") {
            c.mpFp16MaxSweeps=Integer(value);
            c.lowCapSpecified=true;
        } else if (flag == "--refresh-after") {
            c.refreshAfter=Integer(value);
            if (c.refreshAfter<1 || c.refreshAfter>8) throw std::runtime_error("--refresh-after expects 1..8");
            c.accurateTail=true;
        } else if (flag == "--projection-steps") {
            c.projectionSteps=Integer(value);
            if(c.projectionSteps<1 || c.projectionSteps>8)
                throw std::runtime_error("--projection-steps expects 1..8");
        }
        else if (flag == "--mp-qr1-precision") {
            c.mpQr1Precision=blocked_jacobi::ParseMpQr1Precision(value);
            c.mpQr1PrecisionExplicit=true;
        }
        else if (flag == "--mp-stage1-stop") {
            c.mpStage1Stop=value;
            if(c.mpStage1Stop!="tol" && c.mpStage1Stop!="plateau")
                throw std::runtime_error("--mp-stage1-stop requires tol|plateau");
        }
        else if (flag == "--mp-fp16-block") {
            if(std::string(value)=="auto") { c.mpFp16Block=0; c.mpFp16BlockAuto=true; }
            else { c.mpFp16Block=Integer(value); c.mpFp16BlockAuto=false; }
        }
        else if (flag == "--mp-fp32-block") {
            if(std::string(value)=="auto") { c.mpFp32Block=0; c.mpFp32BlockAuto=true; }
            else { c.mpFp32Block=Integer(value); c.mpFp32BlockAuto=false; }
        }
        else if (flag == "--mp-final-q-normalize") {
            c.mpFinalQNormalize=value;
            if(c.mpFinalQNormalize!="auto" && c.mpFinalQNormalize!="on" && c.mpFinalQNormalize!="off")
                throw std::runtime_error("--mp-final-q-normalize requires auto|on|off");
        }
        else if (flag == "--diag-local-sweeps" || flag == "--mp-diag-local-sweeps")
            c.mpDiagLocalSweeps=Integer(value);
        else if (flag == "--mp-skip-unchanged-pairs") {
            if(std::string(value)!="on" && std::string(value)!="off")
                throw std::runtime_error("--mp-skip-unchanged-pairs needs on|off");
            c.skipSpecified=true;
            c.skipUnchangedPairs=std::string(value)=="on";
        }
        else throw std::runtime_error("unknown option " + flag);
    }
    c.precision = toleranceOptions.precision;
    if ((c.pairSchedule==blocked_jacobi::PairSchedule::Balanced ||
         c.pairSchedule==blocked_jacobi::PairSchedule::Sweep) &&
        (!c.overlap || c.pipelineJobs || c.rAccumulate))
        throw std::runtime_error("sweep or balanced scheduling requires core-local execution without --r-accumulate");
    c.tol = toleranceOptions.EffectiveTolerance();
    c.fp16Tol = toleranceOptions.fp16Tolerance;
    if(!c.balanceHalf && c.precision!="fp16")
        throw std::runtime_error("--fp16-plain requires --precision fp16");
    if (!c.computeVt) c.emitB=false;
    if (!c.emitB && !c.IsIteration())
        throw std::runtime_error("optional Vt/B_rot requires mixed or fp32-iter");
    if(c.projectionSteps && !c.IsIteration())
        throw std::runtime_error("--projection-steps requires --precision mixed or fp32-iter");
    if(c.IsIteration() || c.precision=="fp32") {
        if(!toleranceOptions.toleranceSpecified)
            c.tol=2.5f*std::numeric_limits<float>::epsilon();
        c.preserveSmallVt=true;
    }
    if((c.accurateTail || c.noRefresh) && c.precision!="mixed")
        throw std::runtime_error("projection refresh requires --precision mixed");
    if(c.accurateTail && c.noRefresh)
        throw std::runtime_error("--no-refresh conflicts with --refresh-after or --accurate-tail");
    c.accurateTail = c.precision=="mixed" && !c.noRefresh;
    if(c.omitSeed && c.precision!="fp32-iter")
        throw std::runtime_error("--omit-seed is available with --precision fp32-iter");
    if(c.IsIteration()) {
        if(c.qr=="off")
            throw std::runtime_error("iterated preconditioning requires QR");
        if(c.block) {
            if(c.mpFp16BlockAuto) c.mpFp16Block=c.block;
            if(c.mpFp32BlockAuto) c.mpFp32Block=c.block;
        }
        if(!c.lowCapSpecified) c.mpFp16MaxSweeps=1;
        c.mpQr1Precision=blocked_jacobi::MpQr1Precision::Fp32;
        if(!c.projectionSteps)
            c.projectionSteps=c.cols<512 ? 1 : (c.cols<2048 || c.cols>=8192 ? 3 : 4);
    }
    if(c.accurateTail && !c.refreshAfter) c.refreshAfter=1;
    if(c.refreshAfter>c.projectionSteps) throw std::runtime_error("refresh beyond final projection step");
    if (c.local != 1) throw std::runtime_error("--local-sweeps must be 1: each pair is visited once per global sweep");
    if(c.mpDiagLocalSweeps<1||c.mpDiagLocalSweeps>4)
        throw std::runtime_error("--diag-local-sweeps must be 1..4");
    if(c.skipUnchangedPairs &&
       (c.batch!=1 || (c.cores!=0 && c.cores!=40) || !c.overlap || c.pipelineJobs || c.rAccumulate ||
        c.precision=="fp16"))
        throw std::runtime_error("unchanged-pair skipping requires one matrix, 40 AIVs, core-local scheduling, and FP32-capable non-R-accumulation mode");
    if (c.rows < 1 || c.rows > 8192 || c.cols < 1 || c.cols > 8192 || c.batch < 1 || c.batch > 1000000 ||
        (c.block != 0 && c.block != 16 && c.block != 32 && c.block != 64) || c.sweeps < 1 || c.sweeps > 200 ||
        c.repeat < 1 || c.repeat > 100 || c.cores < 0 || c.pipelineJobs < 0 ||
        (!c.overlap && c.pipelineJobs != 0) || !std::isfinite(c.tol) || c.tol < 1e-8f || c.tol > 1e-2f ||
        (c.qr != "auto" && c.qr != "on" && c.qr != "off") ||
        (c.precision != "fp32" && c.precision != "fp16" && !c.IsIteration() && c.precision!="mixed-toms25") ||
        !std::isfinite(c.fp16Tol) || c.fp16Tol < 1e-4f || c.fp16Tol > 1e-2f)
        throw std::runtime_error("unsupported shape or invalid tuning argument");
    if (c.precision == "fp16" && c.rAccumulate)
        throw std::runtime_error("--r-accumulate is not enabled for fp16");
    if (c.rAccumulate && !c.computeU) throw std::runtime_error("--r-accumulate requires --compute-u");
    if (c.rAccumulate && (!c.overlap || c.pipelineJobs))
        throw std::runtime_error("--r-accumulate requires the automatic core-local pipeline");
    if (!c.initQFile.empty() && (c.precision!="fp32" || !c.computeU || c.qr!="off" || c.rows>c.cols))
        throw std::runtime_error("--init-q requires fp32, --compute-u, --qr off and rows <= cols");
    if(c.preserveSmallVt && c.precision!="fp32" && !c.IsIteration() && c.precision!="mixed-toms25")
        throw std::runtime_error("--preserve-small-vt requires fp32");
    if(const char* error=blocked_jacobi::Stage3ProfileOptionError(c.profileStage3,
            !c.overlap?0:c.pipelineJobs?c.pipelineJobs:-1)) throw std::runtime_error(error);

    if(c.mpQr1PrecisionExplicit && c.precision!="mixed-toms25")
        throw std::runtime_error("--mp-qr1-precision applies only to --precision mixed-toms25");
    if(c.precision=="mixed-toms25" || c.IsIteration()) {
        if(!blocked_jacobi::IsMixedPipelineShapeSupported(c.rows,c.cols))
            throw std::runtime_error("V_low requires 1 <= cols <= rows <= 8192");
        if(c.device!=1 || c.batch!=1 || (c.cores!=0 && c.cores!=40) ||
           c.rAccumulate || !c.overlap || c.pipelineJobs || !c.initQFile.empty())
            throw std::runtime_error("V_low requires device 1, batch 1 and automatic 20 AIC / 40 AIV");
        if(c.mpFinalQNormalize=="on" && !c.computeU)
            throw std::runtime_error("--mp-final-q-normalize on requires --compute-u");
        auto validBlock=[](int b){return b==0||b==16||b==32||b==64;};
        if(!validBlock(c.mpFp16Block)||!validBlock(c.mpFp32Block)||
           c.mpFp16MaxSweeps<1||c.mpFp16MaxSweeps>200||
           !std::isfinite(c.mpFp16Tol)||c.mpFp16Tol<1e-4f||c.mpFp16Tol>0.5f)
            throw std::runtime_error("invalid V_low tuning argument");
        if(!c.skipSpecified || c.precision=="mixed-toms25") c.skipUnchangedPairs=true;
        c.preserveSmallVt=true;
        const auto blocks=SelectMixedBlockSizes(c.cols,c.batch,c.mpFp16Block,c.mpFp32Block);
        c.mpFp16Block=blocks.fp16Block; c.mpFp32Block=blocks.fp32Block;
        c.mpFp16BlockAuto=!blocks.fp16Explicit; c.mpFp32BlockAuto=!blocks.fp32Explicit;
        const int nb=std::max(2,((c.cols+c.mpFp32Block-1)/c.mpFp32Block+1)/2*2);
        if(c.skipUnchangedPairs && nb>256) throw std::runtime_error("unchanged-pair skipping supports at most 256 row blocks");
    }
    return c;
}

template<class T> static void Write(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    if (!f) throw std::runtime_error("cannot write " + path);
}
static int Cores(int device, aclrtDevAttr attr) {
    int64_t count = 0;
    ACL(aclrtGetDeviceInfo(device, attr, &count));
    if (count < 1 || count > 256) throw std::runtime_error("invalid device core count");
    return static_cast<int>(count);
}

#include "rectangular_svd.hpp"

static int Run(const Config& requested,const std::vector<float>* loadedInput=nullptr) {
    const int k = std::min(requested.rows, requested.cols);
    Config c = requested;
    std::vector<float> inputStorage;
    if(!loadedInput) inputStorage.resize(static_cast<size_t>(requested.batch) * requested.rows * requested.cols);
    const std::vector<float>& original=loadedInput?*loadedInput:inputStorage;
    if(!loadedInput) {
    std::ifstream in(requested.input + "/A_batch.bin", std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(original.size() * sizeof(float)))
        throw std::runtime_error("input file missing or size mismatch");
    in.seekg(0); in.read(reinterpret_cast<char*>(inputStorage.data()), original.size() * sizeof(float));
    if (!in) throw std::runtime_error("input read failed or nonfinite input");
    }
    if (!std::all_of(original.begin(), original.end(), [](float x){ return std::isfinite(x); }))
        throw std::runtime_error("input read failed or nonfinite input");
    const bool useQr = requested.qr == "on" ||
        (requested.qr == "auto" && blocked_jacobi::ShouldUseQrAuto(
            requested.rows, requested.cols, requested.batch, original.data()));
    const int effectiveK = EffectiveJacobiDimension(requested.rows, requested.cols, useQr);
    c.block = SelectBlockSize(effectiveK, requested.batch, requested.block);
    if (useQr) {
        c.rows = c.cols = k;
        // Wide recovery needs J even if the caller requests only sigma/Vt.
        c.computeU = requested.computeU || requested.rows < requested.cols;
    }
    if(c.skipUnchangedPairs) {
        const int skipNb=std::max(2,((c.rows+c.block-1)/c.block+1)/2*2);
        if(skipNb>256) throw std::runtime_error("unchanged-pair skipping supports at most 256 row blocks");
    }
    Runtime runtime(c.device);
    const int allAiv = Cores(c.device, ACL_DEV_ATTR_VECTOR_CORE_NUM);
    const int allAic = Cores(c.device, ACL_DEV_ATTR_AICORE_CORE_NUM);
    if (useQr && (allAiv != 40 || allAic != 20))
        throw std::runtime_error("batch QR requires the 910B3 topology: 20 AIC and 40 AIV");
    const int nb = std::max(2, ((c.rows + c.block - 1) / c.block + 1) / 2 * 2);
    // A small R has fewer independent pairs than physical AICs. Limit logical
    // Jacobi workers; rectangular calls still launch all 20 AICs / 40 AIVs
    // and every physical endpoint participates in phase barriers.
    const int autoAiv = useQr && c.overlap && !c.pipelineJobs ?
        static_cast<int>(std::min<int64_t>(allAiv, static_cast<int64_t>(c.batch) * nb)) : allAiv;
    const int aiv = c.cores == 0 ? autoAiv : c.cores;
    if (aiv > allAiv || aiv % 2 || aiv / 2 > allAic)
        throw std::runtime_error("coreNum must be even and fit resident AIV/AIC cores");
    const int aic = aiv / 2;
    const int rp = nb * c.block, cp = (c.cols + 31) / 32 * 32;
    if (static_cast<int64_t>(c.batch) * rp > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(c.batch) * nb * (((c.computeU ? std::max(cp, rp) : cp) + 127) / 128) > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("batch/shape exceeds device task index range");
    const int d = 2 * c.block, np = nb / 2, jobs = c.batch * np, rounds = nb - 1;
    if (c.pipelineJobs >= jobs && c.pipelineJobs != 0)
        throw std::runtime_error("pipeline-jobs must be smaller than block-pair tasks per round");
    // Auto mode uses two independently acknowledged AIV slots per AIC.
    // Explicit phase splits and the global serial path remain CLI controls.
    const int split = !c.overlap ? 0 : (c.pipelineJobs ? c.pipelineJobs : -1);
    const auto pairPlan = blocked_jacobi::ChoosePairSchedule(c.pairSchedule, jobs, aic,
                                                            split < 0 && !c.rAccumulate, c.precision=="fp16");
    const int scratchCount = blocked_jacobi::PairScratchCount(jobs, aic,
                                                             pairPlan==blocked_jacobi::PairSchedule::Balanced);
    const int groupA = split > 0 ? split : jobs, groupB = split > 0 ? jobs - split : 0;
    const int phaseJobs = std::max(groupA, groupB);
    const int qStages = nb / 2;
    const int64_t syncLines = blocked_jacobi::Stage3ProfileLayout::WorkspaceLines(
        aiv,c.batch*nb,c.rAccumulate?jobs:0,c.skipUnchangedPairs,
        c.sweeps,c.profileStage3);
    const bool balanceHalf = c.precision == "fp16" && split < 0 && c.balanceHalf;
    if (balanceHalf) c.preserveSmallVt = true;
    const int rank = std::min(c.rows, c.cols);
    const size_t elements = static_cast<size_t>(c.batch) * rp * cp;
    const size_t storageElementBytes = c.precision == "fp16" ? sizeof(uint16_t) : sizeof(float);

    DeviceBuffer input(static_cast<size_t>(c.batch)*c.rows*c.cols*sizeof(float)), b(elements * storageElementBytes), panels(split < 0 ? 0 : b.bytes),
        gram(static_cast<size_t>(scratchCount) * d * d * sizeof(float)),
        rotations(gram.bytes * (c.rAccumulate ? 4 : c.computeU && split < 0 ? 2 : 1)),
        flags(static_cast<size_t>(scratchCount) * 8 * sizeof(float)),
        scales(static_cast<size_t>(c.batch) * (allAiv + 1 + (balanceHalf ? nb + (c.computeU ? rp : 0) : 0)) * 8 * sizeof(float)),
        status((aiv + 1) * 8 * sizeof(int32_t)),
        sync(syncLines * 64), bout(input.bytes),
        sout(static_cast<size_t>(c.batch) * rank * sizeof(float)),
        vtout(static_cast<size_t>(c.batch) * rank * c.cols * sizeof(float));
    // AIVs construct Q's identity rows directly in UB on every invocation.
    const size_t identityBytes = c.computeU ? static_cast<size_t>(rp) * rp * storageElementBytes : 0;
    DeviceBuffer identity(c.initQFile.empty()?0:static_cast<size_t>(c.batch)*c.rows*c.rows*sizeof(float)), q(identityBytes * c.batch),
        qpanels(split < 0 && !c.rAccumulate ? 0 : q.bytes),
        qout(c.computeU ? static_cast<size_t>(c.batch) * c.rows * c.rows * sizeof(float) : 0),
        qorder(c.computeU ? static_cast<size_t>(c.batch) * rank * sizeof(int32_t) : 0);
    // Two compact d*d products per output pair; a stage reuses them only
    // after every Q consumer has completed. Q itself uses ping-pong storage.
    DeviceBuffer accum(c.rAccumulate ? 2 * gram.bytes : 0);
    std::unique_ptr<RectangularSvd> rect;
    if (useQr) rect = std::make_unique<RectangularSvd>(requested,original);
    else input.Upload(original.data());
    if (!c.initQFile.empty()) {
        std::vector<float> initial(identity.bytes/sizeof(float));
        std::ifstream seed(c.initQFile,std::ios::binary|std::ios::ate);
        if(!seed || seed.tellg()!=static_cast<std::streamoff>(identity.bytes))
            throw std::runtime_error("initQ file missing or size mismatch");
        seed.seekg(0); seed.read(reinterpret_cast<char*>(initial.data()),identity.bytes);
        if(!seed || !std::all_of(initial.begin(),initial.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("invalid initQ input");
        identity.Upload(initial.data());
    }
    std::vector<double> deviceTimes, hostTimes, qrTimes, rowNormTimes, sortTimes, permutationTimes,
        qrExtractTimes, jacobiTimes, recoveryTimes, qrCoreTimes, counterRates;
    std::vector<std::vector<int64_t>> skipPairCounts;
    std::vector<std::vector<int64_t>> stageTicks;
    std::vector<int32_t> state((aiv + 1) * 8);
    int finished = 0; bool converged = false, allConverged = true;
    std::vector<std::pair<int,bool>> completions;
    const char* verifyRowOrderEnv=std::getenv("SVD_VERIFY_ROW_ORDER");
    const bool verifyRowOrder=verifyRowOrderEnv && verifyRowOrderEnv[0] && verifyRowOrderEnv[0]!='0';
    bool rowOrderVerified=false;
    std::cout << "mixed SVD AIV=" << aiv << "/" << allAiv << " AIC=" << aic << "/" << allAic
              << " shape=" << requested.rows << "x" << requested.cols << " jacobi=" << c.rows << "x" << c.cols
              << " qr=" << useQr << " batch=" << c.batch << " block=" << c.block
              << " overlap=" << (split != 0) << " groups=" << groupA << "+" << groupB
              << " schedule=" << (split < 0 ? "core-local" : "global-phases")
              << " pairs=" << blocked_jacobi::PairScheduleName(pairPlan)
              << " compute_u=" << c.computeU << " gram_l0c=" << c.gramL0c
              << " precision=" << c.precision << " diag_local_sweeps=" << c.mpDiagLocalSweeps
              << " skip_unchanged_pairs=" << c.skipUnchangedPairs
              << " r_accumulate=" << c.rAccumulate << '\n';
    aclrtEvent begin, end;
    ACL(aclrtCreateEvent(&begin)); ACL(aclrtCreateEvent(&end));
    for (int rep = 0; rep < c.repeat; ++rep) {
        // Completion sentinel detects missing registration/device execution.
        ACL(aclrtMemset(status.ptr, status.bytes, 0xff, status.bytes));
        if(c.skipUnchangedPairs) ACL(aclrtMemset(sync.ptr, sync.bytes, 0, sync.bytes));
        if(c.profileStage3) {
            const size_t base=blocked_jacobi::PairCacheWorkspaceLayout::TotalLines(
                aiv,c.batch*nb,c.rAccumulate?jobs:0,c.skipUnchangedPairs,c.sweeps)*64;
            ACL(aclrtMemset(static_cast<char*>(sync.ptr)+base,sync.bytes-base,0xff,sync.bytes-base));
        }
        const auto t0 = std::chrono::steady_clock::now();
        ACL(aclrtRecordEvent(begin, runtime.stream));
        ACL(aclrtlaunch_blocked_jacobi_fused(rect ? allAic : aic, runtime.stream,
            input.ptr, b.ptr, panels.ptr, gram.ptr, rotations.ptr, flags.ptr, scales.ptr, status.ptr,
            bout.ptr, sout.ptr, vtout.ptr, sync.ptr, identity.ptr, q.ptr, qpanels.ptr, qout.ptr, qorder.ptr, accum.ptr,
            c.rows, c.cols, c.batch, c.block, c.sweeps, c.mpDiagLocalSweeps, c.tol, c.fixed ? 1 : 0, split,
            c.computeU ? 1 : 0, c.gramL0c ? 1 : 0, c.rAccumulate ? 1 : 0,
            blocked_jacobi::Stage3ProfilePrecision(
                (c.precision == "fp16" ? (balanceHalf ? 33 : 1) : c.preserveSmallVt ? 2 : 0) |
                (c.skipUnchangedPairs ? 4 : 0) | blocked_jacobi::PairScheduleFlags(pairPlan),c.profileStage3),
            rect ? rect->descriptor.ptr : nullptr, aic));
        ACL(aclrtRecordEvent(end, runtime.stream));
        ACL(aclrtSynchronizeStream(runtime.stream));
        if(rect && verifyRowOrder && !rowOrderVerified) {
            std::vector<float> norms;
            std::vector<uint32_t> order,inverse;
            rect->DownloadRowOrdering(norms,order,inverse);
            for(int batchId=0;batchId<requested.batch;++batchId) {
                std::vector<uint8_t> seen(requested.rows,0);
                float previous=std::numeric_limits<float>::infinity();
                for(int sorted=0;sorted<requested.rows;++sorted) {
                    const uint32_t original=order[static_cast<size_t>(batchId)*requested.rows+sorted];
                    if(original>=static_cast<uint32_t>(requested.rows) || seen[original])
                        throw std::runtime_error("row ordering is not a bijection at batch="+
                            std::to_string(batchId)+" sorted="+std::to_string(sorted));
                    seen[original]=1;
                    const float norm=norms[static_cast<size_t>(batchId)*requested.rows+original];
                    const uint32_t inversePosition=
                        inverse[static_cast<size_t>(batchId)*requested.rows+original];
                    if(!std::isfinite(norm) || norm>previous ||
                       inversePosition!=static_cast<uint32_t>(sorted))
                        throw std::runtime_error("row ordering is not descending or inverse at batch="+
                            std::to_string(batchId)+" sorted="+std::to_string(sorted)+
                            " original="+std::to_string(original)+" norm="+std::to_string(norm)+
                            " previous="+std::to_string(previous)+" inverse="+
                            std::to_string(inversePosition));
                    previous=norm;
                }
            }
            rowOrderVerified=true;
        }
        const double hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        float deviceMs = 0; ACL(aclrtEventElapsedTime(&deviceMs, begin, end));
        if (rect) {
            // ACL 8.2 returns event timestamps quantized to microseconds;
            // SYS_CNT retains raw ticks. Recover and validate their integer
            // scale from the absolute timestamps before calibrating the rate.
            uint64_t startTick=0,endTick=0;
            ACL(aclrtEventGetTimestamp(begin,&startTick));
            ACL(aclrtEventGetTimestamp(end,&endTick));
            std::vector<int64_t> rawTicks(8*8), stamps(8);
            rect->ticks.Download(rawTicks.data());
            for(int i=0;i<8;++i) stamps[i]=rawTicks[i*8];
            const int64_t tickScale=std::llround(static_cast<double>(stamps[0])/startTick);
            const double ticksPerMs=static_cast<double>(endTick-startTick)*tickScale/deviceMs;
            for(int i=0;i<8;++i) if(tickScale<1 || tickScale>1000000 ||
                stamps[i]<static_cast<int64_t>(startTick)*tickScale-tickScale ||
                stamps[i]>static_cast<int64_t>(endTick)*tickScale+tickScale || (i && stamps[i]<stamps[i-1]))
                throw std::runtime_error("invalid device phase timestamps: phase="+std::to_string(i)+
                    " stamp="+std::to_string(stamps[i])+" begin="+std::to_string(startTick)+
                    " end="+std::to_string(endTick)+" ticks/ms="+std::to_string(ticksPerMs));
            counterRates.push_back(ticksPerMs);
            stageTicks.push_back(stamps);
            rowNormTimes.push_back((stamps[1]-stamps[0])/ticksPerMs);
            sortTimes.push_back((stamps[2]-stamps[1])/ticksPerMs);
            permutationTimes.push_back((stamps[3]-stamps[2])/ticksPerMs);
            qrCoreTimes.push_back((stamps[4]-stamps[3])/ticksPerMs);
            qrExtractTimes.push_back((stamps[5]-stamps[4])/ticksPerMs);
            qrTimes.push_back((stamps[5]-stamps[0])/ticksPerMs);
            jacobiTimes.push_back((stamps[6]-stamps[5])/ticksPerMs);
            recoveryTimes.push_back((stamps[7]-stamps[6])/ticksPerMs);
        }
        status.Download(state.data());
        std::vector<int64_t> signals;
        if (split < 0) {
            signals.resize(sync.bytes / sizeof(int64_t));
            sync.Download(signals.data());
            if (signals[(4 * aiv + 2 * c.batch * nb) * 8] != 0) {
                for (int w = 0; w < aiv; ++w)
                    std::cerr << "slot=" << w << " gram_request=" << signals[w * 8]
                              << " apply_request=" << signals[(aiv + w) * 8]
                              << " gram_ack=" << signals[(2 * aiv + w) * 8]
                              << " apply_ack=" << signals[(3 * aiv + w) * 8] << '\n';
                for (int b = 0; b < c.batch * nb; ++b)
                    std::cerr << "block=" << b << " version=" << signals[(4 * aiv + b) * 8]
                              << " qversion=" << signals[(4 * aiv + c.batch * nb + b) * 8] << '\n';
                if (c.rAccumulate) for (int line=4*aiv+2*c.batch*nb+1; line<syncLines; ++line)
                    std::cerr << "accum_signal=" << line << " value=" << signals[line*8] << '\n';
                throw std::runtime_error("core-local dependency watchdog expired");
            }
        }
        const auto* result = state.data() + aiv * 8;
        if (result[2] != 0x424a5356 || result[0] < 1 || result[0] > c.sweeps || (result[1] != 0 && result[1] != 1))
            throw std::runtime_error("invalid/unwritten device completion status: sweeps=" + std::to_string(result[0]) +
                " converged=" + std::to_string(result[1]) + " marker=" + std::to_string(result[2]) +
                "; check kernel registration");
        finished = result[0]; converged = result[1] != 0;
        allConverged = allConverged && converged;
        completions.emplace_back(finished, converged);
        if(c.profileStage3) {
            std::filesystem::create_directories(c.output);
            std::ofstream profile(c.output+"/stage3_profile.csv",rep?std::ios::app:std::ios::trunc);
            blocked_jacobi::ExportStage3Profile(profile,rep==0,rep,signals,aiv,c.batch*nb,jobs,nb-1,
                c.rAccumulate?jobs:0,c.sweeps,finished,c.skipUnchangedPairs);
        }
        if(c.skipUnchangedPairs) {
            const int blocks=c.batch*nb;
            const int base=blocked_jacobi::PairCacheWorkspaceLayout::SkipStatsBaseLine(
                aiv,blocks,c.rAccumulate?jobs:0);
            std::vector<int64_t> counts(finished,0);
            for(int sweep=0;sweep<finished;++sweep)
                for(int worker=0;worker<aiv;++worker)
                    counts[sweep]+=signals[blocked_jacobi::PairCacheWorkspaceLayout::SkipStatsLine(
                        base,aiv,worker,sweep)*8];
            skipPairCounts.push_back(std::move(counts));
        }
        deviceTimes.push_back(deviceMs); hostTimes.push_back(hostMs);
        std::cout << "run=" << rep << " sweeps=" << finished << " converged=" << converged
                  << " stream_ms=" << deviceMs << " operator_wall_ms=" << hostMs << '\n';
    }
    ACL(aclrtDestroyEvent(begin)); ACL(aclrtDestroyEvent(end));
    auto& finalB = rect ? rect->bout : bout;
    auto& finalS = rect ? rect->sout : sout;
    auto& finalV = rect ? rect->vtout : vtout;
    auto& outputQ = rect ? rect->qout : qout;
    std::vector<float> bt(original.size()), sigma(finalS.bytes / sizeof(float)), vt(finalV.bytes / sizeof(float));
    finalB.Download(bt.data()); finalS.Download(sigma.data()); finalV.Download(vt.data());
    if (!std::all_of(sigma.begin(), sigma.end(), [](float x){ return std::isfinite(x); }) ||
        !std::all_of(bt.begin(), bt.end(), [](float x){ return std::isfinite(x); }) ||
        !std::all_of(vt.begin(), vt.end(), [](float x){ return std::isfinite(x); }))
        throw std::runtime_error("SVD result exceeds FP32 output range or nonfinite device output");
    std::filesystem::create_directories(c.output);
    Write(c.output + "/B_rot.bin", bt); Write(c.output + "/sigma.bin", sigma); Write(c.output + "/Vt.bin", vt);
    if (requested.computeU) {
        std::vector<float> qhost(outputQ.bytes / sizeof(float));
        std::vector<int32_t> order(qorder.bytes / sizeof(int32_t));
        outputQ.Download(qhost.data()); qorder.Download(order.data());
        if (!std::all_of(qhost.begin(), qhost.end(), [](float x){ return std::isfinite(x); }))
            throw std::runtime_error("nonfinite device Q output");
        Write(c.output + "/Q.bin", qhost); Write(c.output + "/Q_order.bin", order);
    } else {
        std::filesystem::remove(c.output + "/Q.bin");
        std::filesystem::remove(c.output + "/Q_order.bin");
    }
    const int bApplyTiles = (cp + 127) / 128;
    const int qApplyTiles = c.computeU ? (rp + 127) / 128 : 0;
    // Two-round composition keeps the same Q multiply FLOPs, halves Q
    // writes for those rounds, and adds two d*b*d compact R products/job.
    const int64_t compositionFlops = c.rAccumulate ?
        2LL * jobs * d * d * d * (rounds / 2) : 0;
    const int64_t flops = (4LL*cp*jobs*d*d*rounds +
        (c.computeU ? 2LL*rp*jobs*d*d*rounds + compositionFlops : 0))*finished;
    std::ofstream metrics(c.output + "/metrics.json");
    metrics << std::setprecision(9) << "{\n  \"rows\": " << requested.rows << ", \"cols\": " << requested.cols << ", \"batch\": " << c.batch
            << ", \"qr_preprocess\": " << (useQr ? "true" : "false")
            << ", \"qr_row_norm_order\": " << (useQr ? "true" : "false")
            << ", \"qr_mode\": \"" << requested.qr << "\""
            << ", \"precision\": \"" << c.precision << "\""
            << ", \"preserve_small_vt\": " << (c.preserveSmallVt ? "true" : "false")
            << ", \"jacobi_rows\": " << c.rows << ", \"jacobi_cols\": " << c.cols
            << ", \"qr_workspace_bytes\": " << (rect ? rect->WorkspaceBytes() : 0)
            << ", \"qr_aic\": " << (useQr ? 20 : 0) << ", \"qr_aiv\": " << (useQr ? 40 : 0)
            << ", \"launch_aic\": " << (useQr ? allAic : aic) << ", \"launch_aiv\": " << (useQr ? allAiv : aiv)
            << ", \"aiv\": " << aiv << ", \"aic\": " << aic << ", \"block\": " << c.block
            << ", \"block_selection\": \"" << (requested.block == 0 ? "auto_input_m" : "explicit") << "\""
            << ", \"local_sweeps\": " << c.local << ", \"diag_local_sweeps\": " << c.mpDiagLocalSweeps
            << ", \"skip_unchanged_pairs\": " << (c.skipUnchangedPairs ? "true" : "false")
            << ", \"skip_pairs_per_sweep_total\": " << static_cast<int64_t>(jobs)*rounds
            << ", \"skip_pair_counts_per_run\": [";
    for(size_t run=0;run<skipPairCounts.size();++run) {
        metrics<<(run?",":"")<<"[";
        for(size_t sweep=0;sweep<skipPairCounts[run].size();++sweep)
            metrics<<(sweep?",":"")<<skipPairCounts[run][sweep];
        metrics<<"]";
    }
    metrics<<"], \"skip_pair_fractions_per_run\": [";
    for(size_t run=0;run<skipPairCounts.size();++run) {
        metrics<<(run?",":"")<<"[";
        for(size_t sweep=0;sweep<skipPairCounts[run].size();++sweep)
            metrics<<(sweep?",":"")<<static_cast<double>(skipPairCounts[run][sweep])/
                (static_cast<int64_t>(jobs)*rounds);
        metrics<<"]";
    }
    metrics<<"], \"runs\":[";
    for(size_t i=0;i<completions.size();++i)
        metrics<<(i?",":"")<<"{\"stage3_sweeps\":"<<completions[i].first
               <<",\"stage3_converged\":"<<(completions[i].second?"true":"false")
               <<",\"total_stream_ms\":"<<deviceTimes[i]<<"}";
    metrics<<"]"
            << ", \"sweep_schedule\": \"each_pair_once\", \"pairing\": \"" << ((nb&(nb-1))?"circle":"xor") << "\""
            << ", \"sweeps\": " << finished << ", \"converged\": " << (allConverged ? "true" : "false")
            << ",\n  \"kernel_launches_per_run\": " << 1
            << ", \"device_preprocess\": true, \"device_postprocess\": true, \"device_convergence\": true"
            << ",\n  \"rows_pad\": " << rp << ", \"cols_pad\": " << cp << ", \"rounds_per_sweep\": " << rounds
            << ",\n  \"phase_overlap\": " << (split > 0 ? "true" : "false")
            << ", \"core_local_pipeline\": " << (split < 0 ? "true" : "false")
            << ", \"stage3_pair_schedule\": \"" << blocked_jacobi::PairScheduleName(pairPlan) << "\""
            << ", \"identity_apply_elision\": " << (split < 0 ? "true" : "false")
            << ", \"synchronization\": \"" << (split < 0 ? "block_versions_two_slots" : "global_phases") << "\""
            << ", \"global_barriers_per_sweep\": " << (split < 0 ? 1 : (split > 0 ? 5 : 4) * rounds + 1)
            << ", \"pipeline_groups\": [" << groupA << ", " << groupB << "]"
            << ", \"fixed_sweeps\": " << (c.fixed ? "true" : "false")
            << ",\n  \"compute_u\": " << (requested.computeU ? "true" : "false")
            << ", \"jacobi_accumulates_q\": " << (c.computeU ? "true" : "false")
            << ", \"q_execution\": \"" << (!c.computeU ? "disabled" : c.rAccumulate ? "two_circle_rounds_accumulated_cube" : split < 0 ? "deferred_cube_paired_rows" : "phase_cube_packed_rows") << "\""
            << ", \"q_convention\": \"B_rot=Q*A; U=Q[Q_order,:]^T\", \"q_layout\": \"batch,rows,rows; row-major; unsorted\""
            << ", \"b_execution\": \"" << (split < 0 ? "direct_cube_paired_rows" : "phase_cube_packed_rows") << "\""
            << ", \"panel_workspace_bytes\": " << panels.bytes + qpanels.bytes
            << ", \"gram_operand_l1_buffers\": " << (split < 0 || c.gramL0c ? 1 : 2)
            << ", \"gram_accumulation\": \"" << (c.gramL0c ? "l0c_full_k" : "gm_k128_partials") << "\""
            << ", \"gram_threshold_refinement\": \""
            << (SVD_ENABLE_GRAM_REFINEMENT && split < 0 && (c.block!=64 || cp>=1024) && !c.rAccumulate ?
                "sparse_double_single" : "disabled") << "\""
            << ", \"gram_refinement_placement\": \"" <<
                (SVD_ENABLE_GRAM_REFINEMENT && SVD_FUSE_GRAM_REFINEMENT && split<0 && (c.block!=64 || cp>=1024) && !c.rAccumulate ?
                    "before_single_r_solve" : "legacy_post_solve") << "\""
            << ", \"gram_fixpipe_calls_per_job\": " << (c.gramL0c ? 1 : (cp + 127) / 128)
            << ", \"gram_atomic_add\": " << (!c.gramL0c && cp > 128 ? "true" : "false")
            << ",\n  \"pack_rows_per_task\": " << (cp > 4096 ? 2 : 4)
            << ",\n  \"q_pack_rows_per_task\": " << (rp > 4096 ? 2 : 4)
            << ",\n  \"tasks_per_round\": {\"pack\": " << (split < 0 ? 0LL : static_cast<int64_t>(c.batch) *
                (rp / (cp > 4096 ? 2 : 4) + (c.computeU ? rp / (rp > 4096 ? 2 : 4) : 0))) << ", \"gram\": " << jobs
            << ", \"parameters\": " << jobs << ", \"apply\": " << jobs * (split < 0 ? 1LL : 2LL) * (bApplyTiles + qApplyTiles) << "}"
            << ",\n  \"useful_core_upper_bound\": {\"pack_aiv\": " << (split < 0 ? 0LL : std::min<int64_t>(aiv,
                static_cast<int64_t>(c.batch) * (rp / (cp > 4096 ? 2 : 4) +
                (c.computeU ? rp / (rp > 4096 ? 2 : 4) : 0))))
            << ", \"parameters_aiv\": " << std::min(aiv, phaseJobs)
            << ", \"gram_aic\": " << std::min(aic, phaseJobs)
            << ", \"apply_aic\": " << (split < 0 ? std::min(aic, jobs) : std::min(aic, phaseJobs * 2 * std::max(bApplyTiles, qApplyTiles))) << "}"
            << ",\n  \"padded_cube_flops\": " << flops
            << ", \"work_estimates_are_upper_bounds\": " << (split < 0 ? "true" : "false")
            << ", \"r_accumulate\": " << (c.rAccumulate ? "true" : "false")
            << ", \"r_accumulation_workspace_bytes\": " << accum.bytes
            << ", \"q_accumulation_stages_per_sweep\": " << (c.rAccumulate ? qStages : 0)
            << ",\n  \"stream_ms\": [";
    for (size_t i = 0; i < deviceTimes.size(); ++i) metrics << (i ? ", " : "") << deviceTimes[i];
    metrics << "],\n  \"operator_wall_ms\": [";
    for (size_t i = 0; i < hostTimes.size(); ++i) metrics << (i ? ", " : "") << hostTimes[i];
    metrics << "],\n  \"qr_row_norm_ms\": [";
    for (size_t i=0;i<rowNormTimes.size();++i) metrics << (i ? ", " : "") << rowNormTimes[i];
    metrics << "],\n  \"qr_sort_ms\": [";
    for (size_t i=0;i<sortTimes.size();++i) metrics << (i ? ", " : "") << sortTimes[i];
    metrics << "],\n  \"qr_permutation_ms\": [";
    for (size_t i=0;i<permutationTimes.size();++i) metrics << (i ? ", " : "") << permutationTimes[i];
    metrics << "],\n  \"qr_prepare_ms\": [";
    for (size_t i=0;i<qrTimes.size();++i) metrics << (i ? ", " : "") << qrTimes[i];
    metrics << "],\n  \"jacobi_ms\": [";
    for (size_t i=0;i<jacobiTimes.size();++i) metrics << (i ? ", " : "") << jacobiTimes[i];
    metrics << "],\n  \"recovery_ms\": [";
    for (size_t i=0;i<recoveryTimes.size();++i) metrics << (i ? ", " : "") << recoveryTimes[i];
    metrics << "],\n  \"qr_core_ms\": [";
    for(size_t i=0;i<qrCoreTimes.size();++i) metrics << (i ? ", " : "") << qrCoreTimes[i];
    metrics << "],\n  \"qr_compute_ms\": [";
    for(size_t i=0;i<qrCoreTimes.size();++i) metrics << (i ? ", " : "") << qrCoreTimes[i];
    metrics << "],\n  \"qr_extract_ms\": [";
    for(size_t i=0;i<qrExtractTimes.size();++i) metrics << (i ? ", " : "") << qrExtractTimes[i];
    metrics << "],\n  \"device_counter_ticks_per_ms\": [";
    for(size_t i=0;i<counterRates.size();++i) metrics << (i ? ", " : "") << counterRates[i];
    metrics << "],\n  \"phase_system_counter\": [";
    for(size_t i=0;i<stageTicks.size();++i) {
        metrics << (i ? ", [" : "[");
        for(int j=0;j<8;++j) metrics << (j ? ", " : "") << stageTicks[i][j];
        metrics << "]";
    }
    metrics << "],\n  \"phase_timing_method\": \"GetSystemCycle calibrated by ACL event syscnt/elapsed\"";
#if SVD_PROFILE_GRAM_REFINEMENT
    metrics << ",\n  \"gram_refinement_profile\": {\"unit\": \"raw GetSystemCycle ticks; per-AIV cumulative; 4294967295 means overflow\","
        "\"fields\": [\"screen_calls\",\"accurate_dots\",\"refinement_ticks_including_dots\",\"dot_ticks\",\"solver_calls\",\"solver_ticks_excluding_refinement\"],\"aiv\": [";
    for(int w=0;w<aiv;++w) {
        metrics << (w ? ",[" : "[");
        for(int i=0;i<6;++i) metrics << (i ? "," : "") << static_cast<uint32_t>(state[w*8+i+2]);
        metrics << "]";
    }
    metrics << "]}";
#endif
    metrics << ",\n  \"tolerance\":" << c.tol << ", \"fp16_block_scaled\":" << (balanceHalf?"true":"false");
    if(c.profileStage3) metrics<<",\n  \"stage3_profile_enabled\":true,\"stage3_profile_file\":\"stage3_profile.csv\"";
    metrics << "\n}\n";
    if (!metrics) throw std::runtime_error("metrics write failed");
    return allConverged || c.fixed ? 0 : 2;
}

#include "mp_runner.hpp"
#include "triangular_mixed.hpp"
int main(int argc, char** argv) {
    try { auto c=Parse(argc,argv); return c.IsIteration() ? RunTriangularSvd(c) : c.precision=="mixed-toms25" ? RunVlowMixed(c) : Run(c); }
    catch (const std::exception& e) { std::cerr << "error: " << e.what() << '\n'; return 1; }
}
