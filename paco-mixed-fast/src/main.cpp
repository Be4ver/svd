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
#include "qr_shape_policy.hpp"
#include "tsqr_policy.hpp"
#include "square_tile_policy.hpp"
#include "projection_contract.hpp"
#include "pair_version_cache.hpp"
#include "rank_output_policy.hpp"
#include "band_start.hpp"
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
    blocked_jacobi::BandStart band{0,0};
    blocked_jacobi::PairOrder pairOrder=blocked_jacobi::PairOrder::Auto;
    float tol = std::numeric_limits<float>::epsilon();
    bool fixed = false, overlap = true, computeU = false, gramL0c = true, rAccumulate = false;
    std::string input = "../input", output = "../output";
    std::string qr = "auto";
    triangular::RowOrder rowOrder=triangular::RowOrder::Auto;
    triangular::QForm qrForm=triangular::QForm::Auto;
    std::string leftBasis="auto";
    std::string tallSeed="auto";
    std::string tallFinal="auto";
    std::string tallProduct="auto";
    std::string tallQr="auto";
    std::string preset="default";
    std::string micro="auto";
    bool useMicro=false;
    bool useMicroFinish=false;
    bool traceQr=false;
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
    int tsqrLeafRows=0,squareTiles=0,squareStripes=0;
    bool IsIteration() const { return precision=="mixed" || precision=="fp32-iter"; }
    std::string mpStage1Stop="plateau";
    bool mpFp16BlockAuto=true,mpFp32BlockAuto=true;
    bool preserveSmallVt=false;
    bool skipUnchangedPairs=false;
    bool profileStage3=false;
    blocked_jacobi::PairSchedule pairSchedule=blocked_jacobi::PairSchedule::Auto;
    bool pairScheduleSpecified=false;
    std::string mpFinalQNormalize="auto";
};

#include "block_selection.hpp"

// Opt-in policy. It is a function of shape and caller options only.
// No matrix inspection, host timing, case indices or benchmark condition
// numbers may decide the dispatch. Explicit hand-tuning takes precedence.
static void AspectDefaults(Config& c,int order) {
    if(!c.accurateTail)
        throw std::runtime_error("--preset aspect requires mixed with compensated refresh");
    if(c.rows!=c.cols) {
        const bool automaticSeed=c.tallSeed=="auto" && !c.lowCapSpecified && !c.fixed &&
            !c.block && !c.mpFp16Block && c.mpFp16Tol==1e-2f && c.mpStage1Stop=="plateau";
        if(c.tallProduct=="auto" && c.tallFinal!="direct" &&
           (order==64 || order==320) && projection_contract::PackedRightSupported(order))
            c.tallProduct="packed";
        if(order==64 && c.refreshAfter<=1) {
            if(automaticSeed) c.tallSeed="qr";
            if(c.tallQr=="auto" && c.tallFinal!="direct" && c.tallProduct!="columns" && c.tallProduct!="packed-columns" &&
               triangular::UseSinglePanel(std::max(c.rows,c.cols),order,c.qrForm,false))
                c.tallQr="guarded";
        }
        if(order==320 && !c.projectionSteps && c.refreshAfter<=1 &&
           (c.tallFinal=="auto" || c.tallFinal=="qr" || c.tallFinal=="factor") && !c.fixed) {
            c.projectionSteps=2;
            // The QR seed skips the FP16 sweep. Preserve V across the
            // second step so Jacobi can consume R directly. Restrict the
            // automatic change to the measured, packed, aligned shape.
            if(automaticSeed && !c.emitB && c.tallFinal=="auto" && c.tallProduct=="packed" &&
               std::max(c.rows,c.cols)%64==0) {
                c.tallSeed="qr";
                c.tallFinal="factor";
            }
        }
    }
    if(order>=320 && c.pairOrder==blocked_jacobi::PairOrder::Auto)
        c.pairOrder=blocked_jacobi::PairOrder::Anti;
}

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
        "[--preset default|aspect] [--qr auto|on|off] [--qr-row-order auto|norm|none] [--qr-q auto|thin|full] "
        "[--left-basis auto|compact|direct] [--tall-seed auto|fp16|qr] [--tall-final auto|qr|factor|polish|direct] "
        "[--tall-product auto|packed|layered|stacked|columns|packed-columns] [--tall-qr auto|householder|guarded] [--trace-qr] [--micro auto|on|off] [--tsqr-leaf-rows M] "
#if SVD_TILED_SQUARE
        "[--square-tiles 3|4] [--square-stripes 8] "
#endif
        "[--pair-order auto|circle|anti|finish] [--band-sweeps 0..8] [--band-width blocks] [--band-layout scan|compact|grow] "
        "[--input-dir ../input] [--output-dir ../output]");
    Config c{};
    bool bandSpecified=false,layoutSpecified=false;
    c.device=Integer(argv[1]);
    c.rows=Integer(argv[2]);
    c.cols=Integer(argv[3]);
    c.batch=Integer(argv[4]);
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
        if (flag == "--trace-qr") { c.traceQr = true; continue; }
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
        else if (flag == "--preset") {
            c.preset=value;
            if(c.preset!="default" && c.preset!="aspect")
                throw std::runtime_error("--preset expects default or aspect");
        }
        else if (flag == "--pair-order") {
            using blocked_jacobi::PairOrder;
            const std::string name(value);
            if (name=="auto") c.pairOrder=PairOrder::Auto;
            else if (name=="circle") c.pairOrder=PairOrder::Circle;
            else if (name=="anti") c.pairOrder=PairOrder::Anti;
            else if (name=="finish") c.pairOrder=PairOrder::Finish;
            else throw std::runtime_error("--pair-order requires auto|circle|anti|finish");
        }
        else if (flag == "--pair-schedule") {
            c.pairScheduleSpecified=true;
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
        else if (flag == "--square-stripes") {
            c.squareStripes=Integer(value);
            if(!SVD_TILED_SQUARE || c.squareStripes!=8)
                throw std::runtime_error("--square-stripes 8 requires a tiled square build");
        }
        else if (flag == "--square-tiles") {
            c.squareTiles=Integer(value);
            if(!SVD_TILED_SQUARE || (c.squareTiles!=3 && c.squareTiles!=4))
                throw std::runtime_error("--square-tiles 3|4 requires a tiled square build");
        }
        else if (flag == "--tsqr-leaf-rows") {
            c.tsqrLeafRows=Integer(value);
            if(c.tsqrLeafRows<1) throw std::runtime_error("--tsqr-leaf-rows expects a positive row limit");
        }
        else if (flag == "--micro") {
            c.micro=value;
            if(c.micro!="auto" && c.micro!="on" && c.micro!="off")
                throw std::runtime_error("--micro requires auto|on|off");
        }
        else if (flag == "--tall-seed") {
            c.tallSeed=value;
            if(c.tallSeed!="auto" && c.tallSeed!="fp16" && c.tallSeed!="qr")
                throw std::runtime_error("--tall-seed requires auto|fp16|qr");
        }
        else if (flag == "--tall-final") {
            c.tallFinal=value;
            if(c.tallFinal!="auto" && c.tallFinal!="qr" && c.tallFinal!="factor" &&
               c.tallFinal!="polish" && c.tallFinal!="direct")
                throw std::runtime_error("--tall-final requires auto|qr|factor|polish|direct");
        }
        else if (flag == "--tall-qr") {
            c.tallQr=value;
            if(c.tallQr!="auto" && c.tallQr!="householder" && c.tallQr!="guarded")
                throw std::runtime_error("--tall-qr requires auto|householder|guarded");
        }
        else if (flag == "--tall-product") {
            c.tallProduct=value;
            if(c.tallProduct!="auto" && c.tallProduct!="packed" && c.tallProduct!="layered" &&
               c.tallProduct!="stacked" && c.tallProduct!="columns" && c.tallProduct!="packed-columns")
                throw std::runtime_error("--tall-product requires auto|packed|layered|stacked|columns|packed-columns");
        }
        else if (flag == "--qr-row-order") {
            const std::string name(value);
            if(name=="auto") c.rowOrder=triangular::RowOrder::Auto;
            else if(name=="norm") c.rowOrder=triangular::RowOrder::Norm;
            else if(name=="none") c.rowOrder=triangular::RowOrder::None;
            else throw std::runtime_error("--qr-row-order requires auto|norm|none");
        }
        else if (flag == "--qr-q") {
            const std::string name(value);
            if(name=="auto") c.qrForm=triangular::QForm::Auto;
            else if(name=="thin") c.qrForm=triangular::QForm::Thin;
            else if(name=="full") c.qrForm=triangular::QForm::Full;
            else throw std::runtime_error("--qr-q requires auto|thin|full");
        }
        else if (flag == "--left-basis") {
            c.leftBasis=value;
            if(c.leftBasis!="auto" && c.leftBasis!="compact" && c.leftBasis!="direct")
                throw std::runtime_error("--left-basis requires auto|compact|direct");
        }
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
        } else if (flag == "--band-sweeps") {
            bandSpecified=true;
            c.band.passes=Integer(value);
            if(c.band.passes<0 || c.band.passes>8)
                throw std::runtime_error("--band-sweeps expects 0..8");
        } else if (flag == "--band-layout") {
            layoutSpecified=true;
            const std::string layout=value;
            if(layout!="scan" && layout!="compact" && layout!="grow")
                throw std::runtime_error("--band-layout expects scan, compact or grow");
            c.band.compact=layout!="scan";
            c.band.growing=layout=="grow";
        } else if (flag == "--band-width") {
            c.band.width=Integer(value);
            if(c.band.width<1 || c.band.width>254)
                throw std::runtime_error("--band-width expects a positive number of row blocks (1..254)");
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
    if (!c.emitB && c.precision=="mixed-toms25")
        throw std::runtime_error("mixed-toms25 requires Vt and B_rot");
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
    const bool wide=c.precision=="mixed" && c.rows<c.cols;
    const int order=wide?c.rows:c.cols;
    if(c.squareTiles) {
        const triangular::SquareTilePlan plan{order,c.squareTiles};
        if(!plan.Valid() || c.rows!=c.cols || c.tsqrLeafRows || c.preset!="aspect" ||
           c.batch!=1 || !c.accurateTail || c.emitB || c.rowOrder==triangular::RowOrder::Norm ||
           c.qrForm!=triangular::QForm::Auto)
            throw std::runtime_error("tiled QR needs a square mixed aspect solve, batch 1, no B, unsorted aligned tiles");
    }
    if(!c.squareTiles && !c.tsqrLeafRows && c.rows>8192 && c.preset=="aspect")
        c.tsqrLeafRows=triangular::TallQrPartition::kMaxLeafRows;
    if(c.tsqrLeafRows) {
        const triangular::TallQrPartition part{c.rows,c.cols,c.tsqrLeafRows};
        if(!part.Valid() || c.preset!="aspect" || !c.accurateTail || c.batch!=1 ||
           c.emitB || c.rowOrder==triangular::RowOrder::Norm || c.qrForm==triangular::QForm::Full ||
           c.tallQr=="guarded" || c.tallFinal=="direct" || !projection_contract::PackedRightSupported(order) ||
           (c.tallProduct!="auto" && c.tallProduct!="packed"))
            throw std::runtime_error("TSQR requires tall aspect mixed --no-b-rot, packed AV, unsorted thin QR, 2..4 aligned leaves and 128..512 aligned columns");
        c.tallProduct="packed";
        if(!c.projectionSteps) c.projectionSteps=std::max(2,c.refreshAfter);
        if(c.tallFinal=="auto") c.tallFinal="factor";
        if(c.tallSeed=="auto" && c.refreshAfter<=1 && !c.fixed && !c.lowCapSpecified &&
           !c.block && !c.mpFp16Block && c.mpFp16Tol==1e-2f && c.mpStage1Stop=="plateau")
            c.tallSeed="qr";
    }
    if(c.preset=="aspect") AspectDefaults(c,order);
    const bool presetBand=c.preset=="aspect" && order>=320 && !bandSpecified && !c.fixed &&
        (!c.skipSpecified || c.skipUnchangedPairs) && c.sweeps>4;
    const bool explicitOrder=c.pairOrder!=blocked_jacobi::PairOrder::Auto;
    if(explicitOrder && (!c.IsIteration() || c.micro=="on"))
        throw std::runtime_error("--pair-order requires a blocked mixed or fp32-iter solve");
    if((c.band.width || c.band.compact) && !c.band.passes && !presetBand)
        throw std::runtime_error("band width and compact layout require --band-sweeps");
    if(c.band.passes && (!c.IsIteration() || c.fixed || c.micro=="on"))
        throw std::runtime_error("--band-sweeps requires a converged blocked mixed or fp32-iter solve");
    if(!c.IsIteration() && (c.rowOrder!=triangular::RowOrder::Auto ||
       c.qrForm!=triangular::QForm::Auto || c.leftBasis!="auto"))
        throw std::runtime_error("QR shape options require mixed or fp32-iter");
    if(c.omitSeed && c.precision!="fp32-iter")
        throw std::runtime_error("--omit-seed is available with --precision fp32-iter");
    // Keep the general implementation for non-default algorithm controls
    // and for B_rot. A single AIV cannot report inter-core pair diagnostics.
    const bool microEligible=c.accurateTail && c.rows==c.cols &&
        triangular::MicroOrder(c.cols) && !c.emitB && !c.fixed && !c.profileStage3 &&
        !c.block && !c.mpFp16Block && !c.mpFp32Block && !c.projectionSteps &&
        !c.lowCapSpecified && !c.skipSpecified && !c.refreshAfter && c.mpDiagLocalSweeps==1 &&
        !c.pairScheduleSpecified && !explicitOrder && !c.band.passes && c.mpFinalQNormalize!="off" &&
        c.qrForm==triangular::QForm::Auto && c.leftBasis=="auto" &&
        c.mpFp16Tol==1e-2f && c.mpStage1Stop=="plateau";
    // Order 64 uses the single-AIV kernel for the last stage only. The
    // existing QR and compensated refresh still run in the mixed pipeline.
    const bool finishEligible=c.accurateTail && order==64 && !c.emitB && !c.fixed &&
        !c.profileStage3 && !c.block && !c.mpFp32Block && !c.pairScheduleSpecified &&
        !c.skipSpecified && c.mpDiagLocalSweeps==1 && c.mpFinalQNormalize!="off" &&
        c.projectionSteps<=1 && c.refreshAfter<=1 && c.tallFinal!="direct";
    if(c.micro=="on" && !microEligible && !finishEligible)
        throw std::runtime_error("--micro on requires an unblocked 8/16/24/32 square or a one-step 64-order mixed finish without B_rot");
    c.useMicro=microEligible && c.micro!="off";
    const bool aspectPanel=c.preset=="aspect" && c.rows!=c.cols && order==64 &&
                           !explicitOrder && !c.band.passes && !c.mpFp16Block && !c.lowCapSpecified;
    c.useMicroFinish=finishEligible && (c.micro=="on" || (aspectPanel && c.micro=="auto"));
    if(c.useMicroFinish && aspectPanel && c.tallFinal=="auto") c.tallFinal="polish";
    if(c.IsIteration()) {
        if(c.qr=="off")
            throw std::runtime_error("iterated preconditioning requires QR");
        if(c.block) {
            if(c.mpFp16BlockAuto) c.mpFp16Block=c.block;
            if(c.mpFp32BlockAuto) c.mpFp32Block=c.block;
        }
        if(!c.lowCapSpecified) c.mpFp16MaxSweeps=1;
        c.mpQr1Precision=blocked_jacobi::MpQr1Precision::Fp32;
        if(!c.projectionSteps && c.tallFinal=="direct")
            c.projectionSteps=std::max(1,c.refreshAfter);
        if(!c.projectionSteps)
            c.projectionSteps=order<512 ? 1 : (order<2048 || order>=8192 ? 3 : 4);
    }
    if(c.accurateTail && !c.refreshAfter) c.refreshAfter=1;
    if(c.squareStripes && (c.squareTiles!=4 || c.refreshAfter!=1 || order%256 ||
       c.leftBasis=="compact" || !SVD_REUSE_STAGE_STORAGE))
        throw std::runtime_error("striped projection needs four tiles, refresh after step 1, direct basis and stage reuse");
    if(c.tallSeed!="auto" && (!c.accurateTail || c.rows==c.cols || c.refreshAfter!=1))
        throw std::runtime_error("--tall-seed requires rectangular mixed and refresh after step 1");
    if(c.tallSeed=="qr" && c.lowCapSpecified)
        throw std::runtime_error("--tall-seed qr has no FP16 sweeps");
    if(c.tallFinal!="auto" && (!c.accurateTail || c.rows==c.cols))
        throw std::runtime_error("--tall-final requires rectangular mixed with compensated refresh");
    if(c.tallProduct!="auto" && (!c.accurateTail || c.rows==c.cols))
        throw std::runtime_error("--tall-product requires rectangular mixed with compensated refresh");
    if(c.tallQr!="auto" && (!c.accurateTail || c.rows==c.cols || c.tallFinal=="direct"))
        throw std::runtime_error("--tall-qr requires rectangular QR after compensated projection");
    if(c.tallQr=="guarded" && !triangular::UseSinglePanel(std::max(c.rows,c.cols),order,c.qrForm,false))
        throw std::runtime_error("--tall-qr guarded requires SVD_SINGLE_PANEL_QR, short side 64, aligned long side, thin Q");
    if(c.tallProduct=="packed" && (!projection_contract::PackedRightSupported(order) || c.tallFinal=="direct"))
        throw std::runtime_error("packed product requires INT8, QR finish and a short side divisible by 32 up to 512");
    if(c.tallProduct=="columns" && (c.rows%64 || c.cols%64 || c.tallFinal=="direct" || c.tallQr=="guarded"))
        throw std::runtime_error("columns product requires a 64-aligned rectangle with Householder QR");
    if(c.tallProduct=="packed-columns" && (!projection_contract::PackedRightSupported(order)
       || c.rows%64 || c.cols%64 || c.tallQr=="guarded"))
        throw std::runtime_error("packed-columns requires INT8, 64-aligned sides, short side up to 512 and no guarded QR");
    if(c.tallFinal=="polish" && !c.useMicroFinish)
        throw std::runtime_error("--tall-final polish requires --micro on and a short side of 64");
    if((c.tallFinal=="factor" || c.tallFinal=="polish") && c.emitB)
        throw std::runtime_error("--tall-final factor or polish requires no B_rot");
    if(c.tallFinal=="direct" && (c.emitB || c.refreshAfter!=c.projectionSteps ||
       c.qrForm!=triangular::QForm::Auto || c.leftBasis!="auto"))
        throw std::runtime_error("--tall-final direct requires no B_rot and refresh at the last step without Q overrides");
    if(c.traceQr && (!c.accurateTail || c.rows==c.cols))
        throw std::runtime_error("--trace-qr requires mixed with a rectangular refresh");
    if(c.refreshAfter>c.projectionSteps) throw std::runtime_error("refresh beyond final projection step");
    if (c.local != 1) throw std::runtime_error("--local-sweeps must be 1: each pair is visited once per global sweep");
    if(c.mpDiagLocalSweeps<1||c.mpDiagLocalSweeps>4)
        throw std::runtime_error("--diag-local-sweeps must be 1..4");
    if(c.skipUnchangedPairs &&
       (c.batch!=1 || (c.cores!=0 && c.cores!=40) || !c.overlap || c.pipelineJobs || c.rAccumulate ||
        c.precision=="fp16"))
        throw std::runtime_error("unchanged-pair skipping requires one matrix, 40 AIVs, core-local scheduling, and FP32-capable non-R-accumulation mode");
    if (c.rows < 1 || (c.rows > 8192 && !c.tsqrLeafRows && !c.squareTiles) || c.cols < 1 || (c.cols > 8192 && !c.squareTiles) || c.batch < 1 || c.batch > 1000000 ||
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
        if(!c.squareTiles && !c.tsqrLeafRows && !blocked_jacobi::IsMixedPipelineShapeSupported(wide?c.cols:c.rows,order))
            throw std::runtime_error("mixed-toms25 and fp32-iter require 1 <= cols <= rows <= 8192");
        if(c.batch!=1 && !(c.useMicro && (c.preset=="aspect" || c.micro=="on")))
            throw std::runtime_error("batch>1 requires mixed --preset aspect or --micro on, an 8/16/24/32 square and --no-b-rot");
        if(c.device!=1 || (c.cores!=0 && c.cores!=40) ||
           c.rAccumulate || !c.overlap || c.pipelineJobs || !c.initQFile.empty())
            throw std::runtime_error("V_low requires device 1 and automatic 20 AIC / 40 AIV");
        if(c.mpFinalQNormalize=="on" && !(wide?c.computeVt:c.computeU))
            throw std::runtime_error("--mp-final-q-normalize on requires the long-side factor");
        auto validBlock=[](int b){return b==0||b==16||b==32||b==64;};
        if(!validBlock(c.mpFp16Block)||!validBlock(c.mpFp32Block)||
           c.mpFp16MaxSweeps<1||c.mpFp16MaxSweeps>200||
           !std::isfinite(c.mpFp16Tol)||c.mpFp16Tol<1e-4f||c.mpFp16Tol>0.5f)
            throw std::runtime_error("invalid V_low tuning argument");
        if(!c.skipSpecified || c.precision=="mixed-toms25") c.skipUnchangedPairs=true;
        c.preserveSmallVt=true;
        const auto blocks=SelectMixedBlockSizes(order,c.batch,c.mpFp16Block,c.mpFp32Block);
        c.mpFp16Block=blocks.fp16Block; c.mpFp32Block=blocks.fp32Block;
        c.mpFp16BlockAuto=!blocks.fp16Explicit; c.mpFp32BlockAuto=!blocks.fp32Explicit;
        if(c.squareTiles && (order%(2*c.mpFp16Block) || order%(2*c.mpFp32Block) ||
           (order>8192 && (c.mpFp16Block!=64 || c.mpFp32Block!=64))))
            throw std::runtime_error("tiled QR needs full row block pairs, block64 above 8192");
        const int nb=std::max(2,((order+c.mpFp32Block-1)/c.mpFp32Block+1)/2*2);
        if(presetBand) {
            const int divisor=c.rows!=c.cols && order==320 ? 8 : 16;
            c.band.passes=4;
            if(!c.band.width) c.band.width=std::max(1,nb/divisor);
            if(!layoutSpecified) c.band.compact=true;
        }
        if(c.band.passes) {
            if(!c.band.width) c.band.width=std::max(1,nb/8);
            if(c.band.compact && 2*c.band.width>=nb)
                throw std::runtime_error("compact band width must be less than half the block count");
            if(!c.skipUnchangedPairs || !c.band.Valid(nb,c.sweeps))
                throw std::runtime_error("initial band requires pair caching, 4..256 blocks, width <= blocks-2 and at least one unrestricted sweep");
        }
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
        // A wide right factor is recovered from J*A. Values alone need no J.
        c.computeU = requested.computeU || (requested.computeVt && requested.rows < requested.cols);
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
        sync(syncLines * 64),
        // Norms always occupy batch*rows FP32 elements until the final sort.
        bout(c.emitB?input.bytes:static_cast<size_t>(c.batch)*c.rows*sizeof(float)),
        sout(static_cast<size_t>(c.batch) * rank * sizeof(float)),
        vtout(c.computeVt?static_cast<size_t>(c.batch) * rank * c.cols * sizeof(float):0);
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
                (c.skipUnchangedPairs ? 4 : 0) | (c.emitB ? 0 : blocked_jacobi::kSkipRotatedOutput) |
                blocked_jacobi::PairScheduleFlags(pairPlan),c.profileStage3),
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
#ifndef SVD_CAMODEL_GRAPH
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
#endif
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
    std::vector<float> bt(c.emitB?original.size():0), sigma(finalS.bytes / sizeof(float)), vt(finalV.bytes / sizeof(float));
    if (c.emitB) finalB.Download(bt.data());
    finalS.Download(sigma.data());
    if (c.computeVt) finalV.Download(vt.data());
    if (!std::all_of(sigma.begin(), sigma.end(), [](float x){ return std::isfinite(x); }) ||
        !std::all_of(bt.begin(), bt.end(), [](float x){ return std::isfinite(x); }) ||
        !std::all_of(vt.begin(), vt.end(), [](float x){ return std::isfinite(x); }))
        throw std::runtime_error("SVD result exceeds FP32 output range or nonfinite device output");
    std::filesystem::create_directories(c.output);
    Write(c.output + "/sigma.bin", sigma);
    if (c.emitB) Write(c.output + "/B_rot.bin", bt);
    else std::filesystem::remove(c.output + "/B_rot.bin");
    if (c.computeVt) Write(c.output + "/Vt.bin", vt);
    else std::filesystem::remove(c.output + "/Vt.bin");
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
            << ", \"compute_vt\": " << (requested.computeVt ? "true" : "false")
            << ", \"b_rows\": " << (requested.emitB ? requested.rows : 0)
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
            << ", \"stage3_joint_q\": " << (split<0 && blocked_jacobi::JoinShortQ(
                jobs,aic,c.computeU,c.rAccumulate) ? "true" : "false")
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
