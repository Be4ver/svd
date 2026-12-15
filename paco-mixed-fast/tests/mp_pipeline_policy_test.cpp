#include "block_selection.hpp"
#include "mp_pipeline_policy.hpp"
#include <cassert>
#include <stdexcept>

int main() {
    using blocked_jacobi::MpQr1Precision;
    using blocked_jacobi::ParseMpQr1Precision;

    assert(blocked_jacobi::DefaultMpQr1Precision() == MpQr1Precision::Fp16);
    assert(ParseMpQr1Precision("fp16") == MpQr1Precision::Fp16);
    assert(ParseMpQr1Precision("fp32") == MpQr1Precision::Fp32);
    assert(std::string(blocked_jacobi::MpQr1PrecisionName(MpQr1Precision::Fp16)) == "fp16");
    assert(std::string(blocked_jacobi::MpQr1PrecisionName(MpQr1Precision::Fp32)) == "fp32");

    bool rejected = false;
    try { (void)ParseMpQr1Precision("bf16"); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);

    assert(blocked_jacobi::IsMixedPipelineShapeSupported(1024, 1024));
    assert(blocked_jacobi::IsMixedPipelineShapeSupported(1024, 768));
    assert(!blocked_jacobi::IsMixedPipelineShapeSupported(768, 1024));
    assert(!blocked_jacobi::IsMixedPipelineShapeSupported(0, 0));

    assert(blocked_jacobi::FloatToHalfBits(0.0f) == 0x0000u);
    assert(blocked_jacobi::FloatToHalfBits(1.0f) == 0x3c00u);
    assert(blocked_jacobi::FloatToHalfBits(-2.0f) == 0xc000u);
    assert(blocked_jacobi::FloatToHalfBits(65504.0f) == 0x7bffu);
    assert(blocked_jacobi::FloatToHalfBits(0x1p-24f) == 0x0001u);
    assert(blocked_jacobi::FloatToHalfBits(0x1p-25f) == 0x0000u);
    assert(blocked_jacobi::HalfBitsToFloat(0x3c00u) == 1.0f);
    assert(blocked_jacobi::HalfBitsToFloat(0xc000u) == -2.0f);

    const auto blocks = SelectMixedBlockSizes(8192, 1, 0, 0);
    assert(blocks.fp16Block == 64);
    assert(blocks.fp32Block == 64);
}
