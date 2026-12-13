#pragma once

#include <stdexcept>
#include <string>
#include <cstring>
#include <cstdint>

namespace blocked_jacobi {

enum class MpQr1Precision { Fp16, Fp32 };

constexpr MpQr1Precision DefaultMpQr1Precision() {
    return MpQr1Precision::Fp16;
}

inline MpQr1Precision ParseMpQr1Precision(const std::string& value) {
    if (value == "fp16") return MpQr1Precision::Fp16;
    if (value == "fp32") return MpQr1Precision::Fp32;
    throw std::runtime_error("--mp-qr1-precision requires fp16|fp32");
}

inline const char* MpQr1PrecisionName(MpQr1Precision precision) {
    return precision == MpQr1Precision::Fp16 ? "fp16" : "fp32";
}

constexpr bool IsMixedPipelineShapeSupported(int rows, int cols) {
    return rows >= 1 && rows <= 8192 && cols >= 1 && cols <= rows;
}

inline std::uint16_t FloatToHalfBits(float value) {
    std::uint32_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    const std::uint16_t sign=static_cast<std::uint16_t>((bits>>16)&0x8000u);
    const std::uint32_t exponent=(bits>>23)&0xffu;
    const std::uint32_t mantissa=bits&0x7fffffu;
    if(exponent==0xffu) {
        if(mantissa==0) return static_cast<std::uint16_t>(sign|0x7c00u);
        std::uint16_t payload=static_cast<std::uint16_t>(mantissa>>13);
        if(payload==0) payload=1;
        return static_cast<std::uint16_t>(sign|0x7c00u|payload);
    }
    const int halfExponent=static_cast<int>(exponent)-127+15;
    if(halfExponent>=31) return static_cast<std::uint16_t>(sign|0x7c00u);
    if(halfExponent<=0) {
        if(halfExponent < -10) return sign;
        const std::uint32_t significand=mantissa|0x800000u;
        const int shift=14-halfExponent;
        std::uint32_t rounded=significand>>shift;
        const std::uint32_t remainder=significand&((1u<<shift)-1u);
        const std::uint32_t halfway=1u<<(shift-1);
        if(remainder>halfway || (remainder==halfway && (rounded&1u))) ++rounded;
        return static_cast<std::uint16_t>(sign|rounded);
    }
    std::uint32_t rounded=(static_cast<std::uint32_t>(halfExponent)<<10)|(mantissa>>13);
    const std::uint32_t remainder=mantissa&0x1fffu;
    if(remainder>0x1000u || (remainder==0x1000u && (rounded&1u))) ++rounded;
    return static_cast<std::uint16_t>(sign|rounded);
}

inline float HalfBitsToFloat(std::uint16_t value) {
    const std::uint32_t sign=static_cast<std::uint32_t>(value&0x8000u)<<16;
    std::uint32_t exponent=(value>>10)&0x1fu;
    std::uint32_t mantissa=value&0x03ffu;
    std::uint32_t bits=sign;
    if(exponent==0) {
        if(mantissa!=0) {
            int unbiased=-14;
            while((mantissa&0x0400u)==0) { mantissa<<=1; --unbiased; }
            mantissa&=0x03ffu;
            bits|=static_cast<std::uint32_t>(unbiased+127)<<23;
            bits|=mantissa<<13;
        }
    } else if(exponent==0x1fu) {
        bits|=0x7f800000u|(mantissa<<13);
    } else {
        bits|=(exponent-15u+127u)<<23;
        bits|=mantissa<<13;
    }
    float result=0.0f;
    std::memcpy(&result,&bits,sizeof(result));
    return result;
}

}  // namespace blocked_jacobi
