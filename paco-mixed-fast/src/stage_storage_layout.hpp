#pragma once
#include <cstddef>
#include "projection_contract.hpp"

namespace triangular {
// Shapes are decoded after a possible input transpose, so m >= n.
// Each slot is owned by the ACL stream for the complete invocation.
// Status and order arrays are deliberately excluded from this layout.
struct StageStorageLayout {
    size_t inputBytes, leftBytes, partialBytes;

    static constexpr StageStorageLayout ForProjection(
        size_t right, size_t left, size_t output, bool packed, bool stacked) {
        constexpr size_t digits=projection_contract::kDigits;
        constexpr size_t rowBytes=digits*projection_contract::kDigitBytes;
        return {right*rowBytes*(packed?digits:1),left*rowBytes,
                (stacked?size_t(projection_contract::PlaneStride(int(output))):output)
                    *4*(packed || stacked?digits:1)};
    }

    static constexpr StageStorageLayout ForSolve(int m,int n,bool packed,
            bool stacked,bool columns,bool direct) {
        const size_t mn=size_t(m)*n, nn=size_t(n)*n;
        // A square refresh forms L^T A. A tall one forms A V with
        // V as the right operand, or V^T A^T for column-major output.
        if(m==n) return ForProjection(nn,nn,nn,false,false);
        const bool rightIsSmall=packed || (!direct && !columns);
        return ForProjection(rightIsSmall?nn:mn,rightIsSmall?mn:nn,mn,packed,stacked);
    }

    constexpr bool Enabled() const { return inputBytes!=0; }
    constexpr size_t Total() const { return inputBytes+leftBytes+partialBytes; }
};
} // namespace triangular
