#pragma once
#include "mp_mm.hpp"
#include "stage_storage_layout.hpp"

namespace triangular {
// The three disjoint allocations are used for the two operand encodings
// and integer partials. Before and after the projection they are free
// for Jacobi scratch. The logical view keeps its own extent, and Buffer
// allocates private storage if a padded Jacobi matrix does not fit.
struct StageStorage {
    toms25::Buffer input,left,partial;
    explicit StageStorage(StageStorageLayout sizes,const toms25::Buffer* operands=nullptr,
                          const toms25::Buffer* output=nullptr,size_t begin=0):
        input(sizes.inputBytes,operands),
        left(sizes.leftBytes,operands,operands?sizes.inputBytes:0),
        partial(sizes.partialBytes,output,begin) {
        if(operands && (sizes.inputBytes+sizes.leftBytes>operands->bytes ||
           (operands==output && begin<sizes.inputBytes+sizes.leftBytes)))
            throw std::logic_error("overlapping stage buffers");
        if(output && (begin>output->bytes || sizes.partialBytes>output->bytes-begin))
            throw std::logic_error("invalid stage output buffer");
    }
    const toms25::Buffer& Matrix() const { return input.bytes>=left.bytes?input:left; }
    const toms25::Buffer& Basis() const { return input.bytes>=left.bytes?left:input; }
    void CheckProjection(StageStorageLayout sizes) const {
        if(input.bytes!=sizes.inputBytes || left.bytes!=sizes.leftBytes ||
           partial.bytes!=sizes.partialBytes)
            throw std::logic_error("inconsistent projection and Jacobi storage layout");
    }
};
} // namespace triangular
