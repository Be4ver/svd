#pragma once
#include "mp_stage_storage.hpp"
#include <array>

namespace triangular {
// Four tiles per dimension, first projection refreshed. Slots 0,1,2
// contain input A, Q0, R0 after the first QR. W and the square basis
// occupy slots 3,4 and share storage with the two Jacobi operands.
// Slot 5 (half-size) stores the two local QR matrices.
struct SquareRing {
    static constexpr int kStripes=8;
    static constexpr int B(int i) { return 2-i%3; }
    static constexpr int Left(int i) { return i?(B(i)+1)%3:1; }
    static constexpr int Panel(int i) { return i?B(i+1):B(0); }
    using Buffer=toms25::Buffer;
    const int steps;
    const size_t size;
    const Buffer* slots[3];
    Buffer temporary;
    std::array<std::unique_ptr<StageStorage>,4> qr;
    SquareRing(bool enabled,int n,int iterations,const Buffer& a,const Buffer& b0,const Buffer& b1)
        :steps(iterations),size(size_t(n)*n*4),slots{&a,&b1,&b0},
         temporary(enabled?size*5/2:0) {
        if(!enabled) return;
        if(n<256 || n%256 || n>16384 || steps<1)
            throw std::logic_error("invalid compact square storage");
        for(int i=0;i<4;++i) {
            const auto* window=i==3?&temporary:slots[i];
            qr[i]=std::make_unique<StageStorage>(StageStorageLayout{size/2,size/2,size/2},
                                                 window,&temporary,2*size);
        }
    }
    const Buffer* FinalB() const { return slots[B(steps)]; }
    const Buffer* FinalOutput() const { return slots[B(steps+1)]; }
    const StageStorage* InputQr() const { return qr[3].get(); }
    const StageStorage* BasisQr(int i) const { return qr[Panel(i)].get(); }
    void CheckStep(int i,void* b,void* left,void* nextB,void* nextLeft) const {
        if(b!=slots[B(i)]->ptr || nextB!=slots[B(i+1)]->ptr ||
           (left && (left!=slots[Left(i)]->ptr || nextLeft!=b)))
            throw std::logic_error("square iteration buffer lifetime");
    }
};
} // namespace triangular
