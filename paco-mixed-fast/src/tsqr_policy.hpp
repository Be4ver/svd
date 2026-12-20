#pragma once

namespace triangular {
// Keep every Householder problem within the existing 8192-row contract.
// The extent of the long output never enters a dot product in AV.
struct TallQrPartition {
    static constexpr int kMaxLeafRows=8192;
    static constexpr int kMaxLeaves=4;
    int rows;
    int columns;
    int leafRows;
    constexpr int Pieces() const {
        return leafRows>0 ? 1+(rows-1)/leafRows : 1;
    }
    constexpr int Begin(int i) const {
        // Split in 64-row tiles. Extra tiles go to the first panels,
        // so all later panels fit in the first panel's scratch.
        const int blocks=rows/64,parts=Pieces();
        const int extra=blocks%parts;
        return 64*(i*(blocks/parts)+(i<extra?i:extra));
    }
    constexpr int Count(int i) const { return Begin(i+1)-Begin(i); }
    constexpr bool Valid() const {
        return rows>0 && rows<=kMaxLeaves*kMaxLeafRows && rows%64==0 &&
               columns>=128 && columns<=512 && columns%64==0 &&
               leafRows>0 && leafRows<=kMaxLeafRows && leafRows%64==0 &&
               Pieces()>=2 && Pieces()<=kMaxLeaves &&
               Count(Pieces()-1)>=2*columns && Count(0)<=leafRows &&
               Pieces()*columns<=kMaxLeafRows;
    }
};
} // namespace triangular
