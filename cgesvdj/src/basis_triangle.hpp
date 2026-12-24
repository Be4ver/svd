#pragma once
#include "kernel_operator.h"

namespace basis_product {
// W is a square FP32 matrix. Only complete 128-row panels reach this code.
// Pair a short row of the upper triangle with a long row for constant-cost
// indexing. This also handles the middle row of an odd number of panels.
__aicore__ inline void Upper(int id, int tiles, int& i, int& j) {
    int row=id/(tiles+1), off=id-row*(tiles+1);
    if(off<tiles-row) { i=row; j=row+off; }
    else { i=tiles-1-row; j=off-1; }
}
} // namespace basis_product
