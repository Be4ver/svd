# Reproduce the mixed SVD development build with all scheduling experiments.
# Load with cmake -C cmake/Aspect.cmake -S . -B build-aspect
# Individual -D options override these initial cache values.
foreach(feature IN ITEMS
    SVD_SKIP_EMPTY_CROSS_RUNS
    SVD_MASKED_REFINEMENT
    SVD_REUSE_GRAM_DIAGONAL
    SVD_ANTIDIAGONAL_PAIRS
    SVD_INPLACE_BASIS_QR
    SVD_SINGLE_PANEL_QR
    SVD_STREAM_WY
    SVD_REUSE_OUTPUT_NORMS
    SVD_ROTATE_PAIR_SLOTS
    SVD_ALIGNED_QR_IO
    SVD_COMPACT_PAIR_CACHE
    SVD_ROW_GENERATIONS
    SVD_PARALLEL_TAIL
    SVD_REUSE_STAGE_STORAGE
    SVD_FUSED_SKIP
    SVD_TRIM_REFINEMENT
    SVD_INTERLEAVE_LONG_PAIRS)
    set(${feature} ON CACHE BOOL "Enable ${feature} in the aspect build")
endforeach()
