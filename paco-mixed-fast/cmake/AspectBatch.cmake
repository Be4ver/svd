# Aspect scheduling plus guarded, grouped independent small matrices.
# Load this cache in an empty build tree. Individual -D overrides follow -C.
include("${CMAKE_CURRENT_LIST_DIR}/Aspect.cmake")
foreach(feature IN ITEMS SVD_GROUP_MICRO_BATCH SVD_MICRO_PAIR_SUFFIX SVD_MICRO_ADAPTIVE)
    set(${feature} ON CACHE BOOL "Enable ${feature} in the batch build")
endforeach()
