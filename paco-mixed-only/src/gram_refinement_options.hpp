#pragma once
#ifndef SVD_ENABLE_GRAM_REFINEMENT
#define SVD_ENABLE_GRAM_REFINEMENT 1
#endif
#ifndef SVD_TRIM_REFINEMENT
#define SVD_TRIM_REFINEMENT 0
#endif
#ifndef SVD_FUSE_GRAM_REFINEMENT
#define SVD_FUSE_GRAM_REFINEMENT 1
#endif
#ifndef SVD_PROFILE_GRAM_REFINEMENT
#define SVD_PROFILE_GRAM_REFINEMENT 0
#endif

#ifndef SVD_EXTENDED_GRAM_REFINEMENT
#define SVD_EXTENDED_GRAM_REFINEMENT 0
#endif

namespace blocked_jacobi {
// These bounds select which tentative Gram entries get recomputed. They
// do not relax the stopping threshold or change a user's requested tol.
#if SVD_EXTENDED_GRAM_REFINEMENT
constexpr int kGramCandidateLimit = 32;
constexpr float kGramRecheckRatio = 16.0f;
#else
constexpr int kGramCandidateLimit = 8;
constexpr float kGramRecheckRatio = 4.0f;
#endif
} // namespace blocked_jacobi
