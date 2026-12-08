#pragma once

#include <cstdint>

#ifndef NAVIX_PROFILE_STAGES
#define NAVIX_PROFILE_STAGES 0
#endif

#if NAVIX_PROFILE_STAGES
namespace navix_prof {

enum StageIdx : uint32_t {
  kInit = 0,
  kSeed1stDist = 1,
  kStageBC1Hop = 2,
  kStageD2Hop = 3,
  kStageEDist = 4,
  kTopkSort = 5,
  kPickupParents = 6,
  kPostFilterWrite = 7,
  kTotalIters = 8,
  kTotalQueries = 9,
  kTotalCandidates = 10,
  kTotalBridges = 11,
  kNumSlots = 12
};

static __device__ unsigned long long g_stage_cycles[kNumSlots];

}  // namespace navix_prof
#endif
