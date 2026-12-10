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
  kBridgeRowsRequested = 12,
  kBridgeRowsLoaded = 13,
  kBridgeRowsAvoided = 14,
  kLocalTilesOpened = 15,
  kLocalCandidates = 16,
  kBridgeAdjacencyEntriesLoaded = 17,
  kBridgeGraphBytesLoaded = 18,
  kLocalTilesConsidered = 19,
  kLocalRowsExactTested = 20,
  kLocalDirectoryBytes = 21,
  kLocalRegionsClaimed = 22,
  kLocalStateOverflows = 23,
  kFeatureCacheGroupsTested = 24,
  kFeatureCacheGroupsPassed = 25,
  kFeatureCacheCandidateIdsLoaded = 26,
  kFeatureCacheExactMatches = 27,
  kLocalUniqueRegions = 28,
  kBridgeMaskRowsTested = 29,
  kBridgeMaskRowsRejected = 30,
  kBridgeMaskWordsLoaded = 31,
  kBridgeRowsConsumed = 32,
  kBridgeConsumedWithAdjacency = 33,
  kBridgeReturnOnlyRejected = 34,
  kBridgeQueueRowsRemoved = 35,
  kBridgeQueueCompaction = 36,
  kNumSlots = 37
};

static __device__ unsigned long long g_stage_cycles[kNumSlots];

}  // namespace navix_prof
#endif
