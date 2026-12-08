#pragma once
#include <cstdint>

namespace navix_diag {

struct G0DiagStats {
  unsigned long long iterations;
  unsigned long long clk_stage_a_reset;
  unsigned long long clk_stage_b_classify;
  unsigned long long clk_stage_c_emit_1hop;
  unsigned long long clk_stage_d_active_min;
  unsigned long long clk_stage_d_imbalance_wait;
  unsigned long long clk_stage_d_barrier_sync;
  unsigned long long clk_stage_e_distance;
  unsigned long long clk_topk_sort;
  unsigned long long clk_pickup_parents;
  unsigned long long clk_post_filter;

  // Work counters
  unsigned long long valid_1hop_emitted;
  unsigned long long sparse_parents;
  unsigned long long bridges_expanded;
  unsigned long long grandchildren_probed;
  unsigned long long grandchildren_passed_filter;
  unsigned long long grandchildren_emitted;
  unsigned long long filled_candidate_slots;
  unsigned long long stage_d_barrier_rounds;
};

}  // namespace navix_diag
