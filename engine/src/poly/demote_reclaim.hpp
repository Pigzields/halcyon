// src/poly/demote_reclaim.hpp - opt-in resident-fit demote_kv skip, generation-overflow
// proactive demotion, and post-demote un-lent loan cut reclaim helpers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

constexpr bool demote_reclaim_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

constexpr bool should_skip_demote_for_resident_fit(bool flag_on, bool force,
                                                   int64_t whole_rows_needed,
                                                   int64_t kv_rows_mapped,
                                                   int kv_stage_resident) noexcept {
    if (!flag_on || force || kv_stage_resident <= 0 || whole_rows_needed <= 0) return false;
    const int64_t resident = static_cast<int64_t>(kv_stage_resident);
    return whole_rows_needed <= resident && kv_rows_mapped <= resident;
}

constexpr bool should_proactive_demote_on_resident_overflow(bool flag_on, bool kv_demote_skipped,
                                                            bool kv_staged, bool kv_demoted,
                                                            bool kv_promoting, int64_t pos,
                                                            int64_t target_whole_rows,
                                                            int kv_stage_resident) noexcept {
    return flag_on && kv_demote_skipped && kv_staged && !kv_demoted && !kv_promoting &&
           pos > 0 && kv_stage_resident > 0 &&
           target_whole_rows > static_cast<int64_t>(kv_stage_resident);
}

constexpr int64_t demote_kv_live_rows(bool flag_on, int64_t pos, int64_t load_rows_hi) noexcept {
    if (!flag_on) return pos;
    return load_rows_hi > pos ? load_rows_hi : pos;
}

struct PendingLoanCuts {
    size_t stage_cut = 0;
    size_t prompt_cut = 0;
    size_t carry_cut = 0;
    size_t lend_cut = 0;
    bool stage_mapped = false;
    bool prompt_mapped = false;
    bool carry_mapped = false;
    bool lend_mapped = false;
};

constexpr size_t saturating_add_demote_bytes(size_t a, size_t b) noexcept {
    return (std::numeric_limits<size_t>::max() - a < b) ? std::numeric_limits<size_t>::max() : (a + b);
}

constexpr size_t sum_unlent_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = 0;
    if (!c.stage_mapped) total = saturating_add_demote_bytes(total, c.stage_cut);
    if (!c.prompt_mapped) total = saturating_add_demote_bytes(total, c.prompt_cut);
    if (!c.carry_mapped) total = saturating_add_demote_bytes(total, c.carry_cut);
    if (!c.lend_mapped) total = saturating_add_demote_bytes(total, c.lend_cut);
    return total;
}

constexpr size_t sum_all_cuts(const PendingLoanCuts& c) noexcept {
    size_t total = c.stage_cut;
    total = saturating_add_demote_bytes(total, c.prompt_cut);
    total = saturating_add_demote_bytes(total, c.carry_cut);
    total = saturating_add_demote_bytes(total, c.lend_cut);
    return total;
}

constexpr size_t deduct_unlent_cuts(PendingLoanCuts& c, size_t actual_grown) noexcept {
    size_t rem = actual_grown;
    const auto take = [&](bool mapped, size_t& cut) noexcept {
        if (mapped || rem == 0 || cut == 0) return;
        const size_t d = std::min(cut, rem);
        cut -= d;
        rem -= d;
    };
    take(c.stage_mapped, c.stage_cut);
    take(c.prompt_mapped, c.prompt_cut);
    take(c.carry_mapped, c.carry_cut);
    take(c.lend_mapped, c.lend_cut);
    return actual_grown - rem;
}

constexpr size_t compute_uncredited_refill_growth(size_t before_bytes, size_t after_bytes,
                                                  size_t before_all_cuts, size_t after_all_cuts) noexcept {
    const size_t grew = after_bytes > before_bytes ? (after_bytes - before_bytes) : 0;
    const size_t already_credited = before_all_cuts > after_all_cuts ? (before_all_cuts - after_all_cuts) : 0;
    return grew > already_credited ? (grew - already_credited) : 0;
}

constexpr size_t compute_post_demote_cut_grow(size_t pending_cut, size_t headroom) noexcept {
    return std::min(pending_cut, headroom);
}

}  // namespace strata::poly
