#pragma once

#include "coyote_core.hpp"
#include <cmath>
#include <numeric>
#include <utility>
#include <array>
#include <unordered_map>

namespace coyote {

enum class AIStyle : int {
    Conservative = 0,
    Balanced = 1,
    Aggressive = 2
};

struct BidEvent {
    int player_idx = 0;
    bool is_coyote = false;
    int bid = 0;
};

struct BidCandidate {
    bool is_coyote = false;
    int bid = 0;
    double score = 0.0;          // Expected game-winning equity (0..1)
    double survival_prob = 0.0;  // Round survival probability (0..1)
    double safe_prob = 0.0;      // P(T >= bid) for bid, or P(T < current_bid) for Coyote
    double next_call_prob = 0.0; // Estimated prob next player calls Coyote
};

struct AIAnalysis {
    bool valid = false;
    bool recommended_coyote = false;
    int recommended_bid = 1;
    double coyote_win_prob = 0.0;
    double expected_total = 0.0;
    std::array<double, NUM_CARD_TYPES> self_card_posterior{};
    std::vector<std::pair<int, double>> total_distribution;
    std::vector<BidCandidate> candidates;
};

// Opponent archetypes for normalized generative action likelihood & cross-round learning
// 0..6: Level-0 archetypes (deck-only subjective distribution)
// 7:    Level-1 Bayesian archetype (updates own-card belief from prior bids & AI's bid)
constexpr int NUM_ARCHETYPES = 9;
constexpr int ARCH_LEVEL1_IDX = 7;
constexpr int ARCH_HONEST_JUMPER_IDX = 8;

struct ArchetypeParams {
    double call_thresh;   // F(bid) threshold where opponent calls Coyote 50% of the time
    double call_temp;     // Logistic sharpness
    double p_plus1;       // Conditional raise-size probs given no-call
    double p_plus2;
    double p_plus3;
    double p_plus4;
    double open_frac;     // Preferred opening bid as fraction of E[T]
    double open_sigma;    // Spread of opening bid
    double lapse;         // Uniform lapse / bluff floor
    double prior_weight;  // Population prior weight
    bool is_level1;       // True if opponent updates own-card posterior from bids
};

constexpr std::array<ArchetypeParams, NUM_ARCHETYPES> ARCHETYPES = {{
    // 0: Sharp (+1 raiser, sharp caller at ~0.46)
    { 0.46, 0.075, 0.88, 0.08, 0.03, 0.01, 0.45, 3.0, 0.04, 0.22, false },
    // 1: Conservative (early caller at ~0.38, almost always +1, low opener)
    { 0.38, 0.080, 0.94, 0.04, 0.015, 0.005, 0.32, 2.5, 0.04, 0.16, false },
    // 2: Bluffer (calls late at ~0.55, frequent +2..+4 jumps, higher opener)
    { 0.55, 0.100, 0.55, 0.22, 0.13, 0.10, 0.62, 4.5, 0.05, 0.12, false },
    // 3: Optimistic / Loose (calls late at ~0.62, mostly +1/+2)
    { 0.62, 0.115, 0.72, 0.18, 0.07, 0.03, 0.56, 4.0, 0.05, 0.09, false },
    // 4: Trap / Slow-play (low opener, sharp caller at ~0.48)
    { 0.48, 0.085, 0.85, 0.10, 0.03, 0.02, 0.18, 2.0, 0.04, 0.09, false },
    // 5: Unpredictable / Diffuse (broad action model, protects against wild bluffs)
    { 0.50, 0.180, 0.45, 0.25, 0.18, 0.12, 0.50, 7.0, 0.12, 0.08, false },
    // 6: Minimal-Opener Strategic (opens at 1..2, sharp caller, occasional +2 parity jumps)
    { 0.48, 0.070, 0.78, 0.15, 0.05, 0.02, 0.04, 1.5, 0.04, 0.10, false },
    // 7: Level-1 Bayesian Sharp (updates own card belief from bids, low opener, sharp caller)
    { 0.48, 0.070, 0.80, 0.14, 0.04, 0.02, 0.10, 2.2, 0.04, 0.13, true  },
    // 8: Honest-Jumper (sharp caller, jumps +2..+12 when new bid is very safe)
    { 0.48, 0.075, 0.50, 0.16, 0.12, 0.08, 0.45, 3.0, 0.03, 0.08, false },
}};

namespace detail {

constexpr int DIST_MIN = -40;
constexpr int DIST_MAX = 220; // Covers 10-player max with x2 (190) safely
constexpr int DIST_SIZE = DIST_MAX - DIST_MIN + 1;

struct TotalDist {
    std::array<double, DIST_SIZE> prob{};
    std::array<double, DIST_SIZE + 1> cdf_lt_arr{}; // cdf_lt_arr[i] = P(T < DIST_MIN + i)
    std::array<std::pair<int, double>, 32> pts{};   // Zero-alloc inline sparse support
    int pts_count = 0;
    bool pts_overflow = false;
    int min_t = DIST_MAX;
    int max_t = DIST_MIN;
    double mean_t = 0.0;
    bool finalized = false;

    void add(int t, double p) {
        int clamped = std::clamp(t, DIST_MIN, DIST_MAX);
        prob[clamped - DIST_MIN] += p;
        if (clamped < min_t) min_t = clamped;
        if (clamped > max_t) max_t = clamped;
        finalized = false;
    }

    void finalize() {
        double cum = 0.0;
        double e = 0.0;
        pts_count = 0;
        pts_overflow = false;
        for (int i = 0; i < DIST_SIZE; ++i) {
            cdf_lt_arr[i] = cum;
            double p = prob[i];
            if (p > 0.0) {
                cum += p;
                int t = DIST_MIN + i;
                e += t * p;
                if (p > 1e-12) {
                    if (pts_count < 32) {
                        pts[pts_count++] = { t, p };
                    } else {
                        pts_overflow = true;
                    }
                }
            }
        }
        cdf_lt_arr[DIST_SIZE] = cum;
        mean_t = e;
        finalized = true;
    }

    // O(1) P(T < b)
    double prob_lt(int b) const {
        if (b <= DIST_MIN) return 0.0;
        if (b > DIST_MAX) return 1.0;
        if (finalized) {
            return std::clamp(cdf_lt_arr[b - DIST_MIN], 0.0, 1.0);
        }
        double s = 0.0;
        int end = std::min(b - 1, max_t);
        for (int t = min_t; t <= end; ++t) s += prob[t - DIST_MIN];
        return std::clamp(s, 0.0, 1.0);
    }

    // O(1) P(T >= b)
    double prob_ge(int b) const {
        return std::clamp(1.0 - prob_lt(b), 0.0, 1.0);
    }

    double expected() const {
        if (finalized) return mean_t;
        double e = 0.0;
        for (int t = min_t; t <= max_t; ++t) e += t * prob[t - DIST_MIN];
        return e;
    }
};

inline double sigmoid(double x) {
    if (x > 30.0) return 1.0;
    if (x < -30.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

inline TotalDist dist_given_all_table_cards(
    const std::vector<CardType>& table_cards,
    const DeckState& undealt_pool,
    const DeckState& fallback_discard_pool)
{
    TotalDist d;
    bool has_quest = false;
    for (CardType c : table_cards) {
        if (c == CardType::CQuest) {
            has_quest = true;
            break;
        }
    }
    if (!has_quest) {
        d.add(evaluate_cards(table_cards), 1.0);
        d.finalize();
        return d;
    }

    const DeckState& draw_pool = (undealt_pool.total() > 0) ? undealt_pool : fallback_discard_pool;
    int pool_total = draw_pool.total();
    if (pool_total <= 0) {
        d.add(evaluate_cards(table_cards), 1.0);
        d.finalize();
        return d;
    }

    std::vector<CardType> extended = table_cards;
    extended.push_back(CardType::C0);
    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        if (draw_pool.counts[i] <= 0) continue;
        double p = static_cast<double>(draw_pool.counts[i]) / static_cast<double>(pool_total);
        extended.back() = static_cast<CardType>(i);
        d.add(evaluate_cards(extended), p);
    }
    d.finalize();
    return d;
}

// Weighted subjective distribution over unknown own card (generalized for Level-0 and Level-1 beliefs)
inline TotalDist weighted_subjective_dist(
    const std::vector<CardType>& seen_cards,
    const DeckState& hidden_pool,
    const DeckState& fallback_discard_pool,
    const std::array<double, NUM_CARD_TYPES>& own_weights)
{
    TotalDist d;
    double wsum = 0.0;
    for (int i = 0; i < NUM_CARD_TYPES; ++i) wsum += own_weights[i];
    if (wsum <= 1e-15) {
        d.add(evaluate_cards(seen_cards), 1.0);
        d.finalize();
        return d;
    }

    bool seen_has_quest = false;
    for (CardType c : seen_cards) {
        if (c == CardType::CQuest) {
            seen_has_quest = true;
            break;
        }
    }

    std::vector<CardType> table = seen_cards;
    table.push_back(CardType::C0);

    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        if (own_weights[i] <= 1e-15) continue;
        double p_own = own_weights[i] / wsum;
        CardType own = static_cast<CardType>(i);
        table.back() = own;

        if (!seen_has_quest && own != CardType::CQuest) {
            d.add(evaluate_cards(table), p_own);
        } else {
            DeckState after_own = hidden_pool;
            after_own.counts[i] = std::max(0, after_own.counts[i] - 1);
            const DeckState& draw_pool = (after_own.total() > 0) ? after_own : fallback_discard_pool;
            int draw_total = draw_pool.total();
            if (draw_total <= 0) {
                d.add(evaluate_cards(table), p_own);
            } else {
                table.push_back(CardType::C0);
                for (int j = 0; j < NUM_CARD_TYPES; ++j) {
                    if (draw_pool.counts[j] <= 0) continue;
                    double p_draw = static_cast<double>(draw_pool.counts[j]) / static_cast<double>(draw_total);
                    table.back() = static_cast<CardType>(j);
                    d.add(evaluate_cards(table), p_own * p_draw);
                }
                table.pop_back();
            }
        }
    }
    d.finalize();
    return d;
}

inline TotalDist subjective_dist(
    const std::vector<CardType>& seen_cards,
    const DeckState& hidden_pool,
    const DeckState& fallback_discard_pool)
{
    std::array<double, NUM_CARD_TYPES> w{};
    int pool_total = hidden_pool.total();
    if (pool_total <= 0) {
        TotalDist d;
        d.add(evaluate_cards(seen_cards), 1.0);
        d.finalize();
        return d;
    }
    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        w[i] = static_cast<double>(hidden_pool.counts[i]) / static_cast<double>(pool_total);
    }
    return weighted_subjective_dist(seen_cards, hidden_pool, fallback_discard_pool, w);
}

// Normalized generative action probability P_m(action | subjective_dist, prev_bid)
inline double archetype_action_prob(
    int arch_idx,
    const TotalDist& p_dist,
    int prev_bid,
    bool is_coyote,
    int bid)
{
    const auto& ap = ARCHETYPES[arch_idx];
    if (prev_bid <= 0) {
        if (is_coyote || bid < 1) return 1e-6;
        double target = std::max(1.0, p_dist.expected() * ap.open_frac);
        double diff = static_cast<double>(bid) - target;
        double raw = std::exp(-0.5 * (diff * diff) / (ap.open_sigma * ap.open_sigma));
        double z = std::max(1.5, 2.5066 * ap.open_sigma * (0.5 + 0.5 * std::erf((target - 0.5) / (1.4142 * ap.open_sigma))));
        double p_model = std::clamp(raw / z, 0.0, 1.0);
        double p_safe = p_dist.prob_ge(bid);
        if (arch_idx == 5) p_model *= (0.65 + 0.35 * p_safe);
        else p_model *= (0.15 + 0.85 * p_safe);
        return (1.0 - ap.lapse) * p_model + ap.lapse * 0.04;
    }

    double f_over = p_dist.prob_lt(prev_bid);
    double q_call = sigmoid((f_over - ap.call_thresh) / ap.call_temp);
    if (is_coyote) {
        return (1.0 - ap.lapse) * q_call + ap.lapse * 0.25;
    }

    int delta = bid - prev_bid;
    if (delta <= 0) return 1e-6;
    if (arch_idx == ARCH_HONEST_JUMPER_IDX) {
        double p_safe_new = p_dist.prob_ge(bid);
        double g = 0.0;
        if (delta == 1) g = ap.p_plus1;
        else if (delta <= 3) g = (delta == 2 ? 0.14 : 0.10) * (0.12 + 0.88 * p_safe_new);
        else g = 0.14 * std::exp(-0.14 * (delta - 2)) * (0.03 + 0.97 * p_safe_new * p_safe_new);
        double p_raise = (1.0 - q_call) * g;
        return (1.0 - ap.lapse) * p_raise + ap.lapse * (0.05 * std::exp(-0.30 * (delta - 1)));
    }
    double g = 0.0;
    if (delta == 1) g = ap.p_plus1;
    else if (delta == 2) g = ap.p_plus2;
    else if (delta == 3) g = ap.p_plus3;
    else if (delta == 4) g = ap.p_plus4;
    else g = 0.02 * std::exp(-0.35 * (delta - 4));

    if (delta >= 2) {
        double p_safe_new = p_dist.prob_ge(bid);
        if (arch_idx == 5) g *= (0.65 + 0.35 * p_safe_new);
        else g *= (0.20 + 0.80 * p_safe_new);
    }

    double p_raise = (1.0 - q_call) * g;
    return (1.0 - ap.lapse) * p_raise + ap.lapse * (0.75 * std::exp(-0.5 * (delta - 1)) * 0.4);
}

// Fast approximate Level-0 raise likelihood used inside Level-1 opponent's mental model of another player q
inline double fast_l1_other_bid_likelihood(
    const std::vector<CardType>& q_seen_with_u,
    double hidden_card_mean,
    int prev_bid,
    int bid)
{
    bool has_x2 = false;
    for (CardType c : q_seen_with_u) {
        if (c == CardType::CX2) { has_x2 = true; break; }
    }
    double base = static_cast<double>(evaluate_cards(q_seen_with_u));
    double est_mean = base + (has_x2 ? 2.0 * hidden_card_mean : hidden_card_mean);
    double sigma = has_x2 ? 12.0 : 6.5;

    if (prev_bid <= 0) {
        double p_safe = sigmoid((est_mean - static_cast<double>(bid)) / sigma);
        double target = std::max(1.0, est_mean * 0.35);
        double open_like = std::exp(-0.5 * std::pow((bid - target) / 5.5, 2.0));
        return 0.08 + 0.92 * open_like * (0.25 + 0.75 * p_safe);
    }
    double f_over = sigmoid((static_cast<double>(prev_bid) - 0.5 - est_mean) / sigma);
    double q_not_call = 1.0 - sigmoid((f_over - 0.48) / 0.09);
    int delta = bid - prev_bid;
    double safety_new = (delta >= 2) ? (0.25 + 0.75 * sigmoid((est_mean - static_cast<double>(bid)) / sigma)) : 1.0;
    return 0.06 + 0.94 * q_not_call * safety_new;
}

// Exact recursive game-winning equity under equal future-round loss rates.
inline double life_equity(int my_lives, const std::vector<int>& opp_lives_vec) {
    if (my_lives <= 0) return 0.0;
    int c1 = 0, c2 = 0, c3 = 0;
    for (int l : opp_lives_vec) {
        if (l <= 0) continue;
        if (l == 1) c1++;
        else if (l == 2) c2++;
        else c3++;
    }
    if (c1 + c2 + c3 == 0) return 1.0;

    static std::unordered_map<uint32_t, double> memo;
    auto solve_eq = [&](auto&& self, int ml, int o1, int o2, int o3) -> double {
        if (ml <= 0) return 0.0;
        int n_opp = o1 + o2 + o3;
        if (n_opp == 0) return 1.0;
        int ml_c = std::min(ml, 5);
        uint32_t key = (static_cast<uint32_t>(ml_c) << 24)
                     | (static_cast<uint32_t>(o1) << 16)
                     | (static_cast<uint32_t>(o2) << 8)
                     | static_cast<uint32_t>(o3);
        auto it = memo.find(key);
        if (it != memo.end()) return it->second;

        double inv = 1.0 / static_cast<double>(1 + n_opp);
        double val = inv * self(self, ml - 1, o1, o2, o3);
        if (o1 > 0) val += inv * o1 * self(self, ml, o1 - 1, o2, o3);
        if (o2 > 0) val += inv * o2 * self(self, ml, o1 + 1, o2 - 1, o3);
        if (o3 > 0) val += inv * o3 * self(self, ml, o1, o2 + 1, o3 - 1);
        memo[key] = val;
        return val;
    };

    return solve_eq(solve_eq, my_lives, c1, c2, c3);
}

inline double approx_pool_mean(const DeckState& pool) {
    static constexpr double card_approx[NUM_CARD_TYPES] = {
        20.0, 15.0, 10.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -5.0, -10.0, 8.0, -6.0, 4.0
    };
    int tot = pool.total();
    if (tot <= 0) return 4.0;
    double s = 0.0;
    for (int i = 0; i < NUM_CARD_TYPES; ++i) s += pool.counts[i] * card_approx[i];
    return s / static_cast<double>(tot);
}

} // namespace detail

// Persistent cross-round opponent archetype tracker
class OpponentTracker {
public:
    std::array<double, NUM_ARCHETYPES> get_weights(int player_id) const {
        auto it = weights_.find(player_id);
        if (it != weights_.end()) return it->second;
        return default_prior();
    }

    void reset() {
        weights_.clear();
    }

    void swap_ids(int a, int b) {
        auto wa = get_weights(a);
        auto wb = get_weights(b);
        weights_[a] = wb;
        weights_[b] = wa;
    }

    void rotate_ids(int n, int shift) {
        if (n <= 1 || shift <= 0 || shift >= n) return;
        std::vector<std::array<double, NUM_ARCHETYPES>> tmp(n);
        for (int i = 0; i < n; ++i) tmp[i] = get_weights((i + shift) % n);
        for (int i = 0; i < n; ++i) weights_[i] = tmp[i];
    }

    void observe_round_end(
        const std::vector<int>& active_player_indices,
        const std::vector<CardType>& actual_table_cards,
        const DeckState& deck_before_round,
        const std::vector<BidEvent>& history)
    {
        const int n_active = static_cast<int>(active_player_indices.size());
        if (n_active < 2 || static_cast<int>(actual_table_cards.size()) != n_active) return;

        DeckState undealt = deck_before_round;
        for (CardType c : actual_table_cards) undealt.take(c);

        DeckState full_deck;
        DeckState discard_pool;
        for (int i = 0; i < NUM_CARD_TYPES; ++i) {
            discard_pool.counts[i] = std::max(0, full_deck.counts[i] - deck_before_round.counts[i]);
        }

        auto find_pos = [&](int pid) -> int {
            for (int i = 0; i < n_active; ++i) {
                if (active_player_indices[i] == pid) return i;
            }
            return -1;
        };

        std::vector<std::vector<CardType>> player_seen(n_active);
        std::vector<DeckState> player_pools(n_active);
        std::vector<detail::TotalDist> player_dists(n_active);
        std::vector<std::array<double, NUM_CARD_TYPES>> l1_weights(n_active);

        for (int p = 0; p < n_active; ++p) {
            player_seen[p].reserve(n_active - 1);
            for (int q = 0; q < n_active; ++q) {
                if (q != p) player_seen[p].push_back(actual_table_cards[q]);
            }
            DeckState p_pool = undealt;
            p_pool.counts[static_cast<int>(actual_table_cards[p])]++;
            player_pools[p] = p_pool;
            player_dists[p] = detail::subjective_dist(player_seen[p], p_pool, discard_pool);
            int ptot = p_pool.total();
            for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                l1_weights[p][u] = (ptot > 0) ? (static_cast<double>(p_pool.counts[u]) / ptot) : 0.0;
            }
        }

        double pool_mean = detail::approx_pool_mean(undealt);

        std::vector<std::array<double, NUM_ARCHETYPES>> like(n_active);
        std::vector<bool> acted(n_active, false);
        for (int p = 0; p < n_active; ++p) like[p].fill(1.0);

        int prev_bid = 0;
        for (const auto& ev : history) {
            int pos = find_pos(ev.player_idx);
            if (pos >= 0) {
                acted[pos] = true;
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    if (ARCHETYPES[m].is_level1) continue;
                    double pm = detail::archetype_action_prob(m, player_dists[pos], prev_bid, ev.is_coyote, ev.bid);
                    like[pos][m] *= std::max(pm, 1e-6);
                }
                detail::TotalDist l1_dist = detail::weighted_subjective_dist(
                    player_seen[pos], player_pools[pos], discard_pool, l1_weights[pos]);
                double pm_l1 = detail::archetype_action_prob(ARCH_LEVEL1_IDX, l1_dist, prev_bid, ev.is_coyote, ev.bid);
                like[pos][ARCH_LEVEL1_IDX] *= std::max(pm_l1, 1e-6);

                if (!ev.is_coyote) {
                    for (int other = 0; other < n_active; ++other) {
                        if (other == pos) continue;
                        std::vector<CardType> q_seen;
                        q_seen.reserve(n_active - 1);
                        for (int r = 0; r < n_active; ++r) {
                            if (r == pos || r == other) continue;
                            q_seen.push_back(actual_table_cards[r]);
                        }
                        q_seen.push_back(CardType::C0);
                        double wsum = 0.0;
                        for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                            if (l1_weights[other][u] <= 1e-12) continue;
                            q_seen.back() = static_cast<CardType>(u);
                            double lk = detail::fast_l1_other_bid_likelihood(q_seen, pool_mean, prev_bid, ev.bid);
                            l1_weights[other][u] *= lk;
                            wsum += l1_weights[other][u];
                        }
                        if (wsum > 1e-15) {
                            for (int u = 0; u < NUM_CARD_TYPES; ++u) l1_weights[other][u] /= wsum;
                        }
                    }
                }
            }
            if (!ev.is_coyote) prev_bid = ev.bid;
        }

        auto prior = default_prior();
        for (int p = 0; p < n_active; ++p) {
            if (!acted[p]) continue;
            int pid = active_player_indices[p];
            auto cur = get_weights(pid);
            double sum = 0.0;
            for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                cur[m] *= like[p][m];
                sum += cur[m];
            }
            if (sum > 1e-18) {
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    cur[m] = 0.94 * (cur[m] / sum) + 0.06 * prior[m];
                }
                weights_[pid] = cur;
            }
        }
    }

private:
    std::unordered_map<int, std::array<double, NUM_ARCHETYPES>> weights_;

    static std::array<double, NUM_ARCHETYPES> default_prior() {
        std::array<double, NUM_ARCHETYPES> p{};
        double s = 0.0;
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            p[m] = ARCHETYPES[m].prior_weight;
            s += p[m];
        }
        for (int m = 0; m < NUM_ARCHETYPES; ++m) p[m] /= s;
        return p;
    }
};

// Coyote AI v4:
// - Fast-Forward Hot-Potato Parity Leaf Evaluator (exact kill-zone parity + smooth decay, eliminates v3 leaf bias)
// - Level-1 Bayesian Opponent Modeling (models opponents who update their own card belief from bids & AI's proposed bid)
// - 8-Archetype Normalized Generative Model (adds Minimal-Opener Strategic & Level-1 Bayesian Sharp)
// - Deeper Information-Set-Correct Recursive Search (depth 8 in 2P, 5 in 3P/4P) with cached O(1) leaf lookups
// - Exact life-equity utility & O(1) dense CDF queries across full 10-player range
inline AIAnalysis analyze_and_decide(
    const std::vector<int>& active_player_indices,
    int ai_active_pos,
    const std::vector<std::optional<CardType>>& visible_cards_by_active_pos,
    const DeckState& deck_after_visible,
    const std::vector<BidEvent>& history,
    int current_bid,
    AIStyle style = AIStyle::Balanced,
    const std::vector<int>& active_lives = {},
    const OpponentTracker* tracker = nullptr)
{
    AIAnalysis out;
    const int n_active = static_cast<int>(active_player_indices.size());
    if (n_active < 2 || ai_active_pos < 0 || ai_active_pos >= n_active) {
        return out;
    }

    DeckState full_deck;
    DeckState discard_pool;
    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        discard_pool.counts[i] = full_deck.counts[i] - deck_after_visible.counts[i];
    }
    for (int pos = 0; pos < n_active; ++pos) {
        if (pos == ai_active_pos) continue;
        if (visible_cards_by_active_pos[pos].has_value()) {
            int idx = static_cast<int>(*visible_cards_by_active_pos[pos]);
            discard_pool.counts[idx] = std::max(0, discard_pool.counts[idx] - 1);
        }
    }
    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        discard_pool.counts[i] = std::max(0, discard_pool.counts[i]);
    }

    DeckState ai_hidden_pool = deck_after_visible;
    if (ai_hidden_pool.total() <= 0) {
        ai_hidden_pool.reset();
        for (int pos = 0; pos < n_active; ++pos) {
            if (pos == ai_active_pos) continue;
            if (visible_cards_by_active_pos[pos].has_value()) {
                ai_hidden_pool.take(*visible_cards_by_active_pos[pos]);
            }
        }
    }

    std::vector<CardType> other_cards;
    other_cards.reserve(n_active - 1);
    int extra_unknown_cards = 0;
    for (int pos = 0; pos < n_active; ++pos) {
        if (pos == ai_active_pos) continue;
        if (visible_cards_by_active_pos[pos].has_value()) {
            other_cards.push_back(*visible_cards_by_active_pos[pos]);
        } else {
            extra_unknown_cards++;
        }
    }

    // 1. Precompute exact prior & Level-0 subjective TotalDist for every opponent p and AI card hypothesis c
    std::array<double, NUM_CARD_TYPES> prior{};
    double pool_total = static_cast<double>(ai_hidden_pool.total());
    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
        prior[c] = (pool_total > 0.0) ? (static_cast<double>(ai_hidden_pool.counts[c]) / pool_total) : 0.0;
    }

    std::vector<std::array<detail::TotalDist, NUM_CARD_TYPES>> opp_dists(n_active);
    std::vector<std::array<detail::TotalDist, NUM_CARD_TYPES>> opp_l1_dists(n_active);
    std::vector<std::array<std::array<double, NUM_CARD_TYPES>, NUM_CARD_TYPES>> opp_l1_weights(n_active);
    std::vector<bool> opp_has_dist(n_active, false);

    std::vector<std::vector<CardType>> opp_seen_base(n_active);
    for (int p = 0; p < n_active; ++p) {
        if (p == ai_active_pos || !visible_cards_by_active_pos[p].has_value()) continue;
        opp_has_dist[p] = true;
        CardType p_actual = *visible_cards_by_active_pos[p];
        opp_seen_base[p].reserve(n_active - 1);
        for (int q = 0; q < n_active; ++q) {
            if (q == p || q == ai_active_pos) continue;
            if (visible_cards_by_active_pos[q].has_value()) {
                opp_seen_base[p].push_back(*visible_cards_by_active_pos[q]);
            }
        }
        std::vector<CardType> p_seen = opp_seen_base[p];
        p_seen.push_back(CardType::C0);

        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (prior[c] <= 0.0) continue;
            p_seen.back() = static_cast<CardType>(c);
            DeckState p_pool = ai_hidden_pool;
            p_pool.counts[c] = std::max(0, p_pool.counts[c] - 1);
            p_pool.counts[static_cast<int>(p_actual)]++;
            opp_dists[p][c] = detail::subjective_dist(p_seen, p_pool, discard_pool);
            opp_l1_dists[p][c] = opp_dists[p][c];
            int ptot = p_pool.total();
            for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                opp_l1_weights[p][c][u] = (ptot > 0) ? (static_cast<double>(p_pool.counts[u]) / ptot) : 0.0;
            }
        }
    }

    // 2. Normalized Multi-Archetype Bayesian Inference (Level-0 + Level-1 Bayesian)
    auto find_active_pos = [&](int pid) -> int {
        for (int i = 0; i < n_active; ++i) {
            if (active_player_indices[i] == pid) return i;
        }
        return -1;
    };

    OpponentTracker default_tracker;
    const OpponentTracker& trk = tracker ? *tracker : default_tracker;
    std::vector<std::array<double, NUM_ARCHETYPES>> arch_rho(n_active);
    for (int p = 0; p < n_active; ++p) {
        arch_rho[p] = trk.get_weights(active_player_indices[p]);
    }

    std::vector<std::array<std::array<double, NUM_CARD_TYPES>, NUM_ARCHETYPES>> opp_like(n_active);
    for (int p = 0; p < n_active; ++p) {
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            opp_like[p][m].fill(1.0);
        }
    }

    double pool_mean = detail::approx_pool_mean(ai_hidden_pool);
    std::vector<bool> opp_l1_dirty(n_active, false);
    std::vector<int> opp_act_count(n_active, 0);

    int prev_bid = 0;
    for (const auto& ev : history) {
        if (ev.is_coyote) break;
        int p_pos = find_active_pos(ev.player_idx);
        if (p_pos >= 0 && p_pos != ai_active_pos && opp_has_dist[p_pos]) {
            opp_act_count[p_pos]++;
            if (opp_l1_dirty[p_pos]) {
                CardType p_actual = *visible_cards_by_active_pos[p_pos];
                std::vector<CardType> p_seen = opp_seen_base[p_pos];
                p_seen.push_back(CardType::C0);
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    if (prior[c] <= 0.0) continue;
                    p_seen.back() = static_cast<CardType>(c);
                    DeckState p_pool = ai_hidden_pool;
                    p_pool.counts[c] = std::max(0, p_pool.counts[c] - 1);
                    p_pool.counts[static_cast<int>(p_actual)]++;
                    opp_l1_dists[p_pos][c] = detail::weighted_subjective_dist(
                        p_seen, p_pool, discard_pool, opp_l1_weights[p_pos][c]);
                }
                opp_l1_dirty[p_pos] = false;
            }

            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (prior[c] <= 0.0) continue;
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    const auto& d = ARCHETYPES[m].is_level1 ? opp_l1_dists[p_pos][c] : opp_dists[p_pos][c];
                    double pm = detail::archetype_action_prob(m, d, prev_bid, false, ev.bid);
                    opp_like[p_pos][m][c] *= std::max(pm, 1e-6);
                }
            }
        }

        if (p_pos >= 0) {
            for (int other = 0; other < n_active; ++other) {
                if (other == ai_active_pos || other == p_pos || !opp_has_dist[other]) continue;
                if (p_pos == ai_active_pos) {
                    std::vector<CardType> ai_seen = opp_seen_base[other];
                    ai_seen.push_back(CardType::C0);
                    std::array<double, NUM_CARD_TYPES> lk_u{};
                    for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                        ai_seen.back() = static_cast<CardType>(u);
                        lk_u[u] = detail::fast_l1_other_bid_likelihood(ai_seen, pool_mean, prev_bid, ev.bid);
                    }
                    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                        if (prior[c] <= 0.0) continue;
                        double ws = 0.0;
                        for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                            opp_l1_weights[other][c][u] *= lk_u[u];
                            ws += opp_l1_weights[other][c][u];
                        }
                        if (ws > 1e-15) {
                            for (int u = 0; u < NUM_CARD_TYPES; ++u) opp_l1_weights[other][c][u] /= ws;
                        }
                    }
                } else {
                    std::vector<CardType> q_seen;
                    q_seen.reserve(n_active - 1);
                    for (int r = 0; r < n_active; ++r) {
                        if (r == p_pos || r == other || r == ai_active_pos) continue;
                        if (visible_cards_by_active_pos[r].has_value()) {
                            q_seen.push_back(*visible_cards_by_active_pos[r]);
                        }
                    }
                    q_seen.push_back(CardType::C0);
                    q_seen.push_back(CardType::C0);
                    const size_t c_idx = q_seen.size() - 2;
                    const size_t u_idx = q_seen.size() - 1;
                    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                        if (prior[c] <= 0.0) continue;
                        q_seen[c_idx] = static_cast<CardType>(c);
                        double ws = 0.0;
                        for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                            if (opp_l1_weights[other][c][u] <= 1e-12) continue;
                            q_seen[u_idx] = static_cast<CardType>(u);
                            double lk = detail::fast_l1_other_bid_likelihood(q_seen, pool_mean, prev_bid, ev.bid);
                            opp_l1_weights[other][c][u] *= lk;
                            ws += opp_l1_weights[other][c][u];
                        }
                        if (ws > 1e-15) {
                            for (int u = 0; u < NUM_CARD_TYPES; ++u) opp_l1_weights[other][c][u] /= ws;
                        }
                    }
                }
                opp_l1_dirty[other] = true;
            }
        }
        prev_bid = ev.bid;
    }

    for (int p = 0; p < n_active; ++p) {
        if (!opp_l1_dirty[p] || !opp_has_dist[p]) continue;
        CardType p_actual = *visible_cards_by_active_pos[p];
        std::vector<CardType> p_seen = opp_seen_base[p];
        p_seen.push_back(CardType::C0);
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (prior[c] <= 0.0) continue;
            p_seen.back() = static_cast<CardType>(c);
            DeckState p_pool = ai_hidden_pool;
            p_pool.counts[c] = std::max(0, p_pool.counts[c] - 1);
            p_pool.counts[static_cast<int>(p_actual)]++;
            opp_l1_dists[p][c] = detail::weighted_subjective_dist(
                p_seen, p_pool, discard_pool, opp_l1_weights[p][c]);
        }
        opp_l1_dirty[p] = false;
    }

    bool visible_x2 = false;
    for (CardType ct : other_cards) {
        if (ct == CardType::CX2) { visible_x2 = true; break; }
    }
    std::array<double, NUM_CARD_TYPES> posterior{};
    double sum_post = 0.0;
    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
        if (prior[c] <= 0.0) continue;
        double w = prior[c];
        for (int p = 0; p < n_active; ++p) {
            if (p == ai_active_pos || !opp_has_dist[p]) continue;
            double mix = 0.0;
            for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                mix += arch_rho[p][m] * opp_like[p][m][c];
            }
            double like_term = std::max(mix, 1e-9);
            double exp_t = 1.0;
            if (opp_act_count[p] >= 2) {
                double k_ex = static_cast<double>(opp_act_count[p] - 1);
                if (n_active >= 3) {
                    exp_t = std::max(0.50, 1.0 / (1.0 + 0.30 * k_ex));
                } else {
                    exp_t = std::max(0.76, 1.0 / (1.0 + 0.10 * k_ex));
                }
            }
            if (visible_x2) exp_t *= 0.80;
            if (exp_t < 0.999) like_term = std::pow(like_term, exp_t);
            w *= like_term;
        }
        posterior[c] = w;
        sum_post += w;
    }
    if (sum_post > 1e-18) {
        for (int c = 0; c < NUM_CARD_TYPES; ++c) posterior[c] /= sum_post;
    } else {
        posterior = prior;
    }
    out.self_card_posterior = posterior;

    std::vector<std::array<double, NUM_ARCHETYPES>> opp_arch_post = arch_rho;
    for (int p = 0; p < n_active; ++p) {
        if (p == ai_active_pos || !opp_has_dist[p]) continue;
        double s = 0.0;
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            double lm = 0.0;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) lm += posterior[c] * opp_like[p][m][c];
            opp_arch_post[p][m] = arch_rho[p][m] * lm;
            s += opp_arch_post[p][m];
        }
        if (s > 1e-18) {
            for (int m = 0; m < NUM_ARCHETYPES; ++m) opp_arch_post[p][m] /= s;
        }
    }

    // 3. Exact conditional TotalDist for each AI card hypothesis & combined posterior TotalDist
    std::array<detail::TotalDist, NUM_CARD_TYPES> hyp_dists;
    detail::TotalDist combined_dist;
    std::vector<CardType> table_with_ai = other_cards;
    table_with_ai.push_back(CardType::C0);

    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
        if (posterior[c] <= 1e-12) continue;
        table_with_ai.back() = static_cast<CardType>(c);
        DeckState undealt = ai_hidden_pool;
        undealt.counts[c] = std::max(0, undealt.counts[c] - 1);
        if (extra_unknown_cards == 0) {
            hyp_dists[c] = detail::dist_given_all_table_cards(table_with_ai, undealt, discard_pool);
        } else {
            hyp_dists[c] = detail::subjective_dist(table_with_ai, undealt, discard_pool);
        }
        if (!hyp_dists[c].pts_overflow) {
            for (int k = 0; k < hyp_dists[c].pts_count; ++k) {
                combined_dist.add(hyp_dists[c].pts[k].first, posterior[c] * hyp_dists[c].pts[k].second);
            }
        } else {
            for (int t = hyp_dists[c].min_t; t <= hyp_dists[c].max_t; ++t) {
                double p = hyp_dists[c].prob[t - detail::DIST_MIN];
                if (p > 0.0) combined_dist.add(t, posterior[c] * p);
            }
        }
    }
    combined_dist.finalize();

    out.expected_total = combined_dist.expected();
    for (int t = combined_dist.min_t; t <= combined_dist.max_t; ++t) {
        double p = combined_dist.prob[t - detail::DIST_MIN];
        if (p > 1e-5) out.total_distribution.push_back({ t, p });
    }

    // 4. Exact Life-Equity Utilities U_loss[loser_pos] = AI's game-winning equity if `loser_pos` loses 1 life
    std::vector<int> lives(n_active, 3);
    if (static_cast<int>(active_lives.size()) == n_active) {
        lives = active_lives;
    }
    std::vector<double> equity_if_loses(n_active, 0.0);
    double avg_loss_equity = 0.0;
    for (int loser = 0; loser < n_active; ++loser) {
        int my_l = lives[ai_active_pos] - (loser == ai_active_pos ? 1 : 0);
        std::vector<int> opp_l;
        opp_l.reserve(n_active - 1);
        for (int p = 0; p < n_active; ++p) {
            if (p == ai_active_pos) continue;
            opp_l.push_back(lives[p] - (loser == p ? 1 : 0));
        }
        equity_if_loses[loser] = detail::life_equity(my_l, opp_l);
        avg_loss_equity += equity_if_loses[loser];
    }
    avg_loss_equity /= static_cast<double>(n_active);

    double style_call_shift = 0.0;
    double style_coyote_bias = 0.0;
    if (style == AIStyle::Conservative) {
        style_call_shift = -0.04;
        style_coyote_bias = 0.008;
    } else if (style == AIStyle::Aggressive) {
        style_call_shift = +0.05;
        style_coyote_bias = -0.008;
    }

    auto opp_policy_prob_with_l1 = [&](int p, int c, int prev_b, bool is_coy, int bid,
                                       const detail::TotalDist* override_l1_dist) -> double {
        const detail::TotalDist& d0 = opp_has_dist[p] ? opp_dists[p][c] : hyp_dists[c];
        const detail::TotalDist& d1 = override_l1_dist ? *override_l1_dist
                                    : (opp_has_dist[p] ? opp_l1_dists[p][c] : hyp_dists[c]);
        double prob = 0.0;
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            double w_m = opp_arch_post[p][m];
            if (w_m <= 1e-6) continue;
            const detail::TotalDist& dm = ARCHETYPES[m].is_level1 ? d1 : d0;
            double pm = detail::archetype_action_prob(m, dm, prev_b, is_coy, bid);
            if (style_call_shift != 0.0 && prev_b > 0) {
                if (is_coy) pm = std::clamp(pm * (1.0 - style_call_shift * 2.0), 1e-6, 1.0);
                else pm = std::clamp(pm * (1.0 + style_call_shift * 2.0), 1e-6, 1.0);
            }
            prob += w_m * pm;
        }
        return prob;
    };

    auto opp_policy_prob = [&](int p, int c, int prev_b, bool is_coy, int bid) -> double {
        return opp_policy_prob_with_l1(p, c, prev_b, is_coy, bid, nullptr);
    };

    // Fast per-(actor, bid) cache of normalized [p_coy, p_r1, p_r2, p_r3] for each card c
    // Defined BEFORE leaf_equity so leaf nodes also get O(1) cached action probabilities!
    using CardActProbs = std::array<std::array<double, 4>, NUM_CARD_TYPES>;
    std::unordered_map<int, CardActProbs> opp_prob_cache;
    opp_prob_cache.reserve(512);
    auto get_opp_norm_probs = [&](int actor, int bid) -> const CardActProbs& {
        int key = (actor << 10) | (bid & 0x3FF);
        auto it = opp_prob_cache.find(key);
        if (it != opp_prob_cache.end()) return it->second;
        CardActProbs arr{};
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (posterior[c] <= 1e-12) continue;
            double p_coy = opp_policy_prob(actor, c, bid, true, 0);
            double p_r1 = opp_policy_prob(actor, c, bid, false, bid + 1);
            double p_r2 = opp_policy_prob(actor, c, bid, false, bid + 2);
            double p_r3 = opp_policy_prob(actor, c, bid, false, bid + 3);
            double z = p_coy + p_r1 + p_r2 + p_r3;
            if (z <= 1e-12) {
                arr[c] = { 1.0, 0.0, 0.0, 0.0 };
            } else {
                double inv = 1.0 / z;
                arr[c] = { p_coy * inv, p_r1 * inv, p_r2 * inv, p_r3 * inv };
            }
        }
        return opp_prob_cache.emplace(key, arr).first->second;
    };

    // 5. Information-Set-Correct Recursive Search with Fast-Forward Hot-Potato Parity Leaf Evaluator
    using Weights = std::array<double, NUM_CARD_TYPES>;

    auto challenge_equity = [&](int challenger, int bidder, int bid, const Weights& w) -> double {
        double eq_bidder_loses = equity_if_loses[bidder];
        double eq_chal_loses = equity_if_loses[challenger];
        double val = 0.0;
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (w[c] <= 1e-12) continue;
            double f_over = hyp_dists[c].prob_lt(bid);
            val += w[c] * (f_over * eq_bidder_loses + (1.0 - f_over) * eq_chal_loses);
        }
        return val;
    };

    const double parity_decay = (n_active == 2) ? 0.18 : 0.25;
    // Precompute decay table exp(-parity_decay * d) for d = 0..63
    std::array<double, 64> decay_lut{};
    for (int d = 0; d < 64; ++d) decay_lut[d] = std::exp(-parity_decay * static_cast<double>(d));

    auto hot_potato_continue_eq = [&](int turn_player, int bid, int c) -> double {
        double acc = 0.0;
        double eq_turn_loses = equity_if_loses[turn_player];
        const auto& hd = hyp_dists[c];
        if (!hd.pts_overflow) {
            for (int k = 0; k < hd.pts_count; ++k) {
                int t = hd.pts[k].first;
                double pt = hd.pts[k].second;
                if (t <= bid) {
                    acc += pt * eq_turn_loses;
                } else {
                    int d = t - bid;
                    int victim = (turn_player + d) % n_active;
                    double dec = (d < 64) ? decay_lut[d] : 0.0;
                    acc += pt * (dec * equity_if_loses[victim] + (1.0 - dec) * avg_loss_equity);
                }
            }
        } else {
            for (int t = hd.min_t; t <= hd.max_t; ++t) {
                double pt = hd.prob[t - detail::DIST_MIN];
                if (pt <= 1e-12) continue;
                if (t <= bid) {
                    acc += pt * eq_turn_loses;
                } else {
                    int d = t - bid;
                    int victim = (turn_player + d) % n_active;
                    double dec = (d < 64) ? decay_lut[d] : 0.0;
                    acc += pt * (dec * equity_if_loses[victim] + (1.0 - dec) * avg_loss_equity);
                }
            }
        }
        return acc;
    };

    auto leaf_equity = [&](int actor, int prev_bidder, int bid, const Weights& w) -> double {
        double wsum = 0.0;
        for (double x : w) wsum += x;
        if (wsum <= 1e-12) return 0.0;

        double eq_coy = challenge_equity(actor, prev_bidder, bid, w);
        if (actor == ai_active_pos) {
            int next_p = (actor + 1) % n_active;
            double best = eq_coy;
            for (int step = 1; step <= 2; ++step) {
                int b_new = bid + step;
                if (b_new > detail::DIST_MAX) break;
                const auto& cached = get_opp_norm_probs(next_p, b_new);
                double eq_raise = 0.0;
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    if (w[c] <= 1e-12) continue;
                    double p_call = cached[c][0];
                    double f_over = hyp_dists[c].prob_lt(b_new);
                    double if_called = f_over * equity_if_loses[ai_active_pos] + (1.0 - f_over) * equity_if_loses[next_p];
                    double if_cont = hot_potato_continue_eq(next_p, b_new, c);
                    eq_raise += w[c] * (p_call * if_called + (1.0 - p_call) * if_cont);
                }
                if (eq_raise > best) best = eq_raise;
            }
            return best;
        } else {
            const auto& cached = get_opp_norm_probs(actor, bid);
            double eq_total = 0.0;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (w[c] <= 1e-12) continue;
                double p_call = cached[c][0];
                double f_over = hyp_dists[c].prob_lt(bid);
                double if_called = f_over * equity_if_loses[prev_bidder] + (1.0 - f_over) * equity_if_loses[actor];
                double if_cont = hot_potato_continue_eq(actor, bid, c);
                eq_total += w[c] * (p_call * if_called + (1.0 - p_call) * if_cont);
            }
            return eq_total;
        }
    };

    int max_depth = (n_active == 2) ? 7 : (n_active == 3 ? 5 : std::min(n_active + 1, 5));
    int node_budget = 650;

    auto solve_rec = [&](auto&& self, int actor, int prev_bidder, int bid, const Weights& w, int depth) -> double {
        double wsum = 0.0;
        for (double x : w) wsum += x;
        if (wsum <= 1e-6) return 0.0;
        if (depth <= 0 || node_budget <= 0) {
            return leaf_equity(actor, prev_bidder, bid, w);
        }
        node_budget--;

        if (actor == ai_active_pos) {
            double best = challenge_equity(actor, prev_bidder, bid, w);
            int next_p = (actor + 1) % n_active;
            int max_d = (n_active == 2 && depth >= 4) ? 3 : ((depth >= 2) ? 2 : 1);
            for (int d = 1; d <= max_d; ++d) {
                if (bid + d > detail::DIST_MAX) break;
                double val = self(self, next_p, actor, bid + d, w, depth - 1);
                if (val > best) best = val;
            }
            return best;
        } else {
            double total_eq = 0.0;
            Weights child_coy{};
            Weights child_r1{};
            Weights child_r2{};
            Weights child_r3{};
            double sum_r1 = 0.0, sum_r2 = 0.0, sum_r3 = 0.0;

            const auto& cached = get_opp_norm_probs(actor, bid);
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (w[c] <= 1e-12) continue;
                child_coy[c] = w[c] * cached[c][0];
                child_r1[c]  = w[c] * cached[c][1];
                child_r2[c]  = w[c] * cached[c][2];
                child_r3[c]  = w[c] * cached[c][3];
                sum_r1 += child_r1[c];
                sum_r2 += child_r2[c];
                sum_r3 += child_r3[c];
            }

            total_eq += challenge_equity(actor, prev_bidder, bid, child_coy);
            int next_p = (actor + 1) % n_active;
            if (sum_r1 > 1e-6 && bid + 1 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 1, child_r1, depth - 1);
            }
            if (sum_r2 > 5e-4 && depth >= 2 && bid + 2 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 2, child_r2, depth - 1);
            } else if (sum_r2 > 1e-6 && bid + 2 <= detail::DIST_MAX) {
                total_eq += leaf_equity(next_p, actor, bid + 2, child_r2);
            }
            if (sum_r3 > 1e-3 && depth >= 3 && bid + 3 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 3, child_r3, depth - 1);
            } else if (sum_r3 > 1e-6 && bid + 3 <= detail::DIST_MAX) {
                total_eq += leaf_equity(next_p, actor, bid + 3, child_r3);
            }
            return total_eq;
        }
    };

    // 6. Root Decision Evaluation (Coyote + candidate raises, with fast post-bid Level-1 signaling for next_pos)
    int prev_bidder_pos = (ai_active_pos - 1 + n_active) % n_active;
    if (!history.empty()) {
        int found = find_active_pos(history.back().player_idx);
        if (found >= 0) prev_bidder_pos = found;
    }
    int next_pos = (ai_active_pos + 1) % n_active;

    std::vector<BidCandidate> candidates;

    if (current_bid >= 1) {
        double p_coyote_win = combined_dist.prob_lt(current_bid);
        out.coyote_win_prob = p_coyote_win;
        double eq = challenge_equity(ai_active_pos, prev_bidder_pos, current_bid, posterior);
        BidCandidate cand;
        cand.is_coyote = true;
        cand.bid = current_bid;
        cand.safe_prob = p_coyote_win;
        cand.survival_prob = p_coyote_win;
        cand.next_call_prob = 1.0;
        cand.score = eq + style_coyote_bias;
        candidates.push_back(cand);
    }

    int min_bid = std::max(1, current_bid + 1);
    int max_bid = std::min(detail::DIST_MAX, std::max(min_bid + 12, combined_dist.max_t + 2));

    std::vector<int> bid_list;
    int dense_hi = std::min(max_bid, min_bid + 8);
    for (int b = min_bid; b <= dense_hi; ++b) {
        bid_list.push_back(b);
    }
    int sparse_hi = (current_bid == 0)
        ? max_bid
        : std::min(max_bid, std::max(dense_hi, static_cast<int>(combined_dist.expected()) + 6));
    if (sparse_hi > dense_hi) {
        int step = std::max(2, (sparse_hi - dense_hi) / 8);
        for (int b = dense_hi + step; b <= sparse_hi; b += step) {
            bid_list.push_back(b);
        }
    }

    // Fast precomputed table of table values for next_pos Level-1 root signaling (zero re-evaluation inside b loop!)
    bool use_root_l1_signal = (n_active >= 3) && opp_has_dist[next_pos] && (opp_arch_post[next_pos][ARCH_LEVEL1_IDX] > 0.04);
    std::vector<CardType> next_ai_seen_buf;
    std::array<std::array<int, NUM_CARD_TYPES>, NUM_CARD_TYPES> next_cu_val{};
    bool next_base_has_quest = false;
    if (use_root_l1_signal) {
        for (CardType ct : opp_seen_base[next_pos]) {
            if (ct == CardType::CQuest) next_base_has_quest = true;
        }
        next_ai_seen_buf = opp_seen_base[next_pos];
        next_ai_seen_buf.push_back(CardType::C0);

        std::vector<CardType> tbl = opp_seen_base[next_pos];
        tbl.push_back(CardType::C0); // c
        tbl.push_back(CardType::C0); // u
        const size_t ci = tbl.size() - 2;
        const size_t ui = tbl.size() - 1;
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (posterior[c] <= 1e-12) continue;
            tbl[ci] = static_cast<CardType>(c);
            for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                tbl[ui] = static_cast<CardType>(u);
                int val = evaluate_cards(tbl);
                // If '?' is present, approximate with +pool_mean for fast O(1) root signaling
                if (next_base_has_quest || c == static_cast<int>(CardType::CQuest) || u == static_cast<int>(CardType::CQuest)) {
                    val = static_cast<int>(std::lround(val + pool_mean));
                }
                next_cu_val[c][u] = val;
            }
        }
    }

    for (int b : bid_list) {
        node_budget = 650;
        double eq = 0.0;
        double next_call_p = 0.0;
        double surv_est = 0.0;

        if (use_root_l1_signal) {
            std::array<double, NUM_CARD_TYPES> lk_u{};
            for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                next_ai_seen_buf.back() = static_cast<CardType>(u);
                lk_u[u] = detail::fast_l1_other_bid_likelihood(next_ai_seen_buf, pool_mean, current_bid, b);
            }

            Weights child_coy{}, child_r1{}, child_r2{}, child_r3{};
            double sum_r1 = 0.0, sum_r2 = 0.0, sum_r3 = 0.0;

            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (posterior[c] <= 1e-12) continue;
                // Compute next_pos's Level-1 P(T < b) and P(T >= b+k) directly from next_cu_val[c][u] in O(14)!
                double ws = 0.0;
                double p_lt_b = 0.0;
                double p_ge_b2 = 0.0;
                double p_ge_b3 = 0.0;
                for (int u = 0; u < NUM_CARD_TYPES; ++u) {
                    double wu = opp_l1_weights[next_pos][c][u] * lk_u[u];
                    if (wu <= 1e-15) continue;
                    ws += wu;
                    int tv = next_cu_val[c][u];
                    if (tv < b) p_lt_b += wu;
                    if (tv >= b + 2) p_ge_b2 += wu;
                    if (tv >= b + 3) p_ge_b3 += wu;
                }
                double f_over_l1 = (ws > 1e-15) ? (p_lt_b / ws) : opp_l1_dists[next_pos][c].prob_lt(b);
                double safe_b2_l1 = (ws > 1e-15) ? (p_ge_b2 / ws) : opp_l1_dists[next_pos][c].prob_ge(b + 2);
                double safe_b3_l1 = (ws > 1e-15) ? (p_ge_b3 / ws) : opp_l1_dists[next_pos][c].prob_ge(b + 3);

                // Compute mixture probs: Level-0 archetypes from opp_dists, Level-1 archetype from f_over_l1
                double pc = 0.0, p_r1 = 0.0, p_r2 = 0.0, p_r3 = 0.0;
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    double w_m = opp_arch_post[next_pos][m];
                    if (w_m <= 1e-6) continue;
                    double mc = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
                    if (!ARCHETYPES[m].is_level1) {
                        const auto& d0 = opp_dists[next_pos][c];
                        mc = detail::archetype_action_prob(m, d0, b, true, 0);
                        m1 = detail::archetype_action_prob(m, d0, b, false, b + 1);
                        m2 = detail::archetype_action_prob(m, d0, b, false, b + 2);
                        m3 = detail::archetype_action_prob(m, d0, b, false, b + 3);
                    } else {
                        const auto& ap = ARCHETYPES[m];
                        double qc = detail::sigmoid((f_over_l1 - ap.call_thresh) / ap.call_temp);
                        mc = (1.0 - ap.lapse) * qc + ap.lapse * 0.25;
                        m1 = (1.0 - ap.lapse) * (1.0 - qc) * ap.p_plus1 + ap.lapse * 0.30;
                        m2 = (1.0 - ap.lapse) * (1.0 - qc) * ap.p_plus2 * (0.20 + 0.80 * safe_b2_l1) + ap.lapse * 0.18;
                        m3 = (1.0 - ap.lapse) * (1.0 - qc) * ap.p_plus3 * (0.20 + 0.80 * safe_b3_l1) + ap.lapse * 0.11;
                    }
                    if (style_call_shift != 0.0) {
                        mc = std::clamp(mc * (1.0 - style_call_shift * 2.0), 1e-6, 1.0);
                        m1 = std::clamp(m1 * (1.0 + style_call_shift * 2.0), 1e-6, 1.0);
                        m2 = std::clamp(m2 * (1.0 + style_call_shift * 2.0), 1e-6, 1.0);
                        m3 = std::clamp(m3 * (1.0 + style_call_shift * 2.0), 1e-6, 1.0);
                    }
                    pc += w_m * mc;
                    p_r1 += w_m * m1;
                    p_r2 += w_m * m2;
                    p_r3 += w_m * m3;
                }

                double z = pc + p_r1 + p_r2 + p_r3;
                double inv = (z > 1e-12) ? (1.0 / z) : 0.0;
                double q_coy = (z > 1e-12) ? (pc * inv) : 1.0;
                double q_r1  = p_r1 * inv;
                double q_r2  = p_r2 * inv;
                double q_r3  = p_r3 * inv;

                child_coy[c] = posterior[c] * q_coy;
                child_r1[c]  = posterior[c] * q_r1;
                child_r2[c]  = posterior[c] * q_r2;
                child_r3[c]  = posterior[c] * q_r3;
                sum_r1 += child_r1[c];
                sum_r2 += child_r2[c];
                sum_r3 += child_r3[c];

                next_call_p += posterior[c] * q_coy;
                double p_ge_b = hyp_dists[c].prob_ge(b);
                surv_est += posterior[c] * (q_coy * p_ge_b + (1.0 - q_coy) * 0.85);
            }

            eq += challenge_equity(next_pos, ai_active_pos, b, child_coy);
            int next2_p = (next_pos + 1) % n_active;
            if (sum_r1 > 1e-6 && b + 1 <= detail::DIST_MAX) {
                eq += solve_rec(solve_rec, next2_p, next_pos, b + 1, child_r1, max_depth - 1);
            }
            if (sum_r2 > 5e-4 && max_depth >= 2 && b + 2 <= detail::DIST_MAX) {
                eq += solve_rec(solve_rec, next2_p, next_pos, b + 2, child_r2, max_depth - 1);
            } else if (sum_r2 > 1e-6 && b + 2 <= detail::DIST_MAX) {
                eq += leaf_equity(next2_p, next_pos, b + 2, child_r2);
            }
            if (sum_r3 > 1e-3 && max_depth >= 3 && b + 3 <= detail::DIST_MAX) {
                eq += solve_rec(solve_rec, next2_p, next_pos, b + 3, child_r3, max_depth - 1);
            } else if (sum_r3 > 1e-6 && b + 3 <= detail::DIST_MAX) {
                eq += leaf_equity(next2_p, next_pos, b + 3, child_r3);
            }
        } else {
            eq = solve_rec(solve_rec, next_pos, ai_active_pos, b, posterior, max_depth);
            const auto& cached = get_opp_norm_probs(next_pos, b);
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (posterior[c] <= 1e-12) continue;
                double call_frac = cached[c][0];
                next_call_p += posterior[c] * call_frac;
                double p_ge_b = hyp_dists[c].prob_ge(b);
                surv_est += posterior[c] * (call_frac * p_ge_b + (1.0 - call_frac) * 0.85);
            }
        }

        double p_safe_overall = combined_dist.prob_ge(b);
        double tie_break = -0.00015 * static_cast<double>(b - min_bid);
        double open_risk_pen = (current_bid == 0 && b > 1 && p_safe_overall < 0.62)
            ? (-0.030 * (0.62 - p_safe_overall)) : 0.0;
        double mp_jump_pen = (n_active >= 3 && current_bid > 0 && b > min_bid && p_safe_overall < 0.70)
            ? (-0.018 * (0.70 - p_safe_overall)) : 0.0;
        BidCandidate cand;
        cand.is_coyote = false;
        cand.bid = b;
        cand.score = eq + tie_break + open_risk_pen + mp_jump_pen;
        cand.survival_prob = std::clamp(surv_est, 0.0, 1.0);
        cand.safe_prob = p_safe_overall;
        cand.next_call_prob = std::clamp(next_call_p, 0.0, 1.0);
        candidates.push_back(cand);
    }

    std::sort(candidates.begin(), candidates.end(), [](const BidCandidate& a, const BidCandidate& b) {
        return a.score > b.score;
    });

    if (!candidates.empty()) {
        out.valid = true;
        out.recommended_coyote = candidates[0].is_coyote;
        out.recommended_bid = candidates[0].bid;
        out.candidates = std::move(candidates);
    }
    return out;
}

} // namespace coyote
