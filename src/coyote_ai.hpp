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
constexpr int NUM_ARCHETYPES = 6;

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
};

constexpr std::array<ArchetypeParams, NUM_ARCHETYPES> ARCHETYPES = {{
    // 0: Sharp (+1 raiser, sharp caller at ~0.46)
    { 0.46, 0.075, 0.88, 0.08, 0.03, 0.01, 0.45, 3.0, 0.04, 0.28 },
    // 1: Conservative (early caller at ~0.38, almost always +1, low opener)
    { 0.38, 0.080, 0.94, 0.04, 0.015, 0.005, 0.32, 2.5, 0.04, 0.22 },
    // 2: Bluffer (calls late at ~0.55, frequent +2..+4 jumps, higher opener)
    { 0.55, 0.100, 0.55, 0.22, 0.13, 0.10, 0.62, 4.5, 0.05, 0.16 },
    // 3: Optimistic / Loose (calls late at ~0.62, mostly +1/+2)
    { 0.62, 0.115, 0.72, 0.18, 0.07, 0.03, 0.56, 4.0, 0.05, 0.12 },
    // 4: Trap / Slow-play (very low opener 1..3, sharp caller at ~0.48)
    { 0.48, 0.085, 0.85, 0.10, 0.03, 0.02, 0.18, 2.0, 0.04, 0.12 },
    // 5: Unpredictable / Diffuse (broad action model, protects against wild bluffs)
    { 0.50, 0.180, 0.45, 0.25, 0.18, 0.12, 0.50, 7.0, 0.12, 0.10 },
}};

namespace detail {

constexpr int DIST_MIN = -40;
constexpr int DIST_MAX = 220; // Covers 10-player max with x2 (190) safely
constexpr int DIST_SIZE = DIST_MAX - DIST_MIN + 1;

struct TotalDist {
    std::array<double, DIST_SIZE> prob{};
    std::array<double, DIST_SIZE + 1> cdf_lt_arr{}; // cdf_lt_arr[i] = P(T < DIST_MIN + i)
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
        for (int i = 0; i < DIST_SIZE; ++i) {
            cdf_lt_arr[i] = cum;
            double p = prob[i];
            if (p > 0.0) {
                cum += p;
                e += (DIST_MIN + i) * p;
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

inline TotalDist subjective_dist(
    const std::vector<CardType>& seen_cards,
    const DeckState& hidden_pool,
    const DeckState& fallback_discard_pool)
{
    TotalDist d;
    int pool_total = hidden_pool.total();
    if (pool_total <= 0) {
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
        if (hidden_pool.counts[i] <= 0) continue;
        double p_own = static_cast<double>(hidden_pool.counts[i]) / static_cast<double>(pool_total);
        CardType own = static_cast<CardType>(i);
        table.back() = own;

        if (!seen_has_quest && own != CardType::CQuest) {
            d.add(evaluate_cards(table), p_own);
        } else {
            DeckState after_own = hidden_pool;
            after_own.counts[i]--;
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
        // Opening bid (must be >= 1; cannot call Coyote)
        if (is_coyote || bid < 1) return 1e-6;
        double target = std::max(1.0, p_dist.expected() * ap.open_frac);
        double diff = static_cast<double>(bid) - target;
        // Normalized over typical opening window [1..max(20, target + 12)]
        double raw = std::exp(-0.5 * (diff * diff) / (ap.open_sigma * ap.open_sigma));
        // Approximate discrete Gaussian normalization constant: sqrt(2*pi)*sigma, clamped for left truncation at 1
        double z = std::max(1.5, 2.5066 * ap.open_sigma * (0.5 + 0.5 * std::erf((target - 0.5) / (1.4142 * ap.open_sigma))));
        double p_model = std::clamp(raw / z, 0.0, 1.0);
        // Penalize opening bids that are already likely over
        double p_safe = p_dist.prob_ge(bid);
        p_model *= (0.15 + 0.85 * p_safe);
        return (1.0 - ap.lapse) * p_model + ap.lapse * 0.04;
    }

    double f_over = p_dist.prob_lt(prev_bid);
    double q_call = sigmoid((f_over - ap.call_thresh) / ap.call_temp);
    if (is_coyote) {
        return (1.0 - ap.lapse) * q_call + ap.lapse * 0.25;
    }

    int delta = bid - prev_bid;
    if (delta <= 0) return 1e-6;
    double g = 0.0;
    if (delta == 1) g = ap.p_plus1;
    else if (delta == 2) g = ap.p_plus2;
    else if (delta == 3) g = ap.p_plus3;
    else if (delta == 4) g = ap.p_plus4;
    else g = 0.02 * std::exp(-0.35 * (delta - 4));

    // Larger jumps also imply higher subjective safety at the new bid
    if (delta >= 2) {
        double p_safe_new = p_dist.prob_ge(bid);
        g *= (0.20 + 0.80 * p_safe_new);
    }

    double p_raise = (1.0 - q_call) * g;
    return (1.0 - ap.lapse) * p_raise + ap.lapse * (0.75 * std::exp(-0.5 * (delta - 1)) * 0.4);
}

// Exact recursive game-winning equity under equal future-round loss rates.
// Memoized by (my_lives, count_opp_1, count_opp_2, count_opp_3plus).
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

    // Update each opponent's archetype weights after a round finishes and all table cards are revealed!
    // Note: pass `actual_table_cards` WITHOUT the '?' drawn card (players didn't see '?' draw while bidding).
    void observe_round_end(
        const std::vector<int>& active_player_indices,
        const std::vector<CardType>& actual_table_cards,
        const DeckState& deck_before_round,
        const std::vector<BidEvent>& history)
    {
        const int n_active = static_cast<int>(active_player_indices.size());
        if (n_active < 2 || static_cast<int>(actual_table_cards.size()) != n_active) return;

        // Compute undealt deck (deck_before_round minus all actual_table_cards)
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

        // Precompute each player's true subjective distribution (seeing everyone's card except their own)
        std::vector<detail::TotalDist> player_dists(n_active);
        for (int p = 0; p < n_active; ++p) {
            std::vector<CardType> seen;
            seen.reserve(n_active - 1);
            for (int q = 0; q < n_active; ++q) {
                if (q != p) seen.push_back(actual_table_cards[q]);
            }
            DeckState p_pool = undealt;
            p_pool.counts[static_cast<int>(actual_table_cards[p])]++;
            player_dists[p] = detail::subjective_dist(seen, p_pool, discard_pool);
        }

        // Accumulate log-likelihoods per player & archetype across this round's history
        std::vector<std::array<double, NUM_ARCHETYPES>> like(n_active);
        std::vector<bool> acted(n_active, false);
        for (int p = 0; p < n_active; ++p) like[p].fill(1.0);

        int prev_bid = 0;
        for (const auto& ev : history) {
            int pos = find_pos(ev.player_idx);
            if (pos >= 0) {
                acted[pos] = true;
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    double pm = detail::archetype_action_prob(m, player_dists[pos], prev_bid, ev.is_coyote, ev.bid);
                    like[pos][m] *= std::max(pm, 1e-6);
                }
            }
            if (!ev.is_coyote) prev_bid = ev.bid;
        }

        // Bayes update + gentle forgetting (94% posterior + 6% prior)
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

// Coyote AI v3:
// - Normalized multi-archetype generative opponent model + cross-round persistent learning
// - Information-set-correct recursive search (no strategy fusion / clairvoyance bug)
// - Exact life-equity utility (captures 1-life survival & opponent elimination value)
// - O(1) dense CDF queries & full 10-player range (DIST_MAX = 220)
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

    // Build fallback discard pool (for rare case where '?' is drawn on an empty deck)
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

    // Effective pool for AI's hidden card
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

    // 1. Precompute exact prior & subjective TotalDist for every opponent p and AI card hypothesis c
    std::array<double, NUM_CARD_TYPES> prior{};
    double pool_total = static_cast<double>(ai_hidden_pool.total());
    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
        prior[c] = (pool_total > 0.0) ? (static_cast<double>(ai_hidden_pool.counts[c]) / pool_total) : 0.0;
    }

    std::vector<std::array<detail::TotalDist, NUM_CARD_TYPES>> opp_dists(n_active);
    std::vector<bool> opp_has_dist(n_active, false);
    for (int p = 0; p < n_active; ++p) {
        if (p == ai_active_pos || !visible_cards_by_active_pos[p].has_value()) continue;
        opp_has_dist[p] = true;
        CardType p_actual = *visible_cards_by_active_pos[p];
        std::vector<CardType> p_seen;
        p_seen.reserve(n_active - 1);
        for (int q = 0; q < n_active; ++q) {
            if (q == p || q == ai_active_pos) continue;
            if (visible_cards_by_active_pos[q].has_value()) {
                p_seen.push_back(*visible_cards_by_active_pos[q]);
            }
        }
        p_seen.push_back(CardType::C0);

        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (prior[c] <= 0.0) continue;
            p_seen.back() = static_cast<CardType>(c);
            DeckState p_pool = ai_hidden_pool;
            p_pool.counts[c] = std::max(0, p_pool.counts[c] - 1);
            p_pool.counts[static_cast<int>(p_actual)]++;
            opp_dists[p][c] = detail::subjective_dist(p_seen, p_pool, discard_pool);
        }
    }

    // 2. Normalized Multi-Archetype Bayesian Inference (product INSIDE archetype mixture!)
    auto find_active_pos = [&](int pid) -> int {
        for (int i = 0; i < n_active; ++i) {
            if (active_player_indices[i] == pid) return i;
        }
        return -1;
    };

    // Archetype weights per active opponent (from persistent tracker if available, else default prior)
    OpponentTracker default_tracker;
    const OpponentTracker& trk = tracker ? *tracker : default_tracker;
    std::vector<std::array<double, NUM_ARCHETYPES>> arch_rho(n_active);
    for (int p = 0; p < n_active; ++p) {
        arch_rho[p] = trk.get_weights(active_player_indices[p]);
    }

    // Per-opponent, per-archetype, per-card cumulative likelihood L[p][m][c]
    std::vector<std::array<std::array<double, NUM_CARD_TYPES>, NUM_ARCHETYPES>> opp_like(n_active);
    for (int p = 0; p < n_active; ++p) {
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            opp_like[p][m].fill(1.0);
        }
    }

    int prev_bid = 0;
    for (const auto& ev : history) {
        if (ev.is_coyote) break;
        int p_pos = find_active_pos(ev.player_idx);
        if (p_pos >= 0 && p_pos != ai_active_pos && opp_has_dist[p_pos]) {
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (prior[c] <= 0.0) continue;
                for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                    double pm = detail::archetype_action_prob(m, opp_dists[p_pos][c], prev_bid, false, ev.bid);
                    opp_like[p_pos][m][c] *= std::max(pm, 1e-6);
                }
            }
        }
        prev_bid = ev.bid;
    }

    // Combine across opponents: w[c] = prior[c] * prod_{p != AI} sum_m rho[p][m] * L[p][m][c]
    // Also compute each opponent's in-round posterior archetype weights rho_post[p][m] (marginalized over c)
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
            w *= std::max(mix, 1e-9);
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

    // In-round updated archetype distribution per opponent (for predicting future opponent actions in search)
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
        for (int t = hyp_dists[c].min_t; t <= hyp_dists[c].max_t; ++t) {
            double p = hyp_dists[c].prob[t - detail::DIST_MIN];
            if (p > 0.0) combined_dist.add(t, posterior[c] * p);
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
    for (int loser = 0; loser < n_active; ++loser) {
        int my_l = lives[ai_active_pos] - (loser == ai_active_pos ? 1 : 0);
        std::vector<int> opp_l;
        opp_l.reserve(n_active - 1);
        for (int p = 0; p < n_active; ++p) {
            if (p == ai_active_pos) continue;
            opp_l.push_back(lives[p] - (loser == p ? 1 : 0));
        }
        equity_if_loses[loser] = detail::life_equity(my_l, opp_l);
    }

    // Style adjustments (modest shift to call threshold & risk preference)
    double style_call_shift = 0.0;
    double style_coyote_bias = 0.0;
    if (style == AIStyle::Conservative) {
        style_call_shift = -0.04;
        style_coyote_bias = 0.008;
    } else if (style == AIStyle::Aggressive) {
        style_call_shift = +0.05;
        style_coyote_bias = -0.008;
    }

    // Helper: mixture probability that opponent `p` takes action (is_coyote, bid) given AI card `c`
    auto opp_policy_prob = [&](int p, int c, int prev_b, bool is_coy, int bid) -> double {
        const detail::TotalDist& d = opp_has_dist[p] ? opp_dists[p][c] : hyp_dists[c];
        double prob = 0.0;
        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
            if (opp_arch_post[p][m] <= 1e-6) continue;
            // Apply optional style shift cleanly via shifted threshold on call prob
            double pm = detail::archetype_action_prob(m, d, prev_b, is_coy, bid);
            if (style_call_shift != 0.0 && prev_b > 0) {
                if (is_coy) pm = std::clamp(pm * (1.0 - style_call_shift * 2.0), 1e-6, 1.0);
                else pm = std::clamp(pm * (1.0 + style_call_shift * 2.0), 1e-6, 1.0);
            }
            prob += opp_arch_post[p][m] * pm;
        }
        return prob;
    };

    // 5. Information-Set-Correct Recursive Search (NO strategy fusion / clairvoyance!)
    // Weights w[c] are unnormalized joint reach probabilities P(card=c, future_path).
    // Returns expected game-winning equity summed over c (i.e., E[equity * 1_{path}]).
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

    auto challenge_survival = [&](int challenger, int bidder, int bid, const Weights& w) -> double {
        double s_bidder_loses = (bidder == ai_active_pos) ? 0.0 : 1.0;
        double s_chal_loses = (challenger == ai_active_pos) ? 0.0 : 1.0;
        double val = 0.0;
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (w[c] <= 1e-12) continue;
            double f_over = hyp_dists[c].prob_lt(bid);
            val += w[c] * (f_over * s_bidder_loses + (1.0 - f_over) * s_chal_loses);
        }
        return val;
    };

    // Leaf heuristic at depth limit (NO clairvoyance: chooses single best action for `actor` over `w`)
    auto leaf_equity = [&](int actor, int prev_bidder, int bid, const Weights& w) -> double {
        double wsum = 0.0;
        for (double x : w) wsum += x;
        if (wsum <= 1e-12) return 0.0;

        double eq_coy = challenge_equity(actor, prev_bidder, bid, w);
        if (actor == ai_active_pos) {
            // Non-clairvoyant single-step raise approximation: raise to bid+1, next player calls or passes
            int next_p = (actor + 1) % n_active;
            double eq_raise = 0.0;
            double eq_ai_safe = equity_if_loses[next_p]; // approx if someone else loses
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (w[c] <= 1e-12) continue;
                double p_call = opp_policy_prob(next_p, c, bid + 1, true, 0);
                double f_over = hyp_dists[c].prob_lt(bid + 1);
                double if_called = f_over * equity_if_loses[ai_active_pos] + (1.0 - f_over) * equity_if_loses[next_p];
                eq_raise += w[c] * (p_call * if_called + (1.0 - p_call) * eq_ai_safe);
            }
            return std::max(eq_coy, eq_raise);
        } else {
            // Opponent at leaf: either calls Coyote or passes the hot potato on
            double eq_total = 0.0;
            double eq_other_loses = equity_if_loses[actor];
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (w[c] <= 1e-12) continue;
                double p_call = opp_policy_prob(actor, c, bid, true, 0);
                double f_over = hyp_dists[c].prob_lt(bid);
                double if_called = f_over * equity_if_loses[prev_bidder] + (1.0 - f_over) * equity_if_loses[actor];
                eq_total += w[c] * (p_call * if_called + (1.0 - p_call) * eq_other_loses);
            }
            return eq_total;
        }
    };

    // Recursive information-set-correct solver
    // Searches full rotation back to AI (and up to 2 AI turns in 2P/3P)
    // Fast per-(actor, bid) cache of normalized [p_coy, p_r1, p_r2, p_r3] for each card c
    using CardActProbs = std::array<std::array<double, 4>, NUM_CARD_TYPES>;
    std::unordered_map<int, CardActProbs> opp_prob_cache;
    opp_prob_cache.reserve(256);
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

    int max_depth = (n_active == 2) ? 4 : (n_active == 3 ? 3 : std::min(n_active, 4));
    int node_budget = 400;

    auto solve_rec = [&](auto&& self, int actor, int prev_bidder, int bid, const Weights& w, int depth) -> double {
        double wsum = 0.0;
        for (double x : w) wsum += x;
        if (wsum <= 1e-7) return 0.0;
        if (depth <= 0 || node_budget <= 0) {
            return leaf_equity(actor, prev_bidder, bid, w);
        }
        node_budget--;

        if (actor == ai_active_pos) {
            // AI chooses ONE action maximizing expected equity across its current belief w!
            double best = challenge_equity(actor, prev_bidder, bid, w);
            // At internal AI nodes, evaluate +1, +2, +3 (fast and covers 99% of optimal continuations)
            int next_p = (actor + 1) % n_active;
            int max_d = (depth >= 2) ? 2 : 1;
            for (int d = 1; d <= max_d; ++d) {
                if (bid + d > detail::DIST_MAX) break;
                double val = self(self, next_p, actor, bid + d, w, depth - 1);
                if (val > best) best = val;
            }
            return best;
        } else {
            // Opponent `actor` acts stochastically according to its learned archetype mixture (cached per actor,bid)!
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
            if (sum_r1 > 1e-7 && bid + 1 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 1, child_r1, depth - 1);
            }
            if (sum_r2 > 1e-5 && depth >= 2 && bid + 2 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 2, child_r2, depth - 1);
            } else if (sum_r2 > 1e-7 && bid + 2 <= detail::DIST_MAX) {
                total_eq += leaf_equity(next_p, actor, bid + 2, child_r2);
            }
            if (sum_r3 > 1e-4 && depth >= 3 && bid + 3 <= detail::DIST_MAX) {
                total_eq += self(self, next_p, actor, bid + 3, child_r3, depth - 1);
            } else if (sum_r3 > 1e-7 && bid + 3 <= detail::DIST_MAX) {
                total_eq += leaf_equity(next_p, actor, bid + 3, child_r3);
            }
            return total_eq;
        }
    };

    // 6. Root Decision Evaluation (Coyote + candidate raises)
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

    // Dynamic upper bound (fixes the old 120 cap bug!)
    int min_bid = std::max(1, current_bid + 1);
    int max_bid = std::min(detail::DIST_MAX, std::max(min_bid + 12, combined_dist.max_t + 2));

    // Build smart candidate bid list: always include +1..+6, plus key quantiles up to max_bid
    std::vector<int> bid_list;
    for (int b = min_bid; b <= std::min(max_bid, min_bid + 8); ++b) {
        bid_list.push_back(b);
    }
    if (current_bid == 0 && max_bid > min_bid + 8) {
        int step = std::max(1, (max_bid - min_bid) / 14);
        for (int b = min_bid + 9; b <= max_bid; b += step) {
            bid_list.push_back(b);
        }
    }

    for (int b : bid_list) {
        node_budget = 400;
        double eq = solve_rec(solve_rec, next_pos, ai_active_pos, b, posterior, max_depth);

        // Compute display metrics (round survival estimate & next-player call prob)
        double p_safe_overall = combined_dist.prob_ge(b);
        double next_call_p = 0.0;
        double surv_est = 0.0;
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (posterior[c] <= 1e-12) continue;
            double pc = opp_policy_prob(next_pos, c, b, true, 0);
            double p_r1 = opp_policy_prob(next_pos, c, b, false, b + 1);
            double p_r2 = opp_policy_prob(next_pos, c, b, false, b + 2);
            double p_r3 = opp_policy_prob(next_pos, c, b, false, b + 3);
            double z = pc + p_r1 + p_r2 + p_r3;
            double call_frac = (z > 1e-12) ? (pc / z) : 1.0;
            next_call_p += posterior[c] * call_frac;
            double p_ge_b = hyp_dists[c].prob_ge(b);
            surv_est += posterior[c] * (call_frac * p_ge_b + (1.0 - call_frac) * 0.88);
        }

        // Tiny tie-breaker favoring smaller/cleaner raises when equity is tied
        double tie_break = -0.0002 * static_cast<double>(b - min_bid);
        BidCandidate cand;
        cand.is_coyote = false;
        cand.bid = b;
        cand.score = eq + tie_break;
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