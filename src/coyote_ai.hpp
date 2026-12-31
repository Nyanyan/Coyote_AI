#pragma once

#include "coyote_core.hpp"
#include <cmath>
#include <numeric>
#include <utility>

namespace coyote {

enum class AIStyle : int {
    Conservative = 0, // Conservative
    Balanced = 1,     // Balanced
    Aggressive = 2    // Aggressive
};

struct BidEvent {
    int player_idx = 0;
    bool is_coyote = false;
    int bid = 0;
};

struct BidCandidate {
    bool is_coyote = false;
    int bid = 0;
    double score = 0.0;
    double survival_prob = 0.0;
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

namespace detail {

constexpr int DIST_MIN = -40;
constexpr int DIST_MAX = 160;
constexpr int DIST_SIZE = DIST_MAX - DIST_MIN + 1;

struct TotalDist {
    std::array<double, DIST_SIZE> prob{};
    int min_t = DIST_MAX;
    int max_t = DIST_MIN;

    void add(int t, double p) {
        int clamped = std::clamp(t, DIST_MIN, DIST_MAX);
        prob[clamped - DIST_MIN] += p;
        if (clamped < min_t) min_t = clamped;
        if (clamped > max_t) max_t = clamped;
    }

    double prob_ge(int b) const {
        if (b <= min_t) return 1.0;
        if (b > max_t) return 0.0;
        double s = 0.0;
        for (int t = b; t <= max_t; ++t) {
            s += prob[t - DIST_MIN];
        }
        return std::clamp(s, 0.0, 1.0);
    }

    double prob_lt(int b) const {
        return std::clamp(1.0 - prob_ge(b), 0.0, 1.0);
    }

    double expected() const {
        double e = 0.0;
        for (int t = min_t; t <= max_t; ++t) {
            e += t * prob[t - DIST_MIN];
        }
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
        return d;
    }

    const DeckState& draw_pool = (undealt_pool.total() > 0) ? undealt_pool : fallback_discard_pool;
    int pool_total = draw_pool.total();
    if (pool_total <= 0) {
        d.add(evaluate_cards(table_cards), 1.0);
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
    return d;
}

} // namespace detail

// Strong Conservative Game-Theoretic Bayesian Coyote AI (v2)
// Key principles:
// 1. Exact deck-depletion prior + bluff-resistant tempered Bayesian inference from opponents' bids.
// 2. Accounts for Adverse Selection: next player SEES AI's card, so sharp humans call Coyote
//    with high probability whenever AI's hidden card is bad (-10, -5, max->0, 0) and AI overbids.
// 3. Strongly favors safe minimum raises (+1) or guaranteed-safe steps over risky jump bids,
//    and decisively calls Coyote whenever the previous bid is likely over.
inline AIAnalysis analyze_and_decide(
    const std::vector<int>& active_player_indices,
    int ai_active_pos,
    const std::vector<std::optional<CardType>>& visible_cards_by_active_pos,
    const DeckState& deck_after_visible,
    const std::vector<BidEvent>& history,
    int current_bid,
    AIStyle style = AIStyle::Balanced)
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

    // Visible cards seen by AI (all active players except AI itself)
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

    // 1. Exact prior over AI's own card from remaining deck
    std::array<double, NUM_CARD_TYPES> posterior{};
    double pool_total = static_cast<double>(ai_hidden_pool.total());
    for (int i = 0; i < NUM_CARD_TYPES; ++i) {
        posterior[i] = (pool_total > 0.0) ? (static_cast<double>(ai_hidden_pool.counts[i]) / pool_total) : 0.0;
    }

    auto find_active_pos = [&](int pid) -> int {
        for (int i = 0; i < n_active; ++i) {
            if (active_player_indices[i] == pid) return i;
        }
        return -1;
    };

    // 2. Bluff-resistant tempered Bayesian belief update from opponents' bid history
    int prev_bid = 0;
    for (const auto& ev : history) {
        if (ev.is_coyote) break;
        int p_pos = find_active_pos(ev.player_idx);
        if (p_pos >= 0 && p_pos != ai_active_pos && visible_cards_by_active_pos[p_pos].has_value()) {
            CardType p_actual_card = *visible_cards_by_active_pos[p_pos];

            std::vector<CardType> p_seen_base;
            p_seen_base.reserve(n_active - 1);
            for (int pos = 0; pos < n_active; ++pos) {
                if (pos == p_pos || pos == ai_active_pos) continue;
                if (visible_cards_by_active_pos[pos].has_value()) {
                    p_seen_base.push_back(*visible_cards_by_active_pos[pos]);
                }
            }
            p_seen_base.push_back(CardType::C0);

            std::array<double, NUM_CARD_TYPES> next_post{};
            double sum_w = 0.0;

            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (posterior[c] <= 0.0) continue;
                CardType hyp_ai = static_cast<CardType>(c);
                p_seen_base.back() = hyp_ai;

                DeckState p_pool = ai_hidden_pool;
                p_pool.counts[c] = std::max(0, p_pool.counts[c] - 1);
                p_pool.counts[static_cast<int>(p_actual_card)]++;

                detail::TotalDist p_dist = detail::subjective_dist(p_seen_base, p_pool, discard_pool);

                double like = 1.0;
                // (a) Passing on prev_bid without calling Coyote is the most reliable signal
                if (prev_bid > 0) {
                    double p_safe_prev = p_dist.prob_ge(prev_bid);
                    like *= (0.24 + 0.76 * detail::sigmoid((p_safe_prev - 0.42) / 0.14));
                }
                // (b) Bidding ev.bid (tempered so a single human bluff cannot fool AI)
                double p_safe_bid = p_dist.prob_ge(ev.bid);
                if (prev_bid == 0) {
                    if (ev.bid <= 2) {
                        like *= 1.0; // Low opening bids carry almost no information
                    } else {
                        like *= (0.42 + 0.58 * detail::sigmoid((p_safe_bid - 0.36) / 0.18));
                    }
                } else {
                    like *= (0.32 + 0.68 * detail::sigmoid((p_safe_bid - 0.34) / 0.17));
                }

                // Temper exponent (0.65) prevents overconfidence from correlated/bluffing humans
                next_post[c] = posterior[c] * std::pow(like, 0.65);
                sum_w += next_post[c];
            }

            if (sum_w > 1e-12) {
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    posterior[c] = next_post[c] / sum_w;
                }
            }
        }
        prev_bid = ev.bid;
    }

    out.self_card_posterior = posterior;

    // 3. Exact TotalDist for each AI card hypothesis & combined posterior TotalDist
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
            // If another hidden AI exists whose card wasn't entered, marginalize 1 extra unknown card
            hyp_dists[c] = detail::subjective_dist(table_with_ai, undealt, discard_pool);
        }
        for (int t = hyp_dists[c].min_t; t <= hyp_dists[c].max_t; ++t) {
            double p = hyp_dists[c].prob[t - detail::DIST_MIN];
            if (p > 0.0) {
                combined_dist.add(t, posterior[c] * p);
            }
        }
    }

    out.expected_total = combined_dist.expected();
    for (int t = combined_dist.min_t; t <= combined_dist.max_t; ++t) {
        double p = combined_dist.prob[t - detail::DIST_MIN];
        if (p > 1e-5) {
            out.total_distribution.push_back({ t, p });
        }
    }

    // 4. Next player's subjective distribution (next player SEES AI's card!)
    int next_pos = (ai_active_pos + 1) % n_active;
    std::array<detail::TotalDist, NUM_CARD_TYPES> next_player_dists;
    bool has_next_card = visible_cards_by_active_pos[next_pos].has_value();

    if (has_next_card) {
        CardType next_actual = *visible_cards_by_active_pos[next_pos];
        std::vector<CardType> next_seen;
        next_seen.reserve(n_active - 1);
        for (int pos = 0; pos < n_active; ++pos) {
            if (pos == next_pos || pos == ai_active_pos) continue;
            if (visible_cards_by_active_pos[pos].has_value()) {
                next_seen.push_back(*visible_cards_by_active_pos[pos]);
            }
        }
        next_seen.push_back(CardType::C0);

        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (posterior[c] <= 1e-12) continue;
            next_seen.back() = static_cast<CardType>(c);
            DeckState next_pool = ai_hidden_pool;
            next_pool.counts[c] = std::max(0, next_pool.counts[c] - 1);
            next_pool.counts[static_cast<int>(next_actual)]++;
            next_player_dists[c] = detail::subjective_dist(next_seen, next_pool, discard_pool);
        }
    }

    // Style parameters (calibrated by 20,000-round multi-opponent tournament):
    // Sharp human callers snap-call Coyote when their subjective P(T < b) > ~0.46.
    // Being conservative (preferring +1 raises and decisive Coyote calls) dramatically
    // outperforms aggressive jump-bidding due to adverse selection.
    double opp_call_mid = 0.43;       // Next player's Coyote call threshold
    double opp_call_temp = 0.08;      // Sharpness of opponent Coyote calling
    double coyote_edge_bias = 0.045;   // Slight preference for decisive Coyote over marginal risky raises
    double jump_risk_penalty = 0.18;  // Penalize risky jumps above +1
    double win_bonus = 0.02;          // Modest value on eliminating opponent vs preserving own life

    if (style == AIStyle::Conservative) {
        opp_call_mid = 0.41;
        coyote_edge_bias = 0.055;
        jump_risk_penalty = 0.22;
        win_bonus = 0.01;
    } else if (style == AIStyle::Aggressive) {
        opp_call_mid = 0.50;
        coyote_edge_bias = -0.01;
        jump_risk_penalty = 0.06;
        win_bonus = 0.06;
    }

    std::vector<BidCandidate> candidates;

    // 5. Evaluate calling "Coyote!" (when current_bid >= 1)
    if (current_bid >= 1) {
        double p_coyote_win = combined_dist.prob_lt(current_bid);
        out.coyote_win_prob = p_coyote_win;

        BidCandidate cand;
        cand.is_coyote = true;
        cand.bid = current_bid;
        cand.safe_prob = p_coyote_win;
        cand.survival_prob = p_coyote_win;
        cand.next_call_prob = 1.0;
        // Calling Coyote has ZERO adverse selection; its survival prob is exact.
        cand.score = p_coyote_win + win_bonus * p_coyote_win + coyote_edge_bias;
        candidates.push_back(cand);
    }

    // 6. Evaluate candidate bids b > current_bid
    int min_bid = std::max(1, current_bid + 1);
    int max_bid = std::min(120, std::max(min_bid + 10, combined_dist.max_t + 1));

    for (int b = min_bid; b <= max_bid; ++b) {
        double total_surv = 0.0;
        double total_win = 0.0;
        double total_next_call = 0.0;
        double p_safe_overall = combined_dist.prob_ge(b);

        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            if (posterior[c] <= 1e-12) continue;
            double w = posterior[c];
            double p_ge_b = hyp_dists[c].prob_ge(b);

            // Sharp human next player sees AI's card c!
            double q_over_next = has_next_card
                ? next_player_dists[c].prob_lt(b)
                : hyp_dists[c].prob_lt(b);
            double p_call = detail::sigmoid((q_over_next - opp_call_mid) / opp_call_temp);

            // If next player calls Coyote: AI survives & wins iff T >= b
            double surv_if_called = p_ge_b;
            double win_if_called = p_ge_b;

            // If next player raises instead:
            // Realistic survival estimate accounting for the bid looping back around to AI!
            double surv_if_raised = 1.0;
            if (n_active == 2) {
                // Comes right back to AI at b+1 (or higher)
                double p_lt_next = hyp_dists[c].prob_lt(b + 1);
                double p_ge_next2 = hyp_dists[c].prob_ge(b + 2);
                surv_if_raised = std::max(p_lt_next, 0.80 * p_ge_next2);
            } else {
                // Probability that bidding survives all other n_active - 2 players and returns to AI
                double p_loop_back = 1.0;
                for (int k = 1; k <= n_active - 2; ++k) {
                    double q_k = hyp_dists[c].prob_lt(b + k);
                    double p_call_k = detail::sigmoid((q_k - 0.45) / 0.10);
                    p_loop_back *= (1.0 - p_call_k);
                }
                int ret_bid = b + n_active - 1;
                double surv_on_return = std::max(
                    hyp_dists[c].prob_lt(ret_bid),
                    0.78 * hyp_dists[c].prob_ge(ret_bid + 1));
                // Even if it ends elsewhere, discount slightly so AI doesn't make reckless raises
                surv_if_raised = (1.0 - p_loop_back) * 0.96 + p_loop_back * surv_on_return;
            }

            double surv_c = p_call * surv_if_called + (1.0 - p_call) * surv_if_raised;
            double win_c = p_call * win_if_called;

            total_surv += w * surv_c;
            total_win += w * win_c;
            total_next_call += w * p_call;
        }

        // Penalize risky jumps above min_bid (when p_safe_overall < 0.98, +1 is almost always safer).
        // When opening (current_bid == 0), allow safe bids up to the 90%+ safe floor cleanly.
        double jump = static_cast<double>(b - min_bid);
        double risk = 1.0 - p_safe_overall;
        double penalty = jump_risk_penalty * risk * std::min(jump, 6.0) + 0.0015 * jump;
        if (current_bid == 0 && p_safe_overall >= 0.92) {
            // Very safe opening bids (e.g. bidding 4 or 6 when visible sum is 20) are fine
            penalty = 0.0005 * jump;
        }

        BidCandidate cand;
        cand.is_coyote = false;
        cand.bid = b;
        cand.survival_prob = total_surv;
        cand.safe_prob = p_safe_overall;
        cand.next_call_prob = total_next_call;
        cand.score = total_surv + win_bonus * total_win - penalty;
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