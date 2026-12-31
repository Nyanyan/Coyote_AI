#include "../src/coyote_ai.hpp"
#include "coyote_ai_v2.hpp"
#include <iostream>
#include <random>
#include <iomanip>
#include <chrono>

using namespace coyote;

enum class BotKind {
    V3_Balanced,
    V2_Balanced,
    SharpHuman,
    ConservativeHuman,
    BluffHuman
};

struct Action {
    bool is_coyote = false;
    int bid = 1;
};

Action run_bot(
    BotKind kind,
    const std::vector<int>& active,
    int my_pos,
    const std::vector<int>& active_lives,
    const std::vector<CardType>& actual_cards,
    const DeckState& undealt_deck,
    const DeckState& discard_pool,
    const std::vector<BidEvent>& history,
    int current_bid,
    const OpponentTracker* tracker,
    std::mt19937& beh_rng,
    std::vector<double>* v3_latencies_us)
{
    std::vector<std::optional<CardType>> vis(active.size(), std::nullopt);
    DeckState my_pool = undealt_deck;
    my_pool.counts[static_cast<int>(actual_cards[my_pos])]++;
    for (int i = 0; i < static_cast<int>(active.size()); ++i) {
        if (i != my_pos) vis[i] = actual_cards[i];
    }

    if (kind == BotKind::V3_Balanced) {
        auto t0 = std::chrono::steady_clock::now();
        auto res = analyze_and_decide(active, my_pos, vis, my_pool, history, current_bid, AIStyle::Balanced, active_lives, tracker);
        auto t1 = std::chrono::steady_clock::now();
        if (v3_latencies_us) {
            v3_latencies_us->push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        return { res.recommended_coyote, res.recommended_bid };
    }
    if (kind == BotKind::V2_Balanced) {
        std::vector<coyote_v2::BidEvent> h2;
        h2.reserve(history.size());
        for (const auto& e : history) h2.push_back({ e.player_idx, e.is_coyote, e.bid });
        auto res = coyote_v2::analyze_and_decide(active, my_pos, vis, my_pool, h2, current_bid, coyote_v2::AIStyle::Balanced);
        return { res.recommended_coyote, res.recommended_bid };
    }

    // Human-style bots (exact prior over own card, no Bayesian)
    std::vector<CardType> seen;
    for (int i = 0; i < static_cast<int>(active.size()); ++i) {
        if (i != my_pos) seen.push_back(actual_cards[i]);
    }
    auto dist = detail::subjective_dist(seen, my_pool, discard_pool);

    if (current_bid >= 1) {
        double p_over = dist.prob_lt(current_bid);
        double thresh = (kind == BotKind::SharpHuman) ? 0.48
                      : (kind == BotKind::ConservativeHuman) ? 0.38
                      : 0.54;
        if (p_over >= thresh) return { true, 0 };
    }

    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (kind == BotKind::SharpHuman) {
        if (current_bid == 0) return { false, std::max(1, static_cast<int>(dist.expected() * 0.45)) };
        return { false, current_bid + 1 };
    } else if (kind == BotKind::ConservativeHuman) {
        if (current_bid == 0) return { false, std::max(1, static_cast<int>(dist.expected() * 0.30)) };
        return { false, current_bid + 1 };
    } else {
        if (current_bid == 0) return { false, std::max(1, static_cast<int>(dist.expected() * (0.45 + 0.35 * u(beh_rng)))) };
        int jump = (u(beh_rng) < 0.32) ? (2 + static_cast<int>(u(beh_rng) * 3)) : 1;
        return { false, current_bid + jump };
    }
}

void run_match(const std::string& title, const std::vector<BotKind>& seats, int num_games) {
    const int N = static_cast<int>(seats.size());
    std::vector<int> wins(N, 0);
    std::vector<long long> rloss(N, 0);
    long long total_rounds = 0;
    std::vector<double> lat_us;

    for (int g = 0; g < num_games; ++g) {
        // Independent RNG streams for dealing vs opponent behavior
        std::mt19937 deal_rng(100000 + g);
        std::mt19937 beh_rng(900000 + g);

        DeckState deck;
        DeckState full_deck;
        std::vector<int> lives(N, 3);
        int starter = g % N;
        std::vector<OpponentTracker> trackers(N);

        while (true) {
            std::vector<int> active;
            std::vector<int> active_lives;
            for (int i = 0; i < N; ++i) {
                if (lives[i] > 0) {
                    active.push_back(i);
                    active_lives.push_back(lives[i]);
                }
            }
            if (active.size() <= 1) {
                if (active.size() == 1) wins[active[0]]++;
                break;
            }
            if (deck.total() < static_cast<int>(active.size())) {
                deck.reset();
            }

            DeckState deck_before_round = deck;
            DeckState discard_pool;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                discard_pool.counts[c] = std::max(0, full_deck.counts[c] - deck.counts[c]);
            }

            std::vector<CardType> bag;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                for (int k = 0; k < deck.counts[c]; ++k) bag.push_back(static_cast<CardType>(c));
            }
            std::shuffle(bag.begin(), bag.end(), deal_rng);
            std::vector<CardType> dealt(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                dealt[i] = bag[i];
                deck.take(dealt[i]);
            }

            int turn_pos = 0;
            for (int i = 0; i < static_cast<int>(active.size()); ++i) {
                if (active[i] == starter) { turn_pos = i; break; }
            }

            int current_bid = 0;
            int last_bidder_pos = -1;
            int challenger_pos = -1;
            std::vector<BidEvent> history;

            while (true) {
                int pid = active[turn_pos];
                Action act = run_bot(seats[pid], active, turn_pos, active_lives, dealt, deck, discard_pool,
                                     history, current_bid, &trackers[pid], beh_rng,
                                     (seats[pid] == BotKind::V3_Balanced) ? &lat_us : nullptr);
                if (act.is_coyote && current_bid >= 1) {
                    challenger_pos = turn_pos;
                    history.push_back({ pid, true, current_bid });
                    break;
                } else {
                    int b = std::max(current_bid + 1, act.bid);
                    current_bid = b;
                    last_bidder_pos = turn_pos;
                    history.push_back({ pid, false, b });
                    turn_pos = (turn_pos + 1) % static_cast<int>(active.size());
                }
            }

            // Update persistent opponent trackers with revealed table cards (BEFORE '?' draw!)
            for (int pid : active) {
                if (seats[pid] == BotKind::V3_Balanced) {
                    trackers[pid].observe_round_end(active, dealt, deck_before_round, history);
                }
            }

            // Resolve '?' draw using consistent discard_pool rule when deck is empty
            std::vector<CardType> eval_list = dealt;
            bool has_q = false;
            for (CardType c : dealt) if (c == CardType::CQuest) has_q = true;
            if (has_q) {
                DeckState* draw_src = (deck.total() > 0) ? &deck : &discard_pool;
                std::vector<CardType> qbag;
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    for (int k = 0; k < draw_src->counts[c]; ++k) qbag.push_back(static_cast<CardType>(c));
                }
                if (!qbag.empty()) {
                    CardType drawn = qbag[deal_rng() % qbag.size()];
                    draw_src->take(drawn);
                    eval_list.push_back(drawn);
                }
            }

            int total = evaluate_cards(eval_list);
            bool chal_wins = (current_bid > total);
            int loser_pos = chal_wins ? last_bidder_pos : challenger_pos;
            int winner_pos = chal_wins ? challenger_pos : last_bidder_pos;
            int loser_id = active[loser_pos];
            int winner_id = active[winner_pos];

            lives[loser_id]--;
            rloss[loser_id]++;
            total_rounds++;
            starter = (lives[loser_id] > 0) ? loser_id : winner_id;
        }
    }

    std::cout << "=== " << title << " (" << num_games << " games, " << total_rounds << " rounds) ===\n";
    for (int i = 0; i < N; ++i) {
        double wr = 100.0 * wins[i] / num_games;
        double lr = 100.0 * rloss[i] / total_rounds;
        std::cout << "  Seat " << i << ": WinRate=" << std::fixed << std::setprecision(2) << wr
                  << "%  RoundLossShare=" << lr << "%\n";
    }
    if (!lat_us.empty()) {
        std::sort(lat_us.begin(), lat_us.end());
        double avg = std::accumulate(lat_us.begin(), lat_us.end(), 0.0) / lat_us.size();
        double p99 = lat_us[lat_us.size() * 99 / 100];
        double mx = lat_us.back();
        std::cout << "  [V3 Latency] avg=" << std::setprecision(0) << avg << " us, p99=" << p99 << " us, max=" << mx << " us\n";
    }
}

int main() {
    run_match("2P: Seat0=V3 vs Seat1=V2 (Head-to-Head)",
              { BotKind::V3_Balanced, BotKind::V2_Balanced }, 500);
    run_match("4P: Seat0=V3 vs 3x V2",
              { BotKind::V3_Balanced, BotKind::V2_Balanced, BotKind::V2_Balanced, BotKind::V2_Balanced }, 400);
    run_match("4P: Seat0=V3 vs 3x SharpHuman",
              { BotKind::V3_Balanced, BotKind::SharpHuman, BotKind::SharpHuman, BotKind::SharpHuman }, 400);
    run_match("4P: Seat0=V3 vs Sharp + Conservative + Bluffer",
              { BotKind::V3_Balanced, BotKind::SharpHuman, BotKind::ConservativeHuman, BotKind::BluffHuman }, 400);
    run_match("2P: Seat0=V3 vs SharpHuman",
              { BotKind::V3_Balanced, BotKind::SharpHuman }, 500);
    return 0;
}