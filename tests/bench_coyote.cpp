#include "../src/coyote_ai.hpp"
#include <iostream>
#include <random>
#include <iomanip>

using namespace coyote;

enum class BotType {
    NewAI_Balanced,
    NewAI_Conservative,
    SharpHuman,      // Calls Coyote sharply at P(T < B) >= 0.48, otherwise +1 (or safe opening)
    BluffHuman       // Occasionally jumps +2..+4 to pressure/bluff, sharp caller at >= 0.50
};

struct Action {
    bool is_coyote = false;
    int bid = 1;
};

Action choose_action(
    BotType bot,
    const std::vector<int>& active,
    int my_pos,
    const std::vector<CardType>& actual_cards,
    const DeckState& undealt_deck,
    const std::vector<BidEvent>& history,
    int current_bid,
    std::mt19937& rng)
{
    // Build visible cards and deck_after_visible from my_pos's perspective
    std::vector<std::optional<CardType>> vis(active.size(), std::nullopt);
    DeckState my_pool = undealt_deck;
    my_pool.counts[static_cast<int>(actual_cards[my_pos])]++; // My own card is unknown to me!
    for (int i = 0; i < static_cast<int>(active.size()); ++i) {
        if (i != my_pos) vis[i] = actual_cards[i];
    }

    if (bot == BotType::NewAI_Balanced || bot == BotType::NewAI_Conservative) {
        AIStyle st = (bot == BotType::NewAI_Conservative) ? AIStyle::Conservative : AIStyle::Balanced;
        auto res = analyze_and_decide(active, my_pos, vis, my_pool, history, current_bid, st);
        return { res.recommended_coyote, res.recommended_bid };
    }

    // Human-like bot: exact prior over own card (no Bayesian), sharp Coyote calling
    std::vector<CardType> seen;
    for (int i = 0; i < static_cast<int>(active.size()); ++i) {
        if (i != my_pos) seen.push_back(actual_cards[i]);
    }
    DeckState empty_fallback;
    auto dist = detail::subjective_dist(seen, my_pool, empty_fallback);

    if (current_bid >= 1) {
        double p_over = dist.prob_lt(current_bid);
        double thresh = (bot == BotType::SharpHuman) ? 0.48 : 0.52;
        if (p_over >= thresh) return { true, 0 };
    }

    if (bot == BotType::SharpHuman) {
        if (current_bid == 0) {
            int safe_open = std::max(1, static_cast<int>(dist.expected() * 0.45));
            return { false, safe_open };
        }
        return { false, current_bid + 1 };
    } else {
        // BluffHuman
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (current_bid == 0) {
            int open = std::max(1, static_cast<int>(dist.expected() * (0.4 + 0.4 * u(rng))));
            return { false, open };
        }
        int jump = (u(rng) < 0.28) ? (2 + static_cast<int>(u(rng) * 3)) : 1;
        return { false, current_bid + jump };
    }
}

void run_tournament(const std::string& label, const std::vector<BotType>& seats, int num_games) {
    std::mt19937 rng(42);
    const int N = static_cast<int>(seats.size());
    std::vector<int> wins(N, 0);
    std::vector<long long> round_losses(N, 0);
    long long total_rounds = 0;

    for (int g = 0; g < num_games; ++g) {
        DeckState deck;
        std::vector<int> lives(N, 3);
        int starter = g % N;

        while (true) {
            std::vector<int> active;
            for (int i = 0; i < N; ++i) if (lives[i] > 0) active.push_back(i);
            if (active.size() <= 1) {
                if (active.size() == 1) wins[active[0]]++;
                break;
            }
            if (deck.total() < static_cast<int>(active.size())) {
                deck.reset();
            }

            // Deal 1 card from deck to each active player
            std::vector<CardType> bag;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                for (int k = 0; k < deck.counts[c]; ++k) bag.push_back(static_cast<CardType>(c));
            }
            std::shuffle(bag.begin(), bag.end(), rng);
            std::vector<CardType> dealt(active.size());
            for (size_t i = 0; i < active.size(); ++i) {
                dealt[i] = bag[i];
                deck.take(dealt[i]);
            }

            // Find starter in active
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
                Action act = choose_action(seats[pid], active, turn_pos, dealt, deck, history, current_bid, rng);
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

            // Resolve '?' if present
            std::vector<CardType> eval_list = dealt;
            bool has_q = false;
            for (CardType c : dealt) if (c == CardType::CQuest) has_q = true;
            if (has_q) {
                if (deck.total() == 0) deck.reset();
                std::vector<CardType> qbag;
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    for (int k = 0; k < deck.counts[c]; ++k) qbag.push_back(static_cast<CardType>(c));
                }
                if (!qbag.empty()) {
                    CardType drawn = qbag[rng() % qbag.size()];
                    deck.take(drawn);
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
            round_losses[loser_id]++;
            total_rounds++;

            starter = (lives[loser_id] > 0) ? loser_id : winner_id;
        }
    }

    std::cout << "=== " << label << " (" << num_games << " games, " << total_rounds << " rounds) ===\n";
    for (int i = 0; i < N; ++i) {
        double wr = 100.0 * wins[i] / num_games;
        double lr = 100.0 * round_losses[i] / total_rounds;
        std::cout << "  Seat " << i << ": WinRate=" << std::fixed << std::setprecision(2) << wr
                  << "%  RoundLossShare=" << lr << "%\n";
    }
}

int main() {
    run_tournament("4P: Seat0=NewAI_Balanced vs 3x SharpHuman",
                   { BotType::NewAI_Balanced, BotType::SharpHuman, BotType::SharpHuman, BotType::SharpHuman }, 2000);
    run_tournament("4P: Seat0=NewAI_Conservative vs 3x SharpHuman",
                   { BotType::NewAI_Conservative, BotType::SharpHuman, BotType::SharpHuman, BotType::SharpHuman }, 2000);
    run_tournament("4P: Seat0=NewAI_Balanced vs 2x SharpHuman + 1x BluffHuman",
                   { BotType::NewAI_Balanced, BotType::SharpHuman, BotType::SharpHuman, BotType::BluffHuman }, 2000);
    run_tournament("2P: Seat0=NewAI_Balanced vs SharpHuman",
                   { BotType::NewAI_Balanced, BotType::SharpHuman }, 2000);
    return 0;
}