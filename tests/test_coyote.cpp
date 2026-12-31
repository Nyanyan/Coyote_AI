#include "../src/coyote_ai.hpp"
#include <iostream>
#include <cassert>

using namespace coyote;

int main() {
    DeckState deck;
    assert(deck.total() == 36);
    assert(deck.count(CardType::C0) == 4);
    assert(deck.count(CardType::C20) == 1);
    assert(deck.count(CardType::CX2) == 1);
    assert(deck.count(CardType::CMax0) == 1);
    assert(deck.count(CardType::CQuest) == 1);

    // Rulebook example: (20 + 1 - 5 + 2) * 2 = 36
    {
        auto b = evaluate_cards_detailed({ CardType::C20, CardType::C1, CardType::CM5, CardType::C2, CardType::CX2 });
        assert(b.final_total == 36);
    }
    // max->0 removes only ONE copy of max positive card, before x2
    {
        auto b = evaluate_cards_detailed({ CardType::C10, CardType::C10, CardType::C5, CardType::CMax0, CardType::CX2 });
        assert(b.max0_removed_value == 10);
        assert(b.after_max0_sum == 15);
        assert(b.final_total == 30);
    }
    // max->0 with only negative cards does NOT erase -5
    {
        auto b = evaluate_cards_detailed({ CardType::CM5, CardType::CM10, CardType::CMax0 });
        assert(b.max0_removed_value == 0);
        assert(b.final_total == -15);
    }
    // Parser checks
    assert(parse_card_string("20") == CardType::C20);
    assert(parse_card_string(" -5 ") == CardType::CM5);
    assert(parse_card_string("x2") == CardType::CX2);
    assert(parse_card_string("max->0") == CardType::CMax0);
    assert(parse_card_string("max") == CardType::CMax0);
    assert(parse_card_string("?") == CardType::CQuest);

    auto a1 = parse_player_action("15");
    assert(a1.valid && !a1.is_coyote && a1.bid == 15);
    auto a2 = parse_player_action("coyote");
    assert(a2.valid && a2.is_coyote);
    auto a3 = parse_player_action("c");
    assert(a3.valid && a3.is_coyote);
    auto a4 = parse_player_action("0");
    assert(!a4.valid);

    // AI test: visible cards 1, 2, 3 (sum 6), bid 35 -> AI must call Coyote!
    {
        DeckState d;
        d.take(CardType::C1);
        d.take(CardType::C2);
        d.take(CardType::C3);
        std::vector<int> active = { 0, 1, 2, 3 };
        std::vector<std::optional<CardType>> vis = { std::nullopt, CardType::C1, CardType::C2, CardType::C3 };
        std::vector<BidEvent> hist = { { 3, false, 35 } };
        auto res = analyze_and_decide(active, 0, vis, d, hist, 35, AIStyle::Balanced);
        assert(res.valid);
        std::cout << "[Test high bid 35] rec_coyote=" << res.recommended_coyote
                  << " coyote_win=" << res.coyote_win_prob
                  << " E[T]=" << res.expected_total << "\n";
        assert(res.recommended_coyote == true);
    }

    // Bayesian inference test: visible 1, 2, 3, two humans bid 15 and 20 -> P(AI has 20) jumps!
    {
        DeckState d;
        d.take(CardType::C1);
        d.take(CardType::C2);
        d.take(CardType::C3);
        std::vector<int> active = { 0, 1, 2, 3 };
        std::vector<std::optional<CardType>> vis = { std::nullopt, CardType::C1, CardType::C2, CardType::C3 };
        auto prior_res = analyze_and_decide(active, 0, vis, d, {}, 0, AIStyle::Balanced);
        std::vector<BidEvent> hist = { { 1, false, 15 }, { 2, false, 20 } };
        auto post_res = analyze_and_decide(active, 0, vis, d, hist, 20, AIStyle::Balanced);
        std::cout << "[Test Bayes] Prior P(20)=" << prior_res.self_card_posterior[0]
                  << " -> Post P(20)=" << post_res.self_card_posterior[0]
                  << ", E[T]=" << prior_res.expected_total << " -> " << post_res.expected_total << "\n";
        assert(post_res.self_card_posterior[0] > prior_res.self_card_posterior[0] * 2.0);
    }

    // Opening bid test: visible 10, 5, 5 -> safe opening bid >= 1
    {
        DeckState d;
        d.take(CardType::C10);
        d.take(CardType::C5);
        d.take(CardType::C5);
        std::vector<int> active = { 0, 1, 2, 3 };
        std::vector<std::optional<CardType>> vis = { std::nullopt, CardType::C10, CardType::C5, CardType::C5 };
        auto res = analyze_and_decide(active, 0, vis, d, {}, 0, AIStyle::Balanced);
        assert(res.valid && !res.recommended_coyote && res.recommended_bid >= 1);
        std::cout << "[Test opening] E[T]=" << res.expected_total << " rec_bid=" << res.recommended_bid << "\n";
    }

    // '?' card in play test
    {
        DeckState d;
        d.take(CardType::CQuest);
        d.take(CardType::C10);
        d.take(CardType::C5);
        std::vector<int> active = { 0, 1, 2, 3 };
        std::vector<std::optional<CardType>> vis = { std::nullopt, CardType::CQuest, CardType::C10, CardType::C5 };
        auto res = analyze_and_decide(active, 0, vis, d, {}, 0, AIStyle::Balanced);
        assert(res.valid && !res.recommended_coyote && res.recommended_bid >= 1);
        std::cout << "[Test ? card] E[T]=" << res.expected_total << " rec_bid=" << res.recommended_bid << "\n";
    }

    std::cout << "ALL COYOTE CORE & AI TESTS PASSED!\n";
    return 0;
}