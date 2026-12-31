#pragma once

#include <array>
#include <vector>
#include <string>
#include <optional>
#include <algorithm>
#include <cctype>

namespace coyote {

enum class CardType : int {
    C20 = 0,
    C15,
    C10,
    C5,
    C4,
    C3,
    C2,
    C1,
    C0,
    CM5,
    CM10,
    CX2,
    CMax0,
    CQuest,
    Count
};

constexpr int NUM_CARD_TYPES = static_cast<int>(CardType::Count);

struct CardMeta {
    CardType type;
    const char* label;
    int initial_count;
    int numeric_value;
    bool is_special;
};

constexpr std::array<CardMeta, NUM_CARD_TYPES> CARD_META = {{
    { CardType::C20,    "20",     1,  20, false },
    { CardType::C15,    "15",     2,  15, false },
    { CardType::C10,    "10",     3,  10, false },
    { CardType::C5,     "5",      4,   5, false },
    { CardType::C4,     "4",      4,   4, false },
    { CardType::C3,     "3",      4,   3, false },
    { CardType::C2,     "2",      4,   2, false },
    { CardType::C1,     "1",      4,   1, false },
    { CardType::C0,     "0",      4,   0, false },
    { CardType::CM5,    "-5",     2,  -5, false },
    { CardType::CM10,   "-10",    1, -10, false },
    { CardType::CX2,    "x2",     1,   0, true  },
    { CardType::CMax0,  "max->0", 1,   0, true  },
    { CardType::CQuest, "?",      1,   0, true  },
}};

constexpr int FULL_DECK_SIZE = 36;

inline const CardMeta& card_meta(CardType t) {
    return CARD_META[static_cast<int>(t)];
}

inline const char* card_label(CardType t) {
    return CARD_META[static_cast<int>(t)].label;
}

struct DeckState {
    std::array<int, NUM_CARD_TYPES> counts{};

    DeckState() { reset(); }

    void reset() {
        for (int i = 0; i < NUM_CARD_TYPES; ++i) {
            counts[i] = CARD_META[i].initial_count;
        }
    }

    int total() const {
        int s = 0;
        for (int c : counts) s += c;
        return s;
    }

    int count(CardType t) const {
        return counts[static_cast<int>(t)];
    }

    bool can_take(CardType t) const {
        return counts[static_cast<int>(t)] > 0;
    }

    bool take(CardType t) {
        int idx = static_cast<int>(t);
        if (counts[idx] <= 0) return false;
        counts[idx]--;
        return true;
    }

    void put_back(CardType t) {
        int idx = static_cast<int>(t);
        if (counts[idx] < CARD_META[idx].initial_count) {
            counts[idx]++;
        }
    }

    void adjust(CardType t, int delta) {
        int idx = static_cast<int>(t);
        counts[idx] = std::clamp(counts[idx] + delta, 0, CARD_META[idx].initial_count);
    }
};

struct EvalBreakdown {
    int base_sum = 0;
    bool has_max0 = false;
    int max0_removed_value = 0;
    int after_max0_sum = 0;
    bool has_x2 = false;
    int final_total = 0;
};

// Evaluates a list of cards in play (including any card drawn by '?'; CardType::CQuest itself is ignored).
inline EvalBreakdown evaluate_cards_detailed(const std::vector<CardType>& cards) {
    EvalBreakdown res;
    int max_pos = 0;
    int x2_count = 0;

    for (CardType c : cards) {
        if (c == CardType::CQuest) continue;
        if (c == CardType::CMax0) {
            res.has_max0 = true;
        } else if (c == CardType::CX2) {
            res.has_x2 = true;
            x2_count++;
        } else {
            int v = card_meta(c).numeric_value;
            res.base_sum += v;
            if (v > max_pos) {
                max_pos = v;
            }
        }
    }

    res.after_max0_sum = res.base_sum;
    if (res.has_max0 && max_pos > 0) {
        res.max0_removed_value = max_pos;
        res.after_max0_sum -= max_pos;
    }

    res.final_total = res.after_max0_sum;
    for (int i = 0; i < x2_count; ++i) {
        res.final_total *= 2;
    }
    return res;
}

inline int evaluate_cards(const std::vector<CardType>& cards) {
    return evaluate_cards_detailed(cards).final_total;
}

inline std::string trim_lower_ascii(const std::string& raw) {
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
    std::string out;
    out.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        unsigned char ch = static_cast<unsigned char>(raw[i]);
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

inline std::optional<CardType> parse_card_string(const std::string& raw) {
    std::string s = trim_lower_ascii(raw);
    if (s.empty()) return std::nullopt;

    if (s == "20") return CardType::C20;
    if (s == "15") return CardType::C15;
    if (s == "10") return CardType::C10;
    if (s == "5")  return CardType::C5;
    if (s == "4")  return CardType::C4;
    if (s == "3")  return CardType::C3;
    if (s == "2")  return CardType::C2;
    if (s == "1")  return CardType::C1;
    if (s == "0")  return CardType::C0;
    if (s == "-5") return CardType::CM5;
    if (s == "-10") return CardType::CM10;

    if (s == "x2" || s == "*2" || s == "2x" || s == "x") {
        return CardType::CX2;
    }
    if (s == "max->0" || s == "max" || s == "max0" || s == "m" || s == "max-0" || s == "max=0") {
        return CardType::CMax0;
    }
    if (s == "?" || s == "q" || s == "quest") {
        return CardType::CQuest;
    }
    return std::nullopt;
}

struct ParsedAction {
    bool valid = false;
    bool is_coyote = false;
    int bid = 0;
};

inline ParsedAction parse_player_action(const std::string& raw) {
    std::string s = trim_lower_ascii(raw);
    if (s.empty()) return {};

    if (s == "c" || s == "co" || s == "coyote" || s == "coyote!") {
        return { true, true, 0 };
    }

    size_t idx = 0;
    if (s[0] == '+') idx = 1;
    if (idx >= s.size()) return {};
    int val = 0;
    for (; idx < s.size(); ++idx) {
        if (s[idx] < '0' || s[idx] > '9') return {};
        val = val * 10 + (s[idx] - '0');
        if (val > 999) return {};
    }
    if (val < 1) return {};
    return { true, false, val };
}

} // namespace coyote