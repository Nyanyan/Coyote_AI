# include <Siv3D.hpp> // Siv3D v0.6.15
# include "coyote_ai.hpp"
# include <random>

using namespace coyote;

namespace {

struct Player {
    TextEditState name_edit;
    bool is_ai = false;
    int lives = 3;
    std::optional<CardType> card;          // Visible card for Human; hidden (nullopt) for AI during Setup & Bidding
    std::optional<CardType> revealed_card; // Entered in Reveal phase for AI players
    std::optional<int> last_bid;
    bool called_coyote = false;

    String display_name(int idx) const {
        String s = name_edit.text.trimmed();
        if (!s.isEmpty()) return s;
        return is_ai ? (U"AI " + Format(idx + 1)) : (U"Player " + Format(idx + 1));
    }
};

enum class Phase {
    Setup,
    Bidding,
    Reveal
};

// Convert full-width ASCII / Japanese digits & symbols to UTF-8 ASCII for core parsers
std::string normalize_input_to_utf8(const String& s) {
    std::string out;
    for (char32 ch : s) {
        if (ch >= U'０' && ch <= U'９') {
            out.push_back(static_cast<char>('0' + (ch - U'０')));
        } else if (ch >= U'Ａ' && ch <= U'Ｚ') {
            out.push_back(static_cast<char>('a' + (ch - U'Ａ')));
        } else if (ch >= U'ａ' && ch <= U'ｚ') {
            out.push_back(static_cast<char>('a' + (ch - U'ａ')));
        } else if (ch == U'－' || ch == U'ー' || ch == U'−') {
            out.push_back('-');
        } else if (ch == U'？') {
            out.push_back('?');
        } else if (ch == U'×') {
            out.push_back('x');
        } else if (ch == U'＞') {
            out.push_back('>');
        } else if (ch < 128) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

ParsedAction parse_action_siv3d(const String& raw) {
    String trimmed = raw.trimmed();
    if (trimmed == U"コヨーテ" || trimmed == U"こよーて" || trimmed == U"コヨーテ！" || trimmed == U"こよーて！") {
        return { true, true, 0 };
    }
    return parse_player_action(normalize_input_to_utf8(trimmed));
}

std::optional<CardType> parse_card_siv3d(const String& raw) {
    String trimmed = raw.trimmed();
    if (trimmed == U"酋長" || trimmed == U"×2" || trimmed == U"×２") return CardType::CX2;
    if (trimmed == U"キツネ" || trimmed == U"きつね") return CardType::CMax0;
    if (trimmed == U"ほらあな" || trimmed == U"洞穴") return CardType::CQuest;
    return parse_card_string(normalize_input_to_utf8(trimmed));
}

String card_label_u32(CardType t) {
    return Unicode::FromUTF8(card_label(t));
}

Color card_color(CardType t) {
    switch (t) {
    case CardType::C20:    return Color(215, 145, 30);
    case CardType::C15:    return Color(200, 125, 35);
    case CardType::C10:    return Color(185, 110, 40);
    case CardType::C5:
    case CardType::C4:
    case CardType::C3:
    case CardType::C2:
    case CardType::C1:     return Color(58, 130, 125);
    case CardType::C0:     return Color(90, 102, 120);
    case CardType::CM5:
    case CardType::CM10:   return Color(185, 62, 68);
    case CardType::CX2:    return Color(145, 78, 195);
    case CardType::CMax0:  return Color(190, 88, 145);
    case CardType::CQuest: return Color(55, 125, 195);
    default:               return Color(100, 100, 100);
    }
}

bool draw_button(const RectF& rect, const Font& font, const String& text,
                 const ColorF& bg, const ColorF& hoverBg,
                 const ColorF& textColor = ColorF(Palette::White), bool enabled = true, double fontSize = 16)
{
    bool hovered = enabled && rect.mouseOver();
    ColorF fill = enabled ? (hovered ? hoverBg : bg) : ColorF(0.22, 0.24, 0.28);
    rect.rounded(7).draw(fill);
    rect.rounded(7).drawFrame(1.2, 0, enabled ? ColorF(1.0, 1.0, 1.0, hovered ? 0.45 : 0.18) : ColorF(1.0, 1.0, 1.0, 0.08));
    font(text).drawAt(fontSize, rect.center(), enabled ? textColor : ColorF(0.55, 0.58, 0.62));
    if (hovered) {
        Cursor::RequestStyle(CursorStyle::Hand);
    }
    return enabled && rect.leftClicked();
}

// Single-line SimpleGUI::TextBox with reliable Enter detection (captures active state BEFORE TextBox clears it on Enter,
// and ignores Enter while Japanese IME composition is active).
bool draw_textbox_with_enter(TextEditState& state, const Vec2& pos, double width, size_t maxChars) {
    const bool wasActive = state.active;
    const bool imeEmpty = TextInput::GetEditingText().isEmpty();
    SimpleGUI::TextBox(state, pos, width, maxChars);
    return wasActive && imeEmpty && KeyEnter.down();
}

Player make_player(const String& name, bool is_ai) {
    Player p;
    p.name_edit = TextEditState{ name };
    p.is_ai = is_ai;
    p.lives = 3;
    return p;
}

String json_escape(const String& s) {
    String out;
    out.reserve(s.size() + 8);
    for (char32 ch : s) {
        if (ch == U'"') out += U"\\\"";
        else if (ch == U'\\') out += U"\\\\";
        else if (ch == U'\n') out += U"\\n";
        else if (ch == U'\r') out += U"\\r";
        else if (ch == U'\t') out += U"\\t";
        else out.push_back(ch);
    }
    return out;
}

struct TurnLogEntry {
    int player_idx = 0;
    String player_name;
    bool is_ai = false;
    bool is_coyote = false;
    int bid = 0;
    int prev_bid = 0;
    bool has_ai_diag = false;
    double expected_total = 0.0;
    double coyote_win_prob = 0.0;
    std::vector<std::pair<String, double>> top_self_posterior;
    std::vector<BidCandidate> top_candidates;
    std::vector<std::pair<String, std::array<double, NUM_ARCHETYPES>>> opp_arch_weights;
};

} // namespace

void Main() {
    Window::SetTitle(U"Coyote AI - Real-World Tabletop Assistant");
    Window::Resize(1280, 800);
    Scene::SetBackground(ColorF(0.10, 0.12, 0.16));

    const Font fontTitle{ FontMethod::MSDF, 28, Typeface::CJK_Regular_JP };
    const Font fontBold{ FontMethod::MSDF, 22, Typeface::CJK_Regular_JP };
    const Font fontReg{ FontMethod::MSDF, 18, Typeface::CJK_Regular_JP };
    const Font fontSmall{ FontMethod::MSDF, 14, Typeface::CJK_Regular_JP };

    // Game state
    DeckState deck;
    Array<Player> players = {
        make_player(U"AI", true),
        make_player(U"Player 1", false),
        make_player(U"Player 2", false),
        make_player(U"Player 3", false)
    };

    Phase phase = Phase::Setup;
    int round_number = 1;
    int selected_player_idx = 1; // Selected human player in Setup
    AIStyle ai_style = AIStyle::Balanced;
    bool solo_app_mode = false; // Default OFF: real-world tabletop assistant mode
    bool show_ai_thinking = true;
    bool auto_confirm_ai = false;

    // Bidding state
    int current_turn_idx = 0;
    int current_bid = 0;
    int last_bidder_idx = -1;
    int challenger_idx = -1;
    std::vector<BidEvent> bid_history;
    std::vector<TurnLogEntry> round_turn_logs;
    AIAnalysis latest_ai;
    OpponentTracker opponent_tracker;
    DeckState deck_before_round;

    const FilePath log_dir = FileSystem::ParentPath(FileSystem::ModulePath()) + U"logs/";
    const FilePath log_path = log_dir + U"match_log.jsonl";
    FileSystem::CreateDirectories(log_dir);

    // Reveal state
    std::optional<CardType> revealed_quest_card;

    // TextBox input states
    TextEditState setup_card_input;
    TextEditState bid_input;
    TextEditState reveal_input;
    String status_message = U"各人間プレイヤーのカードを入力してください (例: 10, -5, x2, max, ?)";
    bool status_is_error = false;

    std::mt19937 rng{ std::random_device{}() };

    auto set_status = [&](const String& msg, bool err = false) {
        status_message = msg;
        status_is_error = err;
    };

    auto any_name_editing = [&]() -> bool {
        for (const auto& p : players) {
            if (p.name_edit.active) return true;
        }
        return false;
    };

    auto get_active_indices = [&]() -> std::vector<int> {
        std::vector<int> act;
        for (int i = 0; i < static_cast<int>(players.size()); ++i) {
            if (players[i].lives > 0) act.push_back(i);
        }
        return act;
    };

    // Whether player `idx`'s card should be hidden on screen (prevents human peeking in solo_app_mode!)
    auto should_hide_card_on_screen = [&](int idx) -> bool {
        if (idx < 0 || idx >= static_cast<int>(players.size())) return true;
        const auto& p = players[idx];
        if (p.lives <= 0) return false;
        if (!solo_app_mode) {
            // Tabletop assistant mode: AI card is hidden until Reveal; human cards are visible
            return p.is_ai && !(phase == Phase::Reveal && p.revealed_card.has_value());
        }
        // App-only play mode:
        if (phase == Phase::Reveal) return false; // All cards revealed!
        if (phase == Phase::Setup) return true;   // Not dealt yet
        int active_humans = 0;
        for (const auto& pl : players) {
            if (pl.lives > 0 && !pl.is_ai) active_humans++;
        }
        if (active_humans == 0) return false; // All-AI spectator mode: show all cards!
        if (active_humans == 1) return !p.is_ai; // Solo human vs AI(s): hide human's own card, show AI cards!
        // Multi-human hot-seat: hide current human's card on their turn, hide all human cards on AI's turn
        if (current_turn_idx >= 0 && current_turn_idx < static_cast<int>(players.size()) && !players[current_turn_idx].is_ai) {
            return idx == current_turn_idx;
        }
        return !p.is_ai;
    };

    // Remaining deck after subtracting cards currently visible on screen (never leaks hidden cards!)
    auto get_deck_after_assigned = [&]() -> DeckState {
        DeckState rem = deck;
        for (int i = 0; i < static_cast<int>(players.size()); ++i) {
            const auto& p = players[i];
            if (p.lives <= 0) continue;
            if (!solo_app_mode) {
                if (!p.is_ai && p.card.has_value()) {
                    rem.take(*p.card);
                }
                if (phase == Phase::Reveal && p.is_ai && p.revealed_card.has_value()) {
                    rem.take(*p.revealed_card);
                }
            } else {
                // Only subtract cards that are currently visible on screen (or all cards in Reveal)
                if (!should_hide_card_on_screen(i) && p.card.has_value()) {
                    rem.take(*p.card);
                }
            }
        }
        if (phase == Phase::Reveal && revealed_quest_card.has_value()) {
            rem.take(*revealed_quest_card);
        }
        return rem;
    };

    auto find_next_active = [&](int from_idx) -> int {
        const int n = static_cast<int>(players.size());
        for (int step = 1; step <= n; ++step) {
            int idx = (from_idx + step) % n;
            if (players[idx].lives > 0) return idx;
        }
        return from_idx;
    };

    auto select_next_unassigned_human = [&]() {
        const int n = static_cast<int>(players.size());
        for (int i = 0; i < n; ++i) {
            int idx = (selected_player_idx + 1 + i) % n;
            if (!players[idx].is_ai && players[idx].lives > 0 && !players[idx].card.has_value()) {
                selected_player_idx = idx;
                return;
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!players[i].is_ai && players[i].lives > 0) {
                selected_player_idx = i;
                return;
            }
        }
        selected_player_idx = -1;
    };

    auto select_human_for_card = [&](int idx) {
        if (idx < 0 || idx >= static_cast<int>(players.size())) return;
        if (players[idx].is_ai || players[idx].lives <= 0) return;
        selected_player_idx = idx;
        for (auto& pl : players) pl.name_edit.active = false;
        setup_card_input.active = true;
    };

    auto all_active_humans_have_cards = [&]() -> bool {
        int active_count = 0;
        for (const auto& p : players) {
            if (p.lives <= 0) continue;
            active_count++;
            if (!p.is_ai && !p.card.has_value()) return false;
        }
        return active_count >= 2;
    };

    auto find_next_unrevealed_ai = [&]() -> int {
        for (int i = 0; i < static_cast<int>(players.size()); ++i) {
            if (players[i].lives > 0 && players[i].is_ai && !players[i].revealed_card.has_value()) {
                return i;
            }
        }
        return -1;
    };

    auto any_quest_in_play_reveal = [&]() -> bool {
        for (const auto& p : players) {
            if (p.lives <= 0) continue;
            if (!p.is_ai && p.card == CardType::CQuest) return true;
            if (p.is_ai && p.revealed_card == CardType::CQuest) return true;
        }
        return false;
    };

    auto recompute_ai_analysis = [&]() {
        latest_ai = AIAnalysis{};
        std::vector<int> act = get_active_indices();
        // Analyze from current AI turn's perspective (or first active AI if currently a human's turn)
        int target_ai_pid = -1;
        if (current_turn_idx >= 0 && current_turn_idx < static_cast<int>(players.size())
            && players[current_turn_idx].is_ai && players[current_turn_idx].lives > 0) {
            target_ai_pid = current_turn_idx;
        } else {
            for (int pid : act) {
                if (players[pid].is_ai) { target_ai_pid = pid; break; }
            }
        }
        if (target_ai_pid < 0) return;

        int ai_active_pos = -1;
        std::vector<std::optional<CardType>> vis(act.size(), std::nullopt);
        DeckState rem_for_ai = deck;
        for (int i = 0; i < static_cast<int>(act.size()); ++i) {
            int pid = act[i];
            if (pid == target_ai_pid) {
                ai_active_pos = i;
            } else if (solo_app_mode || !players[pid].is_ai) {
                vis[i] = players[pid].card;
                if (vis[i].has_value()) rem_for_ai.take(*vis[i]);
            }
            // Note: in tabletop mode, other AIs' cards are hidden (nullopt); in solo_app_mode, AI sees all other players' cards!
        }
        if (ai_active_pos < 0) return;

        std::vector<int> act_lives;
        act_lives.reserve(act.size());
        for (int pid : act) act_lives.push_back(players[pid].lives);
        latest_ai = analyze_and_decide(act, ai_active_pos, vis, rem_for_ai, bid_history, current_bid, ai_style, act_lives, &opponent_tracker);
    };

    auto apply_bid_or_coyote = [&](int pid, bool is_coyote, int bid_val) {
        {
            TurnLogEntry tle;
            tle.player_idx = pid;
            tle.player_name = players[pid].display_name(pid);
            tle.is_ai = players[pid].is_ai;
            tle.is_coyote = is_coyote;
            tle.bid = is_coyote ? current_bid : bid_val;
            tle.prev_bid = current_bid;
            if (players[pid].is_ai && latest_ai.valid) {
                tle.has_ai_diag = true;
                tle.expected_total = latest_ai.expected_total;
                tle.coyote_win_prob = latest_ai.coyote_win_prob;
                std::vector<std::pair<int, double>> cp;
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    if (latest_ai.self_card_posterior[c] > 0.001) cp.push_back({ c, latest_ai.self_card_posterior[c] });
                }
                std::sort(cp.begin(), cp.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                for (size_t k = 0; k < std::min<size_t>(5, cp.size()); ++k) {
                    tle.top_self_posterior.push_back({ card_label_u32(static_cast<CardType>(cp[k].first)), cp[k].second });
                }
                for (size_t k = 0; k < std::min<size_t>(5, latest_ai.candidates.size()); ++k) {
                    tle.top_candidates.push_back(latest_ai.candidates[k]);
                }
                for (int i = 0; i < static_cast<int>(players.size()); ++i) {
                    if (i != pid && players[i].lives > 0) {
                        tle.opp_arch_weights.push_back({ players[i].display_name(i), opponent_tracker.get_weights(i) });
                    }
                }
            }
            round_turn_logs.push_back(std::move(tle));
        }
        if (is_coyote) {
            bid_history.push_back({ pid, true, current_bid });
            players[pid].called_coyote = true;
            challenger_idx = pid;
            phase = Phase::Reveal;
            for (auto& p : players) p.revealed_card = std::nullopt;
            revealed_quest_card = std::nullopt;
            if (solo_app_mode) {
                bool has_q = false;
                DeckState undealt = deck;
                for (auto& p : players) {
                    if (p.lives <= 0) continue;
                    if (p.is_ai && p.card.has_value()) p.revealed_card = p.card;
                    if (p.card.has_value()) {
                        undealt.take(*p.card);
                        if (*p.card == CardType::CQuest) has_q = true;
                    }
                }
                if (has_q) {
                    DeckState full_deck;
                    DeckState discard_pool;
                    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                        discard_pool.counts[c] = std::max(0, full_deck.counts[c] - deck.counts[c]);
                    }
                    const DeckState& src = (undealt.total() > 0) ? undealt
                                         : (discard_pool.total() > 0 ? discard_pool : full_deck);
                    std::vector<CardType> qbag;
                    for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                        for (int k = 0; k < src.counts[c]; ++k) qbag.push_back(static_cast<CardType>(c));
                    }
                    if (!qbag.empty()) {
                        revealed_quest_card = qbag[rng() % qbag.size()];
                    }
                }
                reveal_input.clear();
                reveal_input.active = false;
                set_status(players[pid].display_name(pid) + U" が「コヨーテ！」と宣言しました！結果を確認して Enter で次へ。");
            } else {
                reveal_input.clear();
                reveal_input.active = true;
                set_status(players[pid].display_name(pid) + U" が「コヨーテ！」と宣言しました。答え合わせしてください。");
            }
        } else {
            bid_history.push_back({ pid, false, bid_val });
            current_bid = bid_val;
            last_bidder_idx = pid;
            players[pid].last_bid = bid_val;
            current_turn_idx = find_next_active(pid);
            bid_input.clear();
            recompute_ai_analysis();
            if (players[current_turn_idx].is_ai) {
                bid_input.active = false;
                set_status(players[current_turn_idx].display_name(current_turn_idx) + U" (AI) の番です。Enter またはボタンで宣言を確定できます。");
            } else {
                bid_input.active = true;
                set_status(players[current_turn_idx].display_name(current_turn_idx) + U" の番: 数値(>" + Format(current_bid) + U") または coyote/c を入力して Enter");
            }
        }
    };

    auto assign_card_to_selected = [&](CardType c) {
        if (selected_player_idx < 0 || selected_player_idx >= static_cast<int>(players.size())) return;
        auto& p = players[selected_player_idx];
        if (p.is_ai || p.lives <= 0) {
            set_status(U"人間プレイヤーを選択してからカードを入力してください。", true);
            return;
        }
        DeckState rem = get_deck_after_assigned();
        if (p.card.has_value()) rem.put_back(*p.card);
        if (!rem.can_take(c)) {
            set_status(U"カード [" + card_label_u32(c) + U"] は残り山札にありません。必要なら山札リセットしてください。", true);
            return;
        }
        p.card = c;
        setup_card_input.clear();
        set_status(p.display_name(selected_player_idx) + U" に [" + card_label_u32(c) + U"] を設定しました。");
        select_next_unassigned_human();
        setup_card_input.active = true;
    };

    auto start_round = [&]() {
        auto act = get_active_indices();
        if (act.size() < 2) {
            set_status(U"参加中のプレイヤーが2人以上必要です。ライフを回復してください。", true);
            return;
        }
        if (solo_app_mode) {
            if (deck.total() < static_cast<int>(act.size())) {
                deck.reset();
            }
            for (auto& p : players) p.card = std::nullopt;
            std::vector<CardType> bag;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                for (int k = 0; k < deck.counts[c]; ++k) bag.push_back(static_cast<CardType>(c));
            }
            std::shuffle(bag.begin(), bag.end(), rng);
            for (size_t i = 0; i < act.size() && i < bag.size(); ++i) {
                players[act[i]].card = bag[i];
            }
        } else {
            if (!all_active_humans_have_cards()) {
                set_status(U"参加中の全人間プレイヤーにカードを設定してください (2人以上必要)。", true);
                return;
            }
        }
        deck_before_round = deck;
        phase = Phase::Bidding;
        current_turn_idx = act.empty() ? 0 : act[0];
        current_bid = 0;
        last_bidder_idx = -1;
        challenger_idx = -1;
        bid_history.clear();
        round_turn_logs.clear();
        for (auto& p : players) {
            p.name_edit.active = false;
            p.last_bid = std::nullopt;
            p.called_coyote = false;
            p.revealed_card = std::nullopt;
        }
        recompute_ai_analysis();
        bid_input.clear();
        if (players[current_turn_idx].is_ai) {
            bid_input.active = false;
            set_status(players[current_turn_idx].display_name(current_turn_idx) + U" (AI) が先手です。Enter またはボタンで宣言を確定してください。");
        } else {
            bid_input.active = true;
            set_status(players[current_turn_idx].display_name(current_turn_idx) + U" の番 (先手): 1以上の整数を入力して Enter");
        }
    };

    auto undo_last_bid = [&]() {
        if (bid_history.empty()) return;
        bid_history.pop_back();
        if (!round_turn_logs.empty()) round_turn_logs.pop_back();
        current_bid = 0;
        last_bidder_idx = -1;
        for (auto& p : players) {
            p.last_bid = std::nullopt;
            p.called_coyote = false;
            p.revealed_card = std::nullopt;
        }
        for (const auto& ev : bid_history) {
            if (!ev.is_coyote) {
                current_bid = ev.bid;
                last_bidder_idx = ev.player_idx;
                players[ev.player_idx].last_bid = ev.bid;
            }
        }
        if (bid_history.empty()) {
            auto act = get_active_indices();
            current_turn_idx = act.empty() ? 0 : act[0];
        } else {
            current_turn_idx = find_next_active(bid_history.back().player_idx);
        }
        phase = Phase::Bidding;
        challenger_idx = -1;
        recompute_ai_analysis();
        bid_input.clear();
        bid_input.active = !players[current_turn_idx].is_ai;
        set_status(U"直前の宣言を取り消しました。");
    };

    setup_card_input.active = true;

    while (System::Update()) {
        const double W = Scene::Width();
        const double H = Scene::Height();

        // Auto-confirm AI if toggle is enabled during Bidding
        if (phase == Phase::Bidding && auto_confirm_ai && players[current_turn_idx].is_ai && latest_ai.valid) {
            apply_bid_or_coyote(current_turn_idx, latest_ai.recommended_coyote, latest_ai.recommended_bid);
        }

        // =========================================================================
        // TOP HEADER BAR
        // =========================================================================
        RectF(0, 0, W, 56).draw(ColorF(0.07, 0.08, 0.11));
        Line(0, 56, W, 56).draw(1.5, ColorF(0.25, 0.30, 0.38));

        fontTitle(U"COYOTE AI").draw(22, Vec2(18, 12), ColorF(0.96, 0.78, 0.32));
        fontReg(U"Round " + Format(round_number)).draw(16, Vec2(165, 18), ColorF(0.75, 0.80, 0.88));

        auto draw_phase_pill = [&](double x, const String& label, bool active) {
            RectF r(x, 12, 118, 32);
            r.rounded(16).draw(active ? ColorF(0.22, 0.48, 0.72) : ColorF(0.15, 0.17, 0.22));
            fontSmall(label).drawAt(13, r.center(), active ? ColorF(Palette::White) : ColorF(0.55, 0.60, 0.68));
        };
        draw_phase_pill(260, U"1. カード設定", phase == Phase::Setup);
        draw_phase_pill(386, U"2. 宣言フェーズ", phase == Phase::Bidding);
        draw_phase_pill(512, U"3. 答え合わせ", phase == Phase::Reveal);

        if (draw_button(RectF(638, 11, 136, 34), fontSmall,
                        solo_app_mode ? U"アプリ対戦: ON" : U"アプリ対戦: OFF",
                        solo_app_mode ? ColorF(0.18, 0.52, 0.68) : ColorF(0.24, 0.26, 0.32),
                        solo_app_mode ? ColorF(0.24, 0.64, 0.82) : ColorF(0.34, 0.36, 0.44),
                        ColorF(Palette::White), phase == Phase::Setup, 13)) {
            solo_app_mode = !solo_app_mode;
            for (auto& p : players) {
                p.card = std::nullopt;
                p.revealed_card = std::nullopt;
            }
            if (solo_app_mode) {
                show_ai_thinking = false;
                setup_card_input.active = false;
                set_status(U"アプリ単体対戦モード ON: 自動配牌で対戦できます (思考表示はネタバレ防止でOFF)。");
            } else {
                show_ai_thinking = true;
                select_next_unassigned_human();
                setup_card_input.active = true;
                set_status(U"リアル対戦アシストモード (デフォルト) に戻しました。");
            }
        }

        String styleLabel = (ai_style == AIStyle::Conservative) ? U"AI方針: 堅実"
                          : (ai_style == AIStyle::Balanced)     ? U"AI方針: 最適"
                                                                : U"AI方針: 強気";
        if (draw_button(RectF(782, 11, 118, 34), fontSmall, styleLabel,
                        ColorF(0.22, 0.26, 0.35), ColorF(0.30, 0.35, 0.46), ColorF(Palette::White), true, 13)) {
            ai_style = static_cast<AIStyle>((static_cast<int>(ai_style) + 1) % 3);
            if (phase == Phase::Bidding) recompute_ai_analysis();
        }

        if (draw_button(RectF(908, 11, 136, 34), fontSmall,
                        show_ai_thinking ? U"AI思考表示: ON" : U"AI思考表示: OFF",
                        show_ai_thinking ? ColorF(0.18, 0.46, 0.40) : ColorF(0.25, 0.25, 0.30),
                        show_ai_thinking ? ColorF(0.24, 0.56, 0.48) : ColorF(0.34, 0.34, 0.40),
                        ColorF(Palette::White), true, 13)) {
            show_ai_thinking = !show_ai_thinking;
        }

        DeckState remDeckNow = get_deck_after_assigned();
        if (draw_button(RectF(1052, 11, 212, 34), fontSmall,
                        U"山札リセット (残 " + Format(remDeckNow.total()) + U"/36)",
                        ColorF(0.62, 0.34, 0.16), ColorF(0.75, 0.42, 0.20), ColorF(Palette::White), true, 13)) {
            deck.reset();
            if (phase == Phase::Bidding) recompute_ai_analysis();
            set_status(U"山札を初期状態 (36枚) にリセットしました。");
        }

        // =========================================================================
        // LEFT PANEL: PLAYERS, AI/HUMAN TOGGLE, NAME EDIT & LIVES (x: 16..420)
        // =========================================================================
        const RectF leftPanel(16, 68, 404, H - 84);
        leftPanel.rounded(10).draw(ColorF(0.13, 0.15, 0.20));
        leftPanel.rounded(10).drawFrame(1, 0, ColorF(0.24, 0.28, 0.35));

        fontBold(U"プレイヤー (" + Format(players.size()) + U"人)").draw(18, Vec2(leftPanel.x + 14, leftPanel.y + 12), ColorF(Palette::White));

        bool canEditPlayers = (phase == Phase::Setup);
        if (draw_button(RectF(leftPanel.x + 195, leftPanel.y + 10, 44, 28), fontSmall, U"-人",
                        ColorF(0.38, 0.22, 0.24), ColorF(0.50, 0.28, 0.30), ColorF(Palette::White),
                        canEditPlayers && players.size() > 2, 13)) {
            players.pop_back();
            if (selected_player_idx >= static_cast<int>(players.size())) select_next_unassigned_human();
            set_status(U"プレイヤー人数を " + Format(players.size()) + U"人 に変更しました。");
        }
        if (draw_button(RectF(leftPanel.x + 244, leftPanel.y + 10, 44, 28), fontSmall, U"+人",
                        ColorF(0.18, 0.42, 0.32), ColorF(0.24, 0.54, 0.40), ColorF(Palette::White),
                        canEditPlayers && players.size() < 10, 13)) {
            int num = static_cast<int>(players.size());
            players.push_back(make_player(U"Player " + Format(num), false));
            if (selected_player_idx < 0 || selected_player_idx >= static_cast<int>(players.size())
                || players[selected_player_idx].is_ai || players[selected_player_idx].lives <= 0) {
                selected_player_idx = static_cast<int>(players.size()) - 1;
            }
            set_status(U"プレイヤー人数を " + Format(players.size()) + U"人 に変更しました。");
        }
        if (draw_button(RectF(leftPanel.x + 294, leftPanel.y + 10, 98, 28), fontSmall, U"ライフ全回復",
                        ColorF(0.24, 0.28, 0.38), ColorF(0.32, 0.38, 0.50), ColorF(Palette::White), canEditPlayers, 12)) {
            for (auto& p : players) p.lives = 3;
            opponent_tracker.reset();
            set_status(U"全員のライフとAIの相手学習履歴をリセットしました。");
        }

        const double rowStartY = leftPanel.y + 48;
        const double availH = leftPanel.h - 58;
        const double rowH = std::min(74.0, (availH - 5.0 * (players.size() - 1)) / std::max<size_t>(1, players.size()));

        for (int i = 0; i < static_cast<int>(players.size()); ++i) {
            auto& p = players[i];
            RectF row(leftPanel.x + 10, rowStartY + i * (rowH + 5), leftPanel.w - 20, rowH);
            bool alive = (p.lives > 0);
            bool isTurn = (phase == Phase::Bidding && current_turn_idx == i);
            bool isSelected = (phase == Phase::Setup && !solo_app_mode && selected_player_idx == i && !p.is_ai);

            ColorF rowBg = !alive ? ColorF(0.11, 0.12, 0.14)
                         : isTurn ? ColorF(0.19, 0.28, 0.40)
                         : isSelected ? ColorF(0.22, 0.26, 0.34)
                         : ColorF(0.16, 0.19, 0.25);
            row.rounded(8).draw(rowBg);

            ColorF borderCol = isTurn ? ColorF(0.98, 0.80, 0.28)
                             : isSelected ? ColorF(0.42, 0.78, 0.96)
                             : ColorF(0.26, 0.30, 0.38);
            row.rounded(8).drawFrame(isTurn || isSelected ? 2.2 : 1.0, 0, borderCol);

            // Independent per-player AI / Human toggle button!
            RectF roleBtn(row.x + 8, row.y + 7, 48, 28);
            if (draw_button(roleBtn, fontSmall, p.is_ai ? U"AI" : U"人間",
                            p.is_ai ? ColorF(0.84, 0.60, 0.14) : ColorF(0.24, 0.38, 0.56),
                            p.is_ai ? ColorF(0.94, 0.70, 0.22) : ColorF(0.32, 0.48, 0.70),
                            ColorF(Palette::White), canEditPlayers, 13)) {
                p.is_ai = !p.is_ai;
                p.card = std::nullopt;
                p.revealed_card = std::nullopt;
                // Update default name only if it was still a generic default
                String curN = p.name_edit.text.trimmed();
                if (p.is_ai && curN.starts_with(U"Player")) {
                    p.name_edit.text = U"AI " + Format(i + 1);
                } else if (!p.is_ai && curN.starts_with(U"AI")) {
                    p.name_edit.text = U"Player " + Format(i + 1);
                }
                select_next_unassigned_human();
                set_status(p.display_name(i) + U" を " + (p.is_ai ? U"AI" : U"人間") + U" に変更しました。");
            }

            // Player name: editable TextBox in Setup, static label in Bidding/Reveal
            RectF nameBoxRect(row.x + 62, row.y + 5, 148, 36);
            if (phase == Phase::Setup) {
                const bool nameWasActive = p.name_edit.active;
                const bool imeEmpty = TextInput::GetEditingText().isEmpty();
                SimpleGUI::TextBox(p.name_edit, nameBoxRect.pos, nameBoxRect.w, 14);
                if (nameWasActive && imeEmpty && KeyEnter.down()) {
                    p.name_edit.active = false;
                }
            } else {
                String dispName = p.display_name(i);
                fontReg(dispName).draw(16, Vec2(row.x + 64, row.y + 8), alive ? ColorF(Palette::White) : ColorF(0.45, 0.48, 0.52));
            }

            // Bottom row: Lives + -/+ + Order swap / Card Select (or Last Bid)
            String hearts;
            for (int h = 0; h < p.lives; ++h) hearts += U"♥";
            if (p.lives == 0) hearts = U"脱落";
            fontSmall(hearts).draw(13, Vec2(row.x + 10, row.y + rowH - 22),
                                   alive ? ColorF(0.95, 0.42, 0.48) : ColorF(0.55, 0.55, 0.60));

            RectF minusBtn(row.x + 82, row.y + rowH - 24, 20, 18);
            RectF plusBtn(row.x + 105, row.y + rowH - 24, 20, 18);
            bool clickedControl = roleBtn.mouseOver() || nameBoxRect.mouseOver() || minusBtn.mouseOver() || plusBtn.mouseOver();

            if (draw_button(minusBtn, fontSmall, U"-",
                            ColorF(0.24, 0.26, 0.32), ColorF(0.36, 0.38, 0.45), ColorF(Palette::White), p.lives > 0, 12)) {
                p.lives--;
                if (p.lives == 0) {
                    p.card = std::nullopt;
                    if (selected_player_idx == i) select_next_unassigned_human();
                }
            }
            if (draw_button(plusBtn, fontSmall, U"+",
                            ColorF(0.24, 0.26, 0.32), ColorF(0.36, 0.38, 0.45), ColorF(Palette::White), p.lives < 5, 12)) {
                p.lives++;
                if (!p.is_ai && (selected_player_idx < 0 || selected_player_idx >= static_cast<int>(players.size())
                    || players[selected_player_idx].is_ai || players[selected_player_idx].lives <= 0)) {
                    select_human_for_card(i);
                }
            }

            if (phase == Phase::Setup) {
                RectF upBtn(row.x + 132, row.y + rowH - 25, 24, 20);
                RectF downBtn(row.x + 159, row.y + rowH - 25, 24, 20);
                clickedControl = clickedControl || upBtn.mouseOver() || downBtn.mouseOver();
                bool swapped = false;
                if (draw_button(upBtn, fontSmall, U"↑",
                                ColorF(0.24, 0.30, 0.42), ColorF(0.34, 0.42, 0.58), ColorF(Palette::White), i > 0, 12)) {
                    std::swap(players[i], players[i - 1]); opponent_tracker.swap_ids(i, i - 1);
                    if (selected_player_idx == i) selected_player_idx = i - 1;
                    else if (selected_player_idx == i - 1) selected_player_idx = i;
                    swapped = true;
                }
                if (!swapped && draw_button(downBtn, fontSmall, U"↓",
                                ColorF(0.24, 0.30, 0.42), ColorF(0.34, 0.42, 0.58), ColorF(Palette::White), i + 1 < static_cast<int>(players.size()), 12)) {
                    std::swap(players[i], players[i + 1]); opponent_tracker.swap_ids(i, i + 1);
                    if (selected_player_idx == i) selected_player_idx = i + 1;
                    else if (selected_player_idx == i + 1) selected_player_idx = i;
                    swapped = true;
                }
                if (!swapped && alive && !p.is_ai && !solo_app_mode) {
                    RectF selBtn(row.x + 188, row.y + rowH - 25, 62, 20);
                    if (draw_button(selBtn, fontSmall,
                                    isSelected ? U"入力中" : U"カード選択",
                                    isSelected ? ColorF(0.22, 0.54, 0.78) : ColorF(0.22, 0.25, 0.32),
                                    ColorF(0.30, 0.62, 0.88), ColorF(Palette::White), true, 11)) {
                        select_human_for_card(i);
                    }
                    // Clicking anywhere else on this player's row (outside controls) selects them for card input
                    if (!clickedControl && row.leftClicked()) {
                        select_human_for_card(i);
                    }
                }
            } else if (phase != Phase::Setup && p.last_bid.has_value()) {
                fontSmall(U"宣言: " + Format(*p.last_bid)).draw(13, Vec2(row.x + 136, row.y + rowH - 22), ColorF(0.65, 0.88, 0.98));
            }

            // Assigned card chip on the right of the row
            RectF cardBox(row.rightX() - 94, row.y + (rowH - 40) * 0.5, 84, 40);
            if (!alive) {
                cardBox.rounded(6).draw(ColorF(0.14, 0.15, 0.18));
                fontSmall(U"---").drawAt(13, cardBox.center(), ColorF(0.45, 0.48, 0.52));
            } else if (solo_app_mode) {
                if (phase == Phase::Setup) {
                    cardBox.rounded(6).draw(ColorF(0.17, 0.21, 0.27));
                    cardBox.rounded(6).drawFrame(1, 0, ColorF(0.32, 0.46, 0.60));
                    fontSmall(U"自動配牌").drawAt(12, cardBox.center(), ColorF(0.62, 0.80, 0.94));
                } else if (should_hide_card_on_screen(i)) {
                    cardBox.rounded(6).draw(ColorF(0.22, 0.20, 0.16));
                    cardBox.rounded(6).drawFrame(1, 0, ColorF(0.75, 0.60, 0.25));
                    fontSmall(U"非公開").drawAt(13, cardBox.center(), ColorF(0.95, 0.80, 0.40));
                } else if (p.card.has_value()) {
                    cardBox.rounded(6).draw(card_color(*p.card));
                    fontBold(card_label_u32(*p.card)).drawAt(17, cardBox.center(), ColorF(Palette::White));
                }
            } else if (p.is_ai) {
                if (phase == Phase::Reveal && p.revealed_card.has_value()) {
                    cardBox.rounded(6).draw(card_color(*p.revealed_card));
                    fontBold(card_label_u32(*p.revealed_card)).drawAt(17, cardBox.center(), ColorF(Palette::White));
                } else {
                    cardBox.rounded(6).draw(ColorF(0.22, 0.20, 0.16));
                    cardBox.rounded(6).drawFrame(1, 0, ColorF(0.75, 0.60, 0.25));
                    fontSmall(U"非公開").drawAt(13, cardBox.center(), ColorF(0.95, 0.80, 0.40));
                }
            } else if (p.card.has_value()) {
                cardBox.rounded(6).draw(card_color(*p.card));
                fontBold(card_label_u32(*p.card)).drawAt(17, cardBox.center(), ColorF(Palette::White));
                if (phase == Phase::Setup && cardBox.leftClicked()) {
                    select_human_for_card(i);
                }
                if (phase == Phase::Setup && cardBox.rightClicked()) {
                    p.card = std::nullopt;
                    select_human_for_card(i);
                }
            } else {
                cardBox.rounded(6).draw(ColorF(0.18, 0.20, 0.26));
                cardBox.rounded(6).drawFrame(1, 0, ColorF(0.40, 0.45, 0.55));
                fontSmall(U"未設定").drawAt(13, cardBox.center(), ColorF(0.60, 0.64, 0.72));
                if (phase == Phase::Setup && cardBox.leftClicked()) {
                    select_human_for_card(i);
                }
            }
        }

        // =========================================================================
        // CENTER PANEL: PHASE-SPECIFIC MAIN WORKSPACE (x: 434..904, y: 68..784)
        // =========================================================================
        const RectF midPanel(434, 68, 470, H - 84);
        midPanel.rounded(10).draw(ColorF(0.13, 0.15, 0.20));
        midPanel.rounded(10).drawFrame(1, 0, ColorF(0.24, 0.28, 0.35));

        RectF statusBar(midPanel.x + 14, midPanel.bottomY() - 48, midPanel.w - 28, 36);
        statusBar.rounded(6).draw(status_is_error ? ColorF(0.42, 0.16, 0.18) : ColorF(0.16, 0.20, 0.27));
        fontSmall(status_message).draw(13, Arg::leftCenter(statusBar.x + 10, statusBar.centerY()),
                                       status_is_error ? ColorF(1.0, 0.78, 0.78) : ColorF(0.84, 0.90, 0.96));

        auto draw_card_palette = [&](double startY, const DeckState& pool, const std::function<void(CardType)>& onClick) {
            const int cols = 5;
            const double bw = 82;
            const double bh = 46;
            const double gapX = 8;
            const double gapY = 8;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                int r = c / cols;
                int col = c % cols;
                RectF btn(midPanel.x + 14 + col * (bw + gapX), startY + r * (bh + gapY), bw, bh);
                CardType ct = static_cast<CardType>(c);
                int remCnt = pool.counts[c];
                bool avail = (remCnt > 0);
                Color base = card_color(ct);
                ColorF bg = avail ? ColorF(base) : ColorF(0.18, 0.19, 0.22);
                ColorF hover = ColorF(base).lerp(ColorF(Palette::White), 0.16);
                bool hovered = avail && btn.mouseOver();
                btn.rounded(7).draw(hovered ? hover : bg);
                btn.rounded(7).drawFrame(1.2, 0, avail ? ColorF(1, 1, 1, hovered ? 0.55 : 0.22) : ColorF(1, 1, 1, 0.06));
                fontBold(card_label_u32(ct)).drawAt(16, Vec2(btn.centerX(), btn.y + 17), avail ? ColorF(Palette::White) : ColorF(0.45, 0.48, 0.52));
                fontSmall(U"残" + Format(remCnt)).drawAt(11, Vec2(btn.centerX(), btn.y + 36), avail ? ColorF(0.95, 0.95, 0.95, 0.85) : ColorF(0.40, 0.42, 0.46));
                if (hovered) {
                    Cursor::RequestStyle(CursorStyle::Hand);
                    if (btn.leftClicked()) {
                        onClick(ct);
                    }
                }
            }
        };

        if (phase == Phase::Setup && solo_app_mode) {
            auto act = get_active_indices();
            fontBold(U"1. アプリ単体対戦モード (自動配牌)").draw(20, Vec2(midPanel.x + 16, midPanel.y + 14), ColorF(0.45, 0.86, 1.0));

            if (act.size() <= 1) {
                RectF winBox(midPanel.x + 14, midPanel.y + 62, midPanel.w - 28, 130);
                winBox.rounded(10).draw(ColorF(0.18, 0.26, 0.20));
                winBox.rounded(10).drawFrame(2.0, 0, ColorF(0.98, 0.82, 0.34));
                String champ = (act.size() == 1) ? players[act[0]].display_name(act[0]) : U"なし";
                fontTitle(U"優勝: " + champ + U" ！").drawAt(28, Vec2(winBox.centerX(), winBox.y + 46), ColorF(0.98, 0.86, 0.36));
                fontReg(U"全員のライフと山札をリセットして新しいゲームを始められます。")
                    .drawAt(14, Vec2(winBox.centerX(), winBox.y + 92), ColorF(0.84, 0.90, 0.95));

                if (draw_button(RectF(midPanel.x + 14, midPanel.y + 210, midPanel.w - 28, 54), fontBold,
                                U"新しいゲームを開始 (ライフ回復＆山札リセット)",
                                ColorF(0.18, 0.56, 0.42), ColorF(0.24, 0.68, 0.52), ColorF(Palette::White), true, 17)) {
                    for (auto& p : players) { p.lives = 3; p.card = std::nullopt; p.revealed_card = std::nullopt; }
                    deck.reset();
                    opponent_tracker.reset();
                    round_number = 1;
                    set_status(U"新しいゲームを準備しました。「ラウンド開始」で自動配牌されます。");
                }
            } else {
                RectF infoBox(midPanel.x + 14, midPanel.y + 56, midPanel.w - 28, 146);
                infoBox.rounded(9).draw(ColorF(0.16, 0.20, 0.27));
                infoBox.rounded(9).drawFrame(1.2, 0, ColorF(0.32, 0.52, 0.72));
                fontReg(U"カードを山札から自動配布して、アプリだけで対戦できます。").draw(15, Vec2(infoBox.x + 14, infoBox.y + 14), ColorF(Palette::White));
                fontSmall(U"・参加中: " + Format(act.size()) + U"人 / 残り山札: " + Format(deck.total()) + U"枚\n"
                          U"・1人対戦時: あなたのカードは「非公開」、AIのカードが表示されます。\n"
                          U"・全員AI時: 全員のカードが見える観戦モードになります。\n"
                          U"・コヨーテ後は自動で答え合わせ＆「?」追加引きまで処理します。")
                    .draw(13, Vec2(infoBox.x + 14, infoBox.y + 46), ColorF(0.78, 0.84, 0.92));

                bool startClick = draw_button(RectF(midPanel.x + 14, midPanel.y + 220, midPanel.w - 28, 60), fontBold,
                                              U"カードを自動配分してラウンド開始！ (Enter)",
                                              ColorF(0.16, 0.58, 0.36), ColorF(0.20, 0.70, 0.44), ColorF(Palette::White), true, 19);
                if ((startClick || KeyEnter.down()) && !any_name_editing()) {
                    start_round();
                }

                if (draw_button(RectF(midPanel.x + 14, midPanel.y + 296, 214, 38), fontSmall,
                                auto_confirm_ai ? U"AI自動進行: ON" : U"AI自動進行: OFF",
                                auto_confirm_ai ? ColorF(0.20, 0.50, 0.36) : ColorF(0.24, 0.28, 0.36),
                                ColorF(0.30, 0.58, 0.46), ColorF(Palette::White), true, 14)) {
                    auto_confirm_ai = !auto_confirm_ai;
                }
                if (draw_button(RectF(midPanel.x + 238, midPanel.y + 296, 218, 38), fontSmall,
                                U"リアル対戦モードへ戻す",
                                ColorF(0.30, 0.26, 0.36), ColorF(0.40, 0.34, 0.48), ColorF(Palette::White), true, 14)) {
                    solo_app_mode = false;
                    show_ai_thinking = true;
                    if (!solo_app_mode) {
                        select_next_unassigned_human();
                        setup_card_input.active = true;
                    } else {
                        setup_card_input.active = false;
                    }
                    set_status(U"リアル対戦アシストモード (デフォルト) に戻しました。");
                }
            }
        }
        else if (phase == Phase::Setup) {
            // Ensure selected_player_idx points to a valid active human if any exists
            if (selected_player_idx < 0 || selected_player_idx >= static_cast<int>(players.size())
                || players[selected_player_idx].is_ai || players[selected_player_idx].lives <= 0) {
                select_next_unassigned_human();
            }

            double curY = midPanel.y + 12;
            fontBold(U"1. カード配分設定").draw(20, Vec2(midPanel.x + 16, curY), ColorF(0.96, 0.80, 0.35));
            curY += 30;

            // Direct clickable player selector for all active human players
            std::vector<int> activeHumans;
            for (int i = 0; i < static_cast<int>(players.size()); ++i) {
                if (!players[i].is_ai && players[i].lives > 0) activeHumans.push_back(i);
            }
            fontSmall(U"入力対象プレイヤーを選択 (AIカードは非公開):").draw(12, Vec2(midPanel.x + 16, curY), ColorF(0.74, 0.78, 0.86));
            curY += 19;

            if (activeHumans.empty()) {
                fontSmall(U"※参加中の人間プレイヤーがいません (左パネルで[AI/人間]を切替)").draw(12, Vec2(midPanel.x + 16, curY + 4), ColorF(0.85, 0.75, 0.45));
                curY += 30;
            } else {
                const int pCols = 3;
                const double pGapX = 8;
                const double pGapY = 6;
                const double pBtnW = (midPanel.w - 28 - pGapX * (pCols - 1)) / pCols;
                const double pBtnH = 29;
                for (size_t k = 0; k < activeHumans.size(); ++k) {
                    int pid = activeHumans[k];
                    int r = static_cast<int>(k) / pCols;
                    int col = static_cast<int>(k) % pCols;
                    RectF pBtn(midPanel.x + 14 + col * (pBtnW + pGapX), curY + r * (pBtnH + pGapY), pBtnW, pBtnH);
                    bool sel = (selected_player_idx == pid);
                    String cardTag = players[pid].card.has_value() ? (U" [" + card_label_u32(*players[pid].card) + U"]") : U" [未]";
                    String pLabel = players[pid].display_name(pid) + cardTag;
                    ColorF bg = sel ? ColorF(0.20, 0.54, 0.82)
                              : (players[pid].card.has_value() ? ColorF(0.18, 0.34, 0.28) : ColorF(0.20, 0.23, 0.30));
                    ColorF hov = sel ? ColorF(0.26, 0.64, 0.94)
                               : (players[pid].card.has_value() ? ColorF(0.24, 0.44, 0.36) : ColorF(0.28, 0.32, 0.42));
                    if (draw_button(pBtn, fontSmall, pLabel, bg, hov, ColorF(Palette::White), true, 12)) {
                        select_human_for_card(pid);
                    }
                    if (sel) {
                        pBtn.rounded(7).drawFrame(2.0, 0, ColorF(0.65, 0.90, 1.0));
                    }
                }
                int numRows = (static_cast<int>(activeHumans.size()) + pCols - 1) / pCols;
                curY += numRows * pBtnH + (numRows - 1) * pGapY + 10;
            }

            String targetName = (selected_player_idx >= 0 && selected_player_idx < static_cast<int>(players.size()) && !players[selected_player_idx].is_ai)
                ? players[selected_player_idx].display_name(selected_player_idx) : U"(人間なし / 全員AI)";
            RectF inputCard(midPanel.x + 14, curY, midPanel.w - 28, 84);
            inputCard.rounded(8).draw(ColorF(0.17, 0.20, 0.27));
            fontReg(U"入力対象: " + targetName + U"  (タイプ + Enter)").draw(15, Vec2(inputCard.x + 12, inputCard.y + 8), ColorF(0.55, 0.86, 1.0));

            bool enterCard = draw_textbox_with_enter(setup_card_input, Vec2(inputCard.x + 12, inputCard.y + 38), 240, 12);
            bool submitTyped = draw_button(RectF(inputCard.x + 262, inputCard.y + 38, 168, 36), fontReg, U"カード設定 (Enter)",
                                           ColorF(0.20, 0.50, 0.78), ColorF(0.26, 0.60, 0.90), ColorF(Palette::White), true, 15);
            if ((submitTyped || enterCard) && !any_name_editing()) {
                if (setup_card_input.text.trimmed().isEmpty()) {
                    if (all_active_humans_have_cards()) {
                        start_round();
                    } else {
                        setup_card_input.active = true;
                    }
                } else {
                    auto parsed = parse_card_siv3d(setup_card_input.text);
                    if (parsed.has_value()) {
                        assign_card_to_selected(*parsed);
                    } else {
                        set_status(U"認識できないカードです。例: 20, 15, 10, 5..0, -5, -10, x2, max, ?", true);
                        setup_card_input.active = true;
                    }
                }
            }
            curY += 94;

            fontSmall(U"クリックで設定 (入力対象に割り当て / 右クリックで解除):").draw(13, Vec2(midPanel.x + 16, curY), ColorF(0.75, 0.80, 0.86));
            curY += 22;
            DeckState poolForSelected = get_deck_after_assigned();
            if (selected_player_idx >= 0 && selected_player_idx < static_cast<int>(players.size())
                && !players[selected_player_idx].is_ai && players[selected_player_idx].card.has_value()) {
                poolForSelected.put_back(*players[selected_player_idx].card);
            }
            draw_card_palette(curY, poolForSelected, [&](CardType c) {
                for (auto& pl : players) pl.name_edit.active = false;
                assign_card_to_selected(c);
            });
            curY += 164;

            if (draw_button(RectF(midPanel.x + 14, curY, 214, 38), fontReg, U"ランダム配分 (テスト用)",
                            ColorF(0.25, 0.30, 0.42), ColorF(0.34, 0.40, 0.54), ColorF(Palette::White), true, 15)) {
                for (auto& p : players) p.card = std::nullopt;
                DeckState tempDeck = deck;
                std::vector<CardType> bag;
                for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                    for (int k = 0; k < tempDeck.counts[c]; ++k) bag.push_back(static_cast<CardType>(c));
                }
                std::shuffle(bag.begin(), bag.end(), rng);
                size_t bi = 0;
                for (auto& p : players) {
                    if (p.lives > 0 && !p.is_ai && bi < bag.size()) {
                        p.card = bag[bi++];
                    }
                }
                set_status(U"残り山札から人間プレイヤーへランダムに配分しました。");
            }
            if (draw_button(RectF(midPanel.x + 238, curY, 218, 38), fontReg, U"配分をクリア",
                            ColorF(0.36, 0.24, 0.26), ColorF(0.48, 0.30, 0.32), ColorF(Palette::White), true, 15)) {
                for (auto& p : players) p.card = std::nullopt;
                select_next_unassigned_human();
                set_status(U"カード配分をクリアしました。");
            }
            curY += 48;

            bool ready = all_active_humans_have_cards();
            if (draw_button(RectF(midPanel.x + 14, curY, midPanel.w - 28, 48), fontBold,
                            U"ラウンド開始！ (空Enter でも開始)",
                            ColorF(0.16, 0.58, 0.36), ColorF(0.20, 0.70, 0.44), ColorF(Palette::White), ready, 19)) {
                start_round();
            }
            curY += 58;

            double remTipH = (statusBar.y - 10) - curY;
            if (remTipH >= 64) {
                RectF tipBox(midPanel.x + 14, curY, midPanel.w - 28, std::min(126.0, remTipH));
                tipBox.rounded(8).draw(ColorF(0.11, 0.13, 0.18));
                fontSmall(U"【リアル対戦の使い方】").draw(13, Vec2(tipBox.x + 12, tipBox.y + 8), ColorF(0.96, 0.80, 0.35));
                String tipText = (remTipH >= 108)
                    ? (U"・上のボタンまたは左パネルから任意の人間プレイヤーを選んでカード入力。\n"
                       U"・各行の [AI/人間] 切替・名前編集・↑↓での手番順変更が可能です。\n"
                       U"・人間の番は数値または「c / coyote / コヨーテ」＋Enter で即確定。")
                    : U"・上のボタンまたは左パネルから任意の人間プレイヤーを選んでカード入力できます。";
                fontSmall(tipText).draw(12, Vec2(tipBox.x + 12, tipBox.y + 30), ColorF(0.76, 0.80, 0.88));
            }
        }
        else if (phase == Phase::Bidding) {
            RectF bidBanner(midPanel.x + 14, midPanel.y + 14, midPanel.w - 28, 84);
            bidBanner.rounded(10).draw(ColorF(0.17, 0.22, 0.31));
            bidBanner.rounded(10).drawFrame(1.5, 0, ColorF(0.35, 0.55, 0.78));
            if (current_bid == 0) {
                fontBold(U"現在の宣言: なし (1以上を宣言)").drawAt(22, bidBanner.center(), ColorF(0.85, 0.90, 0.96));
            } else {
                String who = (last_bidder_idx >= 0) ? players[last_bidder_idx].display_name(last_bidder_idx) : U"";
                fontSmall(U"現在の宣言 (" + who + U")").drawAt(14, Vec2(bidBanner.centerX(), bidBanner.y + 20), ColorF(0.70, 0.82, 0.95));
                fontTitle(Format(current_bid)).drawAt(38, Vec2(bidBanner.centerX(), bidBanner.y + 56), ColorF(0.98, 0.84, 0.34));
            }

            const auto& curP = players[current_turn_idx];
            RectF turnBox(midPanel.x + 14, midPanel.y + 110, midPanel.w - 28, 224);
            turnBox.rounded(10).draw(curP.is_ai ? ColorF(0.18, 0.20, 0.14) : ColorF(0.15, 0.18, 0.25));
            turnBox.rounded(10).drawFrame(1.8, 0, curP.is_ai ? ColorF(0.95, 0.76, 0.26) : ColorF(0.38, 0.68, 0.92));

            if (curP.is_ai) {
                fontBold(U"▶ " + curP.display_name(current_turn_idx) + U" (AI) の番").draw(19, Vec2(turnBox.x + 14, turnBox.y + 12), ColorF(0.98, 0.82, 0.34));
                if (draw_button(RectF(turnBox.rightX() - 146, turnBox.y + 10, 134, 28), fontSmall,
                                auto_confirm_ai ? U"AI自動確定: ON" : U"AI自動確定: OFF",
                                auto_confirm_ai ? ColorF(0.20, 0.50, 0.36) : ColorF(0.24, 0.26, 0.32),
                                ColorF(0.32, 0.42, 0.48), ColorF(Palette::White), true, 12)) {
                    auto_confirm_ai = !auto_confirm_ai;
                }

                if (latest_ai.valid) {
                    RectF aiCallBox(turnBox.x + 16, turnBox.y + 48, turnBox.w - 32, 92);
                    if (latest_ai.recommended_coyote) {
                        aiCallBox.rounded(10).draw(ColorF(0.68, 0.18, 0.22));
                        fontTitle(U"AI の宣言: 「コヨーテ！」").drawAt(28, aiCallBox.center(), ColorF(Palette::White));
                    } else {
                        aiCallBox.rounded(10).draw(ColorF(0.16, 0.46, 0.42));
                        fontTitle(U"AI の宣言: 「" + Format(latest_ai.recommended_bid) + U"」").drawAt(30, aiCallBox.center(), ColorF(Palette::White));
                    }

                    bool confirmAI = draw_button(RectF(turnBox.x + 16, turnBox.y + 154, turnBox.w - 32, 50), fontBold,
                                                 U"この宣言を確定して次へ (Enter)",
                                                 ColorF(0.82, 0.58, 0.16), ColorF(0.94, 0.68, 0.22), ColorF(Palette::White), true, 18);
                    if (confirmAI || KeyEnter.down()) {
                        apply_bid_or_coyote(current_turn_idx, latest_ai.recommended_coyote, latest_ai.recommended_bid);
                    }
                }
            } else {
                fontBold(U"▶ " + curP.display_name(current_turn_idx) + U" の番").draw(19, Vec2(turnBox.x + 14, turnBox.y + 12), ColorF(0.55, 0.88, 1.0));
                fontSmall(U"数値 (>" + Format(current_bid) + U") または \"c\" / \"coyote\" / \"コヨーテ\" を入力して Enter")
                    .draw(13, Vec2(turnBox.x + 14, turnBox.y + 40), ColorF(0.76, 0.82, 0.90));

                bool enterBid = draw_textbox_with_enter(bid_input, Vec2(turnBox.x + 14, turnBox.y + 66), 260, 16);
                bool submitBtn = draw_button(RectF(turnBox.x + 284, turnBox.y + 66, 144, 36), fontReg, U"発言確定 (Enter)",
                                             ColorF(0.20, 0.52, 0.80), ColorF(0.26, 0.64, 0.94), ColorF(Palette::White), true, 15);
                if (submitBtn || enterBid) {
                    ParsedAction act = parse_action_siv3d(bid_input.text);
                    if (!act.valid) {
                        set_status(U"入力エラー: 1以上の整数、または c / coyote / コヨーテ を入力してください。", true);
                        bid_input.active = true;
                    } else if (act.is_coyote) {
                        if (current_bid == 0) {
                            set_status(U"最初のプレイヤーはコヨーテを宣言できません。1以上の整数を入力してください。", true);
                            bid_input.active = true;
                        } else {
                            apply_bid_or_coyote(current_turn_idx, true, 0);
                        }
                    } else {
                        if (act.bid <= current_bid) {
                            set_status(U"現在の宣言 (" + Format(current_bid) + U") より大きい整数を入力してください。", true);
                            bid_input.active = true;
                        } else {
                            apply_bid_or_coyote(current_turn_idx, false, act.bid);
                        }
                    }
                }

                const int deltas[4] = { 1, 2, 3, 5 };
                for (int k = 0; k < 4; ++k) {
                    int val = current_bid + deltas[k];
                    if (draw_button(RectF(turnBox.x + 14 + k * 65, turnBox.y + 116, 59, 38), fontReg,
                                    U"+" + Format(deltas[k]) + U" (" + Format(val) + U")",
                                    ColorF(0.22, 0.30, 0.42), ColorF(0.30, 0.42, 0.58), ColorF(Palette::White), true, 13)) {
                        apply_bid_or_coyote(current_turn_idx, false, val);
                    }
                }
                if (draw_button(RectF(turnBox.x + 276, turnBox.y + 116, 152, 38), fontBold, U"コヨーテ！",
                                ColorF(0.72, 0.20, 0.24), ColorF(0.86, 0.26, 0.30), ColorF(Palette::White), current_bid >= 1, 17)) {
                    apply_bid_or_coyote(current_turn_idx, true, 0);
                }

                fontSmall(U"ヒント: テキストボックス入力後に Enter で即確定します。")
                    .draw(12, Vec2(turnBox.x + 14, turnBox.y + 172), ColorF(0.62, 0.68, 0.76));
            }

            if (draw_button(RectF(midPanel.x + 14, midPanel.y + 346, 214, 36), fontSmall, U"← 1手戻す (Undo)",
                            ColorF(0.28, 0.28, 0.36), ColorF(0.38, 0.38, 0.48), ColorF(Palette::White), !bid_history.empty(), 14)) {
                undo_last_bid();
            }
            if (draw_button(RectF(midPanel.x + 238, midPanel.y + 346, 218, 36), fontSmall, U"カード設定に戻る",
                            ColorF(0.36, 0.24, 0.26), ColorF(0.48, 0.30, 0.32), ColorF(Palette::White), true, 14)) {
                phase = Phase::Setup;
                bid_history.clear();
                current_bid = 0;
                setup_card_input.active = true;
                set_status(U"カード設定に戻りました。");
            }

            RectF logBox(midPanel.x + 14, midPanel.y + 394, midPanel.w - 28, midPanel.h - 456);
            logBox.rounded(8).draw(ColorF(0.10, 0.12, 0.16));
            fontSmall(U"宣言履歴 (" + Format(bid_history.size()) + U"手)").draw(14, Vec2(logBox.x + 12, logBox.y + 8), ColorF(0.76, 0.82, 0.90));
            const int maxShow = 10;
            int startIdx = std::max(0, static_cast<int>(bid_history.size()) - maxShow);
            for (int k = startIdx; k < static_cast<int>(bid_history.size()); ++k) {
                const auto& ev = bid_history[k];
                int rowI = k - startIdx;
                String line = Format(k + 1) + U". " + players[ev.player_idx].display_name(ev.player_idx) + U" : " +
                              (ev.is_coyote ? U"コヨーテ！" : Format(ev.bid));
                fontReg(line).draw(15, Vec2(logBox.x + 16, logBox.y + 34 + rowI * 23),
                                   players[ev.player_idx].is_ai ? ColorF(0.98, 0.82, 0.36) : ColorF(0.86, 0.90, 0.96));
            }
        }
        else if (phase == Phase::Reveal) {
            fontBold(U"3. コヨーテ！ 答え合わせ").draw(20, Vec2(midPanel.x + 16, midPanel.y + 14), ColorF(0.98, 0.50, 0.48));
            String chalName = (challenger_idx >= 0) ? players[challenger_idx].display_name(challenger_idx) : U"";
            String bidName  = (last_bidder_idx >= 0) ? players[last_bidder_idx].display_name(last_bidder_idx) : U"";
            fontReg(chalName + U" が " + bidName + U" の「" + Format(current_bid) + U"」にコヨーテ！")
                .draw(16, Vec2(midPanel.x + 16, midPanel.y + 46), ColorF(Palette::White));

            int nextAI = find_next_unrevealed_ai();
            bool needAICard = (nextAI >= 0);
            bool needQuestCard = !needAICard && any_quest_in_play_reveal() && !revealed_quest_card.has_value();

            if (needAICard || needQuestCard) {
                String promptTitle = needAICard
                    ? (players[nextAI].display_name(nextAI) + U" (AI) の実際のカードを入力:")
                    : U"「?」カードがあります！山札から引いた1枚を入力:";

                RectF inBox(midPanel.x + 14, midPanel.y + 82, midPanel.w - 28, 92);
                inBox.rounded(8).draw(ColorF(0.18, 0.20, 0.28));
                fontReg(promptTitle).draw(15, Vec2(inBox.x + 12, inBox.y + 10), ColorF(0.98, 0.82, 0.36));

                bool enterRev = draw_textbox_with_enter(reveal_input, Vec2(inBox.x + 12, inBox.y + 42), 240, 12);
                bool submitRev = draw_button(RectF(inBox.x + 262, inBox.y + 42, 168, 36), fontReg, U"入力確定 (Enter)",
                                             ColorF(0.20, 0.52, 0.80), ColorF(0.26, 0.64, 0.94), ColorF(Palette::White), true, 15);

                DeckState pool = get_deck_after_assigned();
                if (pool.total() == 0) {
                    pool.reset();
                }

                auto apply_reveal_card = [&](CardType c) {
                    if (!pool.can_take(c)) {
                        set_status(U"カード [" + card_label_u32(c) + U"] は残り山札にありません。", true);
                        reveal_input.active = true;
                        return;
                    }
                    if (needAICard) {
                        players[nextAI].revealed_card = c;
                        set_status(players[nextAI].display_name(nextAI) + U" のカードを [" + card_label_u32(c) + U"] として登録しました。");
                    } else {
                        revealed_quest_card = c;
                        set_status(U"「?」で引いたカードを [" + card_label_u32(c) + U"] として登録しました。");
                    }
                    reveal_input.clear();
                    reveal_input.active = true;
                };

                if (submitRev || enterRev) {
                    auto parsed = parse_card_siv3d(reveal_input.text);
                    if (parsed.has_value()) {
                        apply_reveal_card(*parsed);
                    } else {
                        set_status(U"認識できないカードです。例: 20, 15, 10, 5..0, -5, -10, x2, max, ?", true);
                        reveal_input.active = true;
                    }
                }

                draw_card_palette(midPanel.y + 190, pool, apply_reveal_card);

                if (draw_button(RectF(midPanel.x + 14, midPanel.y + 368, 200, 36), fontSmall, U"← 宣言フェーズに戻る",
                                ColorF(0.28, 0.28, 0.36), ColorF(0.38, 0.38, 0.48), ColorF(Palette::White), true, 14)) {
                    undo_last_bid();
                }
            } else {
                std::vector<CardType> allCards;
                String cardSummary;
                for (int i = 0; i < static_cast<int>(players.size()); ++i) {
                    const auto& p = players[i];
                    if (p.lives <= 0) continue;
                    std::optional<CardType> c = p.is_ai ? p.revealed_card : p.card;
                    if (c.has_value()) {
                        allCards.push_back(*c);
                        if (!cardSummary.isEmpty()) cardSummary += U"  ";
                        cardSummary += p.display_name(i) + U":[" + card_label_u32(*c) + U"]";
                    }
                }
                if (revealed_quest_card.has_value()) {
                    allCards.push_back(*revealed_quest_card);
                    cardSummary += U"\n?追加引き: [" + card_label_u32(*revealed_quest_card) + U"]";
                }

                EvalBreakdown br = evaluate_cards_detailed(allCards);
                bool challengerWins = (current_bid > br.final_total);
                int winnerIdx = challengerWins ? challenger_idx : last_bidder_idx;
                int loserIdx  = challengerWins ? last_bidder_idx : challenger_idx;

                RectF resBox(midPanel.x + 14, midPanel.y + 88, midPanel.w - 28, 250);
                resBox.rounded(10).draw(ColorF(0.16, 0.19, 0.26));
                resBox.rounded(10).drawFrame(1.5, 0, challengerWins ? ColorF(0.95, 0.45, 0.45) : ColorF(0.35, 0.85, 0.55));

                fontSmall(U"場のカード一覧:").draw(14, Vec2(resBox.x + 14, resBox.y + 12), ColorF(0.75, 0.80, 0.88));
                fontReg(cardSummary).draw(15, Vec2(resBox.x + 14, resBox.y + 34), ColorF(Palette::White));

                String calcLine = U"基本合計: " + Format(br.base_sum);
                if (br.has_max0) {
                    calcLine += U"   (max->0: -" + Format(br.max0_removed_value) + U" → " + Format(br.after_max0_sum) + U")";
                }
                if (br.has_x2) {
                    calcLine += U"   (×2 → " + Format(br.final_total) + U")";
                }
                fontSmall(calcLine).draw(14, Vec2(resBox.x + 14, resBox.y + 102), ColorF(0.85, 0.88, 0.94));

                fontTitle(U"実際の合計: " + Format(br.final_total) + U"   vs   宣言: " + Format(current_bid))
                    .drawAt(24, Vec2(resBox.centerX(), resBox.y + 152), ColorF(0.98, 0.84, 0.34));

                String outcomeText = (challengerWins ? U"オーバー！ " : U"セーフ！ ")
                                   + players[winnerIdx].display_name(winnerIdx) + U" の勝ち / "
                                   + players[loserIdx].display_name(loserIdx) + U" のライフ -1";
                fontBold(outcomeText).drawAt(18, Vec2(resBox.centerX(), resBox.y + 206),
                                             challengerWins ? ColorF(1.0, 0.62, 0.58) : ColorF(0.55, 0.95, 0.68));

                bool confirmRound = draw_button(RectF(midPanel.x + 14, midPanel.y + 356, midPanel.w - 28, 54), fontBold,
                                                U"結果を確定して次のラウンドへ (Enter)",
                                                ColorF(0.16, 0.58, 0.36), ColorF(0.20, 0.70, 0.44), ColorF(Palette::White), true, 19);
                if (confirmRound || KeyEnter.down()) {
                    // Append structured round log to logs/match_log.jsonl for post-game analysis
                    {
                        FileSystem::CreateDirectories(log_dir);
                        TextWriter writer{ log_path, OpenMode::Append };
                        if (writer) {
                            String ts = DateTime::Now().format(U"yyyy-MM-dd HH:mm:ss");
                            String modeStr = solo_app_mode ? U"app_solo" : U"tabletop";
                            String styleStr = (ai_style == AIStyle::Conservative) ? U"Conservative"
                                            : (ai_style == AIStyle::Balanced)     ? U"Balanced" : U"Aggressive";
                            String j = U"{";
                            j += U"\"timestamp\":\"" + ts + U"\"";
                            j += U",\"mode\":\"" + modeStr + U"\"";
                            j += U",\"round\":" + Format(round_number);
                            j += U",\"ai_style\":\"" + styleStr + U"\"";
                            j += U",\"deck_before_total\":" + Format(deck_before_round.total());
                            j += U",\"deck_before\":{";
                            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                                if (c > 0) j += U",";
                                j += U"\"" + card_label_u32(static_cast<CardType>(c)) + U"\":" + Format(deck_before_round.counts[c]);
                            }
                            j += U"},\"players\":[";
                            bool firstP = true;
                            for (int i = 0; i < static_cast<int>(players.size()); ++i) {
                                if (players[i].lives <= 0) continue;
                                if (!firstP) j += U",";
                                firstP = false;
                                std::optional<CardType> cc = players[i].is_ai ? players[i].revealed_card : players[i].card;
                                String cStr = cc.has_value() ? card_label_u32(*cc) : U"";
                                int lAfter = players[i].lives - ((i == loserIdx && players[i].lives > 0) ? 1 : 0);
                                j += U"{\"idx\":" + Format(i)
                                   + U",\"name\":\"" + json_escape(players[i].display_name(i)) + U"\""
                                   + U",\"is_ai\":" + (players[i].is_ai ? U"true" : U"false")
                                   + U",\"lives_before\":" + Format(players[i].lives)
                                   + U",\"lives_after\":" + Format(lAfter)
                                   + U",\"card\":\"" + cStr + U"\"}";
                            }
                            j += U"],\"turns\":[";
                            for (size_t t = 0; t < round_turn_logs.size(); ++t) {
                                const auto& tl = round_turn_logs[t];
                                if (t > 0) j += U",";
                                j += U"{\"step\":" + Format(t + 1)
                                   + U",\"player_idx\":" + Format(tl.player_idx)
                                   + U",\"name\":\"" + json_escape(tl.player_name) + U"\""
                                   + U",\"is_ai\":" + (tl.is_ai ? U"true" : U"false")
                                   + U",\"prev_bid\":" + Format(tl.prev_bid)
                                   + U",\"action\":\"" + (tl.is_coyote ? U"coyote" : Format(tl.bid)) + U"\"";
                                if (tl.has_ai_diag) {
                                    j += U",\"expected_total\":" + Format(Math::Round(tl.expected_total * 100.0) / 100.0)
                                       + U",\"coyote_win_prob\":" + Format(Math::Round(tl.coyote_win_prob * 10000.0) / 10000.0);
                                    j += U",\"self_posterior\":[";
                                    for (size_t k = 0; k < tl.top_self_posterior.size(); ++k) {
                                        if (k > 0) j += U",";
                                        j += U"[\"" + tl.top_self_posterior[k].first + U"\"," + Format(Math::Round(tl.top_self_posterior[k].second * 10000.0) / 10000.0) + U"]";
                                    }
                                    j += U"],\"candidates\":[";
                                    for (size_t k = 0; k < tl.top_candidates.size(); ++k) {
                                        const auto& cd = tl.top_candidates[k];
                                        if (k > 0) j += U",";
                                        j += U"{\"act\":\"" + (cd.is_coyote ? U"coyote" : Format(cd.bid)) + U"\""
                                           + U",\"score\":" + Format(Math::Round(cd.score * 10000.0) / 10000.0)
                                           + U",\"surv\":" + Format(Math::Round(cd.survival_prob * 10000.0) / 10000.0)
                                           + U",\"safe\":" + Format(Math::Round(cd.safe_prob * 10000.0) / 10000.0)
                                           + U",\"next_call\":" + Format(Math::Round(cd.next_call_prob * 10000.0) / 10000.0) + U"}";
                                    }
                                    j += U"],\"opp_arch\":{";
                                    for (size_t k = 0; k < tl.opp_arch_weights.size(); ++k) {
                                        if (k > 0) j += U",";
                                        j += U"\"" + json_escape(tl.opp_arch_weights[k].first) + U"\":[";
                                        for (int m = 0; m < NUM_ARCHETYPES; ++m) {
                                            if (m > 0) j += U",";
                                            j += Format(Math::Round(tl.opp_arch_weights[k].second[m] * 1000.0) / 1000.0);
                                        }
                                        j += U"]";
                                    }
                                    j += U"}";
                                }
                                j += U"}";
                            }
                            j += U"],\"quest_drawn\":";
                            if (revealed_quest_card.has_value()) j += U"\"" + card_label_u32(*revealed_quest_card) + U"\"";
                            else j += U"null";
                            j += U",\"base_sum\":" + Format(br.base_sum)
                               + U",\"has_max0\":" + (br.has_max0 ? U"true" : U"false")
                               + U",\"has_x2\":" + (br.has_x2 ? U"true" : U"false")
                               + U",\"final_total\":" + Format(br.final_total)
                               + U",\"final_bid\":" + Format(current_bid)
                               + U",\"challenger\":\"" + json_escape(chalName) + U"\""
                               + U",\"last_bidder\":\"" + json_escape(bidName) + U"\""
                               + U",\"challenger_wins\":" + (challengerWins ? U"true" : U"false")
                               + U",\"winner\":\"" + json_escape(players[winnerIdx].display_name(winnerIdx)) + U"\""
                               + U",\"loser\":\"" + json_escape(players[loserIdx].display_name(loserIdx)) + U"\""
                               + U",\"loser_is_ai\":" + (players[loserIdx].is_ai ? U"true" : U"false")
                               + U"}";
                            writer.writeln(j);
                        }
                    }

                    // Learn opponents' persistent styles from this round (using table cards BEFORE '?' draw)
                    {
                        std::vector<int> act_ids;
                        std::vector<CardType> table_cards;
                        for (int i = 0; i < static_cast<int>(players.size()); ++i) {
                            if (players[i].lives <= 0) continue;
                            std::optional<CardType> c = players[i].is_ai ? players[i].revealed_card : players[i].card;
                            if (c.has_value()) {
                                act_ids.push_back(i);
                                table_cards.push_back(*c);
                            }
                        }
                        if (act_ids.size() >= 2 && act_ids.size() == table_cards.size()) {
                            opponent_tracker.observe_round_end(act_ids, table_cards, deck_before_round, bid_history);
                        }
                    }
                    for (CardType c : allCards) {
                        deck.take(c);
                    }
                    if (loserIdx >= 0 && players[loserIdx].lives > 0) {
                        players[loserIdx].lives--;
                    }
                    int nextStarter = -1;
                    if (loserIdx >= 0 && players[loserIdx].lives > 0) {
                        nextStarter = loserIdx;
                    } else if (winnerIdx >= 0 && players[winnerIdx].lives > 0) {
                        nextStarter = winnerIdx;
                    }
                    if (nextStarter > 0 && nextStarter < static_cast<int>(players.size())) {
                        std::rotate(players.begin(), players.begin() + nextStarter, players.end()); opponent_tracker.rotate_ids(static_cast<int>(players.size()), nextStarter);
                    }
                    for (auto& p : players) {
                        p.card = std::nullopt;
                        p.revealed_card = std::nullopt;
                        p.last_bid = std::nullopt;
                        p.called_coyote = false;
                    }
                    revealed_quest_card = std::nullopt;
                    bid_history.clear();
                    current_bid = 0;
                    round_number++;
                    phase = Phase::Setup;

                    int aliveCount = static_cast<int>(get_active_indices().size());
                    if (deck.total() < aliveCount) {
                        deck.reset();
                        set_status(U"山札が不足したため、山札を36枚に自動リセットしました。");
                    } else {
                        set_status(U"Round " + Format(round_number) + U": 使用カードを山札から除外しました (残り " + Format(deck.total()) + U"枚)。");
                    }
                    if (!solo_app_mode) {
                        select_next_unassigned_human();
                        setup_card_input.active = true;
                    } else {
                        setup_card_input.active = false;
                    }
                }

                if (!solo_app_mode) {
                    if (draw_button(RectF(midPanel.x + 14, midPanel.y + 422, 220, 36), fontSmall, U"AIカード入力をやり直す",
                                    ColorF(0.28, 0.28, 0.36), ColorF(0.38, 0.38, 0.48), ColorF(Palette::White), true, 13)) {
                        for (auto& p : players) p.revealed_card = std::nullopt;
                        revealed_quest_card = std::nullopt;
                        reveal_input.clear();
                        reveal_input.active = true;
                    }
                }
            }
        }

        // =========================================================================
        // RIGHT PANEL: REMAINING DECK & AI ANALYSIS (x: 918..1264, y: 68..784)
        // =========================================================================
        const RectF rightPanel(918, 68, W - 934, H - 84);
        rightPanel.rounded(10).draw(ColorF(0.13, 0.15, 0.20));
        rightPanel.rounded(10).drawFrame(1, 0, ColorF(0.24, 0.28, 0.35));

        DeckState dispDeck = get_deck_after_assigned();
        fontBold(U"残り山札 (" + Format(dispDeck.total()) + U" / 36枚)").draw(17, Vec2(rightPanel.x + 14, rightPanel.y + 12), ColorF(Palette::White));
        fontSmall(U"[-/+] で手動調整可").draw(12, Vec2(rightPanel.rightX() - 126, rightPanel.y + 16), ColorF(0.62, 0.68, 0.76));

        const double deckStartY = rightPanel.y + 44;
        const double colW = (rightPanel.w - 36) * 0.5;
        for (int c = 0; c < NUM_CARD_TYPES; ++c) {
            int col = c / 7;
            int row = c % 7;
            RectF item(rightPanel.x + 12 + col * (colW + 12), deckStartY + row * 34, colW, 29);
            item.rounded(5).draw(ColorF(0.16, 0.19, 0.25));

            CardType ct = static_cast<CardType>(c);
            RectF tag(item.x + 3, item.y + 3, 54, 23);
            tag.rounded(4).draw(card_color(ct));
            fontSmall(card_label_u32(ct)).drawAt(12, tag.center(), ColorF(Palette::White));

            int remC = dispDeck.counts[c];
            int initC = CARD_META[c].initial_count;
            fontSmall(Format(remC) + U"/" + Format(initC)).drawAt(13, Vec2(item.x + 82, item.centerY()),
                                                                   remC > 0 ? ColorF(Palette::White) : ColorF(0.45, 0.48, 0.52));

            if (draw_button(RectF(item.rightX() - 46, item.y + 4, 20, 21), fontSmall, U"-",
                            ColorF(0.24, 0.26, 0.32), ColorF(0.38, 0.40, 0.48), ColorF(Palette::White), deck.counts[c] > 0, 12)) {
                deck.adjust(ct, -1);
                if (phase == Phase::Bidding) recompute_ai_analysis();
            }
            if (draw_button(RectF(item.rightX() - 23, item.y + 4, 20, 21), fontSmall, U"+",
                            ColorF(0.24, 0.26, 0.32), ColorF(0.38, 0.40, 0.48), ColorF(Palette::White), deck.counts[c] < initC, 12)) {
                deck.adjust(ct, +1);
                if (phase == Phase::Bidding) recompute_ai_analysis();
            }
        }

        const double aiSecY = deckStartY + 7 * 34 + 10;
        Line(rightPanel.x + 12, aiSecY, rightPanel.rightX() - 12, aiSecY).draw(1.2, ColorF(0.26, 0.30, 0.38));

        fontBold(U"AI 思考・確率分析").draw(17, Vec2(rightPanel.x + 14, aiSecY + 10), ColorF(0.96, 0.80, 0.35));

        if (!show_ai_thinking) {
            RectF cover(rightPanel.x + 14, aiSecY + 42, rightPanel.w - 28, rightPanel.bottomY() - aiSecY - 56);
            cover.rounded(8).draw(ColorF(0.10, 0.12, 0.16));
            fontReg(U"思考分析は非表示です\n(上部の「AI思考表示」で切替)").drawAt(15, cover.center(), ColorF(0.58, 0.62, 0.70));
        } else if (phase == Phase::Setup || !latest_ai.valid) {
            RectF cover(rightPanel.x + 14, aiSecY + 42, rightPanel.w - 28, rightPanel.bottomY() - aiSecY - 56);
            cover.rounded(8).draw(ColorF(0.10, 0.12, 0.16));
            fontSmall(U"ラウンド開始後、残り山札と他プレイヤーの発言\nから自分のカードをベイズ推定し、\n期待生存率ベースで最適手を算出します。")
                .drawAt(14, cover.center(), ColorF(0.66, 0.72, 0.80));
        } else {
            double y = aiSecY + 40;
            RectF statBox(rightPanel.x + 14, y, rightPanel.w - 28, 56);
            statBox.rounded(7).draw(ColorF(0.16, 0.19, 0.26));
            fontSmall(U"期待合計値 E[合計]: " + Format(Math::Round(latest_ai.expected_total * 10.0) / 10.0))
                .draw(14, Vec2(statBox.x + 10, statBox.y + 8), ColorF(0.65, 0.90, 1.0));
            String coyStr = (current_bid >= 1)
                ? (U"コヨーテ成功率 P(合計<" + Format(current_bid) + U"): " + Format(Math::Round(latest_ai.coyote_win_prob * 1000.0) / 10.0) + U"%")
                : U"先手番 (コヨーテ不可)";
            fontSmall(coyStr).draw(14, Vec2(statBox.x + 10, statBox.y + 30), ColorF(0.98, 0.76, 0.42));
            y += 66;

            fontSmall(U"AIが推測する自分のカード (事後確率 Top5):").draw(13, Vec2(rightPanel.x + 14, y), ColorF(0.78, 0.84, 0.92));
            y += 22;

            std::vector<std::pair<int, double>> cardProbs;
            for (int c = 0; c < NUM_CARD_TYPES; ++c) {
                if (latest_ai.self_card_posterior[c] > 0.001) {
                    cardProbs.push_back({ c, latest_ai.self_card_posterior[c] });
                }
            }
            std::sort(cardProbs.begin(), cardProbs.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });
            int showCards = std::min(5, static_cast<int>(cardProbs.size()));
            for (int k = 0; k < showCards; ++k) {
                CardType ct = static_cast<CardType>(cardProbs[k].first);
                double p = cardProbs[k].second;
                RectF barBg(rightPanel.x + 76, y + 2, rightPanel.w - 144, 18);
                barBg.rounded(4).draw(ColorF(0.10, 0.12, 0.16));
                RectF barFg(barBg.x, barBg.y, barBg.w * std::clamp(p, 0.0, 1.0), barBg.h);
                barFg.rounded(4).draw(card_color(ct));

                fontSmall(card_label_u32(ct)).draw(13, Vec2(rightPanel.x + 18, y), ColorF(Palette::White));
                fontSmall(Format(Math::Round(p * 1000.0) / 10.0) + U"%")
                    .draw(12, Vec2(barBg.rightX() + 6, y + 1), ColorF(0.85, 0.90, 0.96));
                y += 24;
            }

            y += 8;
            fontSmall(U"候補アクション評価 (生存率 / 安全率):").draw(13, Vec2(rightPanel.x + 14, y), ColorF(0.78, 0.84, 0.92));
            y += 22;

            int showCands = std::min(5, static_cast<int>(latest_ai.candidates.size()));
            for (int k = 0; k < showCands; ++k) {
                const auto& cand = latest_ai.candidates[k];
                RectF cRow(rightPanel.x + 14, y, rightPanel.w - 28, 25);
                cRow.rounded(5).draw(k == 0 ? ColorF(0.22, 0.30, 0.24) : ColorF(0.15, 0.18, 0.24));
                String actName = cand.is_coyote ? U"コヨーテ！" : (U"宣言 " + Format(cand.bid));
                fontSmall(actName).draw(13, Vec2(cRow.x + 8, cRow.y + 4), k == 0 ? ColorF(0.98, 0.86, 0.36) : ColorF(Palette::White));

                String metrics = U"生存:" + Format(Math::Round(cand.survival_prob * 1000.0) / 10.0) + U"%  "
                               + (cand.is_coyote ? U"勝率:" : U"安全:")
                               + Format(Math::Round(cand.safe_prob * 1000.0) / 10.0) + U"%";
                fontSmall(metrics).draw(12, Arg::rightCenter(cRow.rightX() - 8, cRow.centerY()), ColorF(0.82, 0.88, 0.95));
                y += 29;
            }
        }
    }
}