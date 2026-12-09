#pragma once

#include "diamond_star/board.hpp"
#include "diamond_star/move.hpp"
#include "diamond_star/state.hpp"

namespace diamond_star {

enum class GameResult {
    Ongoing,
    RedWin,
    GreenWin,
};

struct Undo {
    Player previousTurn;
    Cell from;
    Cell to;
    bool swapped{};
    std::optional<Player> previousSwapWinner{};
};

class Rules {
public:
    static Undo apply(GameState& state, const Move& move);
    static void undo(GameState& state, const Undo& undo);

    static bool hasWon(
        const GameState& state,
        Player player,
        const BoardTopology& board
    );

    static GameResult result(
        const GameState& state,
        const BoardTopology& board
    );
};

} // namespace diamond_star
