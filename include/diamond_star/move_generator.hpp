#pragma once

#include "diamond_star/board.hpp"
#include "diamond_star/move.hpp"
#include "diamond_star/state.hpp"

#include <vector>

namespace diamond_star {

class MoveGenerator {
public:
    explicit MoveGenerator(const BoardTopology& board);

    std::vector<Move> generate(const GameState& state) const;

private:
    void appendSteps(
        const GameState& state,
        Cell from,
        Bitboard home,
        std::vector<Move>& result
    ) const;

    void appendJumps(
        const GameState& state,
        Cell from,
        Bitboard home,
        std::vector<Move>& result
    ) const;

    const BoardTopology& board_;
};

} // namespace diamond_star
