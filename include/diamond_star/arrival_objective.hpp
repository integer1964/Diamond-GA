#pragma once

#include "diamond_star/types.hpp"

namespace diamond_star {

class BoardTopology;
class GameState;

// Absolute own arrivals, independent of the opponent's utility or model weights.
// Supports the 73-cell classic duel with ten pieces per side, in either layout.
struct ArrivalObjective {
    double alpha{0.5};

    // Rejects nonfinite alpha or values outside [0, 1).
    void validate() const;

    // Raw CURRENT goal occupancy, also for an externally truncated ongoing game.
    // This is not cumulative arrivals and does not substitute a win/loss reward.
    double terminal(const BoardTopology& board, const GameState& state, Player player) const;

    // Terminal: terminal(...). Otherwise: g + alpha / (1 + A/10 + B/5 + F),
    // using own CompletionEvaluationModel features 0, 1, and 7. Alpha zero
    // bypasses feature extraction. Nonterminal values lie in [g, g + 1).
    double evaluate(const BoardTopology& board, const GameState& state, Player player) const;
};

} // namespace diamond_star
