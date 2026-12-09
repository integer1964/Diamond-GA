#pragma once

#include "diamond_star/learned_evaluator.hpp"

namespace diamond_star {

// Absolute own win probability, not P(win) - P(loss). Supports the classic
// 73-cell duel with ten pieces per side, in either layout.
struct WinProbabilityObjective {
    LearnedEvaluationModel model;

    void validate() const;

    // Cheap root validation without inference or requiring a finished game.
    void validateState(const GameState& state, Player player) const;

    // Exactly 1000 for the Rules::result winner, otherwise zero. Ongoing
    // states throw: external truncation is not an observed win or loss.
    double terminal(const BoardTopology& board, const GameState& state, Player player) const;

    // Terminal: terminal(...). Otherwise: 1000 * P(player wins), in [0, 1000].
    // Model scale is ignored; no goal-count, repetition, or loss penalty.
    double evaluate(const BoardTopology& board, const MoveGenerator& generator,
                    const GameState& state, Player player) const;

    // [Red utility, Green utility], sharing one feature extraction/inference.
    std::array<double, 2> evaluateBoth(const BoardTopology& board, const MoveGenerator& generator,
                                      const GameState& state) const;
};

} // namespace diamond_star
