#pragma once

#include "diamond_star/types.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <string_view>

namespace diamond_star {

class BoardTopology;
class GameState;

inline constexpr std::size_t CompletionFeatureCount = 8;
using CompletionFeatures = std::array<double, CompletionFeatureCount>;

class CompletionEvaluationModel {
public:
    std::array<double, CompletionFeatureCount> weights{
        1.0, 0.25, 0.45, 0.20, 3.75, 0.30, 0.40, 3.0,
    };

    static std::array<std::string_view, CompletionFeatureCount> featureNames();

    // All weights must be finite and nonnegative, with at least one positive.
    // Invalid models/artifacts throw std::invalid_argument; file I/O failures
    // throw std::runtime_error. Save validates before opening the output file.
    void validate() const;

    // Strict, whitespace-separated ASCII format (no trailing tokens):
    // DIAMOND_COMPLETION_EVAL_V1
    // weights 8 <eight weights in feature order>
    // END
    // Save uses the classic locale and max_digits10 for exact round trips.
    static CompletionEvaluationModel load(const std::filesystem::path& path);
    void save(const std::filesystem::path& path) const;

    // Raw, unnormalized features for player, independent of model weights:
    // 0: minimum ten-piece/ten-goal assignment distance SUM (Hungarian).
    // 1: independently minimum assignment bottleneck (threshold matching).
    // 2: own pieces in own home.
    // 3: sum over own pieces OUTSIDE own goal of max(0, d - 2), where d is
    //    distance to the nearest OTHER occupied cell, including enemy pieces.
    // 4: own pieces in own goal.
    // 5: sum of own occupied goal depths; depth is the minimum distance to
    //    any cell outside that goal (boundary depth is 1), as in Evaluator.
    // 6: enemy pieces in own goal.
    // 7: own pieces OUTSIDE own goal with no legal step or jump endpoint.
    //    Classic home reentry is forbidden only when the source is outside
    //    home, and only at the final endpoint; intermediate home is allowed.
    //    Jump supports are frozen, excluding the moving source. Goal exit is
    //    legal; this is immobility, not safe escape or one-turn home evacuation.
    // Distances are BoardTopology::distance, cached immutably per layout.
    // Requires classic rules, ten pieces per side, and a valid Player;
    // otherwise throws std::invalid_argument. Does not generate legal moves.
    CompletionFeatures features(
        const BoardTopology& board,
        const GameState& state,
        Player player
    ) const;

    // Own score minus opponent score, where each side's score is
    // -w0*f0 - w1*f1 - w2*f2 - w3*f3 + w4*f4 + w5*f5 - w6*f6 - w7*f7.
    // Validates weights/state even at terminal positions, then applies
    // Rules::result wins as +/-1e6. No normalization, gating, or saturation.
    // Scores outside finite double range throw std::overflow_error.
    double evaluate(
        const BoardTopology& board,
        const GameState& state,
        Player perspective
    ) const;
};

} // namespace diamond_star
