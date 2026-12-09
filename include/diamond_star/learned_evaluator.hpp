#pragma once

#include "diamond_star/types.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace diamond_star {

class BoardTopology;
class MoveGenerator;
class GameState;

struct LearnedEvaluationFeatures {
    std::vector<double> baseRed;
    std::vector<double> baseGreen;
    std::vector<double> odd;
    std::vector<double> even;
};

// Base ordering, with all distances measured by BoardTopology::distance:
// geometry (n = 7), separately for each player:
//   0: own pieces in own goal / 10
//   1: own pieces in own home / 10
//   2: sum of own pieces' nearest-own-goal distances / 120
//   3: maximum of those distances / 12 (zero for no pieces)
//   4: sum over goal cells NOT occupied by own pieces of the distance to the
//      nearest own piece OUTSIDE own goal / 120. Enemy-occupied targets count;
//      zero when there are no outside pieces (in particular, all finished).
//   5: sum of depths of own pieces in own goal / 40, where depth is the minimum
//      board distance to any cell outside that goal (boundary depth is 1).
//   6: opponent pieces in own goal / 10
// tactical (n = 11) appends, using generator.generate(state.withTurn(player)):
//   7: best positive gain / 12, gain = nearestGoal(from) - nearestGoal(to)
//   8: sum of the largest up to three positive action gains / (3 * 12), ALWAYS
//      dividing by three, with zero padding when fewer than three exist
//   9: distinct destinations of outside-goal -> inside-goal actions / 10
//  10: log1p(count of Jump actions with strictly positive gain) / log(601)
// completion (n = 12) uses CompletionEvaluationModel::features raw values:
//   0: assignment_distance_sum / 120
//   1: bottleneck_distance / 12
//   2: home_count / 10
//   3: isolation_distance_sum / 100
//   4: goal_count / 10
//   5: goal_depth_sum / 40
//   6: enemy_goal_count / 10
//   7: immobile_outside_goal_count / 10
//   8..11: exactly the tactical profile's features 7..10 above.
// Completion export names retain the raw feature names despite normalization;
// the final four names are identical to the tactical profile's final four.
// No clipping is applied. The caller supplies a matching board/generator and
// a classic state; completion requires exactly ten pieces per player.
//
// With rhoP = (1 - homeFractionP + goalFractionP) / 2, using indices (1, 0)
// for geometry/tactical and (2, 4) for completion, the RED-oriented vectors are:
// odd  = [baseRed-baseGreen, rhoR*baseRed-rhoG*baseGreen, turnSign]
// even = [(baseRed+baseGreen)/2, abs(baseRed-baseGreen), 1]
// turnSign is +1 for Red, -1 for Green; each vector has 2*n+1 elements.
// Swapping player roles AND their home/goal geometry negates odd and leaves
// even unchanged. Merely selecting another score perspective changes neither.
// Unsupported profiles/nonclassic states throw std::invalid_argument. No
// weights are needed. Nearest-goal distances/depths are cached per DuelLayout.
LearnedEvaluationFeatures learnedEvaluationFeatures(
    const BoardTopology& board,
    const MoveGenerator& generator,
    const GameState& state,
    std::string_view profile
);

// Outcome-trained win/unresolved evaluator; completion is opt-in, not an RL model.
class LearnedEvaluationModel {
public:
    std::string profile{"geometry"};
    int horizon{128};
    double scale{100};
    std::vector<double> oddWeights;
    std::vector<double> evenWeights;

    // Exact ordered export names for the base features documented above.
    static std::vector<std::string> baseFeatureNames(std::string_view profile);

    // Weights start empty: populate both with 15 (geometry), 23 (tactical), or
    // 25 (completion) finite values before inference/save. Throws
    // std::invalid_argument for unsupported profile, wrong dimensions,
    // nonfinite weights/scale, or
    // nonpositive horizon/scale. Horizon is label metadata, not a search limit.
    void validate() const;

    // Whitespace-separated, fixed-order format; no comments or extra tokens:
    // DIAMOND_LEARNED_EVAL_V1
    // profile <geometry|tactical|completion>
    // horizon <positive integer>
    // scale <positive finite double>
    // odd <count> <values...>
    // even <count> <values...>
    // END
    // save uses the classic locale and max_digits10. Malformed artifacts throw
    // std::invalid_argument; open/write failures throw std::runtime_error.
    static LearnedEvaluationModel load(const std::filesystem::path& path);
    void save(const std::filesystem::path& path) const;

    // Same extraction as the free function, using this model's profile only;
    // usable by an exporter even before weights have been assigned.
    LearnedEvaluationFeatures features(
        const BoardTopology& board,
        const MoveGenerator& generator,
        const GameState& state
    ) const;

    // Returns [P_Rwin, P_Gwin, P_unresolvedWithinH] from stable softmax(z,-z,u),
    // z = odd.dot(oddWeights), u = even.dot(evenWeights). Always model outputs,
    // including on terminal states: ONLY evaluate applies terminal overrides.
    // The feature overload consumes odd/even, not baseRed/baseGreen; the caller
    // must use this profile's feature ordering. Dimensions/finiteness checked.
    // Nonfinite accumulated logits throw std::overflow_error, never yield NaN.
    std::array<double, 3> probabilities(
        const LearnedEvaluationFeatures& extracted
    ) const;
    std::array<double, 3> probabilities(
        const BoardTopology& board,
        const MoveGenerator& generator,
        const GameState& state
    ) const;

    // scale * (P_ownwin - P_ownloss), exactly antisymmetric in perspective.
    // Nonclassic states throw std::invalid_argument, even when terminal.
    // Completion also requires ten pieces per side, even when terminal.
    // Rules::result wins override the model with +/-1e6 (after validation).
    // There is one numeric path: parent fast/precise integrations should both
    // call this function without approximating or dropping tactical features.
    double evaluate(
        const BoardTopology& board,
        const MoveGenerator& generator,
        const GameState& state,
        Player perspective
    ) const;
};

} // namespace diamond_star
