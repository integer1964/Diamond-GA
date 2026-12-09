#pragma once

#include "diamond_star/board.hpp"
#include "diamond_star/move_generator.hpp"
#include "diamond_star/learned_evaluator.hpp"
#include "diamond_star/completion_evaluator.hpp"
#include "diamond_star/phase.hpp"
#include "diamond_star/state.hpp"

#include <array>
#include <optional>
#include <vector>

namespace diamond_star {

struct EvaluationWeights {
    double assignmentDistance{1.0};
    double bottleneckDistance{0.14624862011823123};
    double isolationDistance{0.20592775783879874};
    double goalPieces{3.75};
    double deepGoalScore{0.0};
    double goalOrderViolations{0.0};
    double goalEntryDestinations{0.0};
    double homePieces{0.44658156520588954};
    double mobility{0.05900084759087301};
    double jumpMobility{0.04373241586615205};
    double blockedGoalCells{0.36365961117315027};
    bool phaseGateLateGameFeatures{true};
};

struct PhaseEvaluationWeights {
    EvaluationWeights opening{};
    EvaluationWeights middlegame{};
    EvaluationWeights endgame{};
    PhaseRouterConfig router{};
};

struct EvaluationBreakdown {
    int assignmentDistance{};
    int bottleneckDistance{};
    int isolationDistance{};
    int goalPieces{};
    int deepGoalScore{};
    int goalOrderViolations{};
    int goalEntryDestinations{};
    int homePieces{};
    int mobility{};
    int jumpMobility{};
    int blockedGoalCells{};
    Phase phase{Phase::Opening};
    PhaseBlend phaseBlend{};
    double total{};
};

class Evaluator {
public:
    Evaluator(
        const BoardTopology& board,
        const MoveGenerator& generator,
        EvaluationWeights weights = {}
    );
    Evaluator(
        const BoardTopology& board,
        const MoveGenerator& generator,
        PhaseEvaluationWeights weights
    );
    Evaluator(
        const BoardTopology& board,
        const MoveGenerator& generator,
        LearnedEvaluationModel model
    );
    Evaluator(const BoardTopology& board, const MoveGenerator& generator,
              CompletionEvaluationModel model);

    double evaluate(const GameState& state, Player perspective) const;
    double evaluateFast(const GameState& state, Player perspective) const;
    double evaluateSolo(const GameState& state, Player player) const;
    int assignmentDistance(const GameState& state, Player player) const;
    int bottleneckDistance(const GameState& state, Player player) const;
    int isolationDistance(const GameState& state, Player player) const;
    int goalOccupancy(const GameState& state, Player player) const;
    int deepGoalScore(const GameState& state, Player player) const;
    int goalOrderViolations(const GameState& state, Player player) const;
    int goalEntryDestinations(
        const std::vector<Move>& moves,
        Player player
    ) const;
    EvaluationBreakdown breakdown(
        const GameState& state,
        Player player
    ) const;

    const EvaluationWeights& weights() const;
    const std::optional<PhaseEvaluationWeights>& phaseWeights() const;
    const PhaseRouter& phaseRouter() const;
    const BoardTopology& board() const;
    const std::optional<LearnedEvaluationModel>& learnedModel() const;
    const std::optional<CompletionEvaluationModel>& completionModel() const;

private:
    struct AssignmentMetrics {
        int totalDistance{};
        int bottleneckDistance{};
    };

    AssignmentMetrics assignmentMetrics(
        const GameState& state,
        Player player
    ) const;

    const BoardTopology& board_;
    const MoveGenerator& generator_;
    EvaluationWeights weights_;
    std::optional<PhaseEvaluationWeights> phaseWeights_;
    std::optional<LearnedEvaluationModel> learnedModel_;
    std::optional<CompletionEvaluationModel> completionModel_;
    PhaseRouter phaseRouter_;
    std::array<std::array<int, BoardTopology::CellCount>, 2> goalDepths_{};
};

} // namespace diamond_star
