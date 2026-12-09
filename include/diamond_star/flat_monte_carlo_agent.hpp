#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/evaluator.hpp"
#include "diamond_star/move_generator.hpp"
#include "diamond_star/position_key.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

namespace diamond_star {

struct FlatMonteCarloConfig {
    std::size_t rolloutDepth{18};
    std::size_t rootCandidateLimit{16};
    std::size_t maximumRollouts{2'000};
    double worstProfileWeight{0.35};
    double rolloutExplorationProbability{0.18};
    bool usePathRepetitionValue{true};
    double repetitionValue{0.0};
    bool useGameHistoryPenalty{true};
    double gameHistoryPenalty{20.0};
    double rootScoreJitter{0.0};

    // Opt-in candidate implementation, not a strength claim. Legacy ignores scale.
    // Enhanced rootCandidateLimit == 0 retains every legal root move.
    bool useAdaptiveSampling{false};
    // Enhanced utility: terminal +/-1; otherwise tanh(evaluation / scale).
    // repetitionValue and policy-only fallback use the same tanh conversion.
    // Subtract tanh(gameHistoryPenalty / scale) per real-history visit from
    // the root score (not from rollout utility); jitter's uniform half-width
    // is tanh(rootScoreJitter / scale). Root scores may therefore exceed [-1,1].
    double rolloutUtilityScale{100.0};
    // Intended study preset: adaptive=true, scale=20, root limit=16, depth=18;
    // evaluation cap=1000 (not necessarily all spent), or time limit=50ms.
};

struct FlatMonteCarloRootSamples {
    Move move;
    // Race, GoalFirst, Structure. Every profile has completedBatches samples.
    std::array<double, 3> profileMeans{};
    std::size_t completedBatches{};
    double score{};
    bool active{};
};

struct FlatMonteCarloAdaptiveSearch {
    std::vector<FlatMonteCarloRootSamples> roots;
    std::size_t completedSweeps{};
    std::size_t halvingRounds{};
    // Completed rollout evaluations excluded by an interrupted whole-root sweep.
    std::size_t discardedRollouts{};
    std::size_t interruptedRollouts{};
    std::size_t immediateWinChecks{};
    std::size_t immediateWinOverrides{};
};

class FlatMonteCarloAgent final : public Agent {
public:
    FlatMonteCarloAgent(
        const MoveGenerator& generator,
        const Evaluator& evaluator,
        FlatMonteCarloConfig config = {}
    );

    std::string name() const override;
    void reset() override;
    void observe(const GameState& state) override;

    Move chooseMove(
        const GameState& state,
        const SearchBudget& budget,
        std::mt19937_64& random,
        SearchStats& stats
    ) override;

    const FlatMonteCarloConfig& config() const;
    // Empty for legacy searches and immediate root wins; reset on every search.
    // Enhanced sweeps commit all active roots' complete three-profile batches
    // atomically. An insufficient count budget for the first sweep spends no
    // leaf evaluations. No completed sweep means usedPolicyFallback is true;
    // timeout work is still charged. Interrupted later sweeps retain prior means.
    // Timed searches split remaining wall time across remaining halving stages,
    // ending each stage only at a completed sweep boundary; time is a soft cap
    // at non-preemptible generator/evaluator calls. Count-only search is seeded.
    const FlatMonteCarloAdaptiveSearch& lastAdaptiveSearch() const;

private:
    const MoveGenerator& generator_;
    const Evaluator& evaluator_;
    FlatMonteCarloConfig config_;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> gameHistory_;
    std::optional<PositionKey> lastObserved_;
    FlatMonteCarloAdaptiveSearch lastAdaptiveSearch_;
};

} // namespace diamond_star
