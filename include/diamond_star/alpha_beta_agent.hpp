#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/evaluator.hpp"
#include "diamond_star/move_generator.hpp"
#include "diamond_star/position_key.hpp"

#include <cstddef>
#include <optional>
#include <unordered_map>

namespace diamond_star {

struct AlphaBetaConfig {
    std::size_t maximumDepth{16};
    bool useTranspositionTable{true};
    bool usePathRepetitionValue{true};
    double repetitionValue{0.0};
    bool useGameHistoryPenalty{true};
    double gameHistoryPenalty{20.0};
    double rootScoreJitter{0.0};
    // Search-local killer/history/root-PV ordering. With rootScoreJitter > 0,
    // also verify apparent root ties with a full window before random selection.
    // False preserves legacy ordering and tie handling.
    bool useLearnedMoveOrdering{false};
};

class AlphaBetaAgent final : public Agent {
public:
    AlphaBetaAgent(
        const MoveGenerator& generator,
        const Evaluator& evaluator,
        AlphaBetaConfig config = {}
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

    const AlphaBetaConfig& config() const;
    // Zero/empty until an iteration completes, including immediate-win returns.
    std::size_t lastCompletedDepth() const;
    std::optional<double> lastCompletedValue() const;

private:
    const MoveGenerator& generator_;
    const Evaluator& evaluator_;
    AlphaBetaConfig config_;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> gameHistory_;
    std::optional<PositionKey> lastObserved_;
    std::size_t lastCompletedDepth_{};
    std::optional<double> lastCompletedValue_;
};

} // namespace diamond_star
