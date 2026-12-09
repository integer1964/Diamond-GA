#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/board.hpp"
#include "diamond_star/evaluator.hpp"
#include "diamond_star/move_generator.hpp"
#include "diamond_star/state.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace diamond_star {

inline constexpr std::size_t DefaultMaxPlies = 250;

enum class MatchOutcome {
    RedWin,
    GreenWin,
    PlyLimitUnresolved,
    NoMoveUnresolved,
};

struct MatchOptions {
    std::uint64_t seed{1};
    std::size_t maxPlies{DefaultMaxPlies};
    SearchBudget budget{2'000, std::chrono::milliseconds{1'000}};
    std::function<void(std::size_t, const GameState&, const Agent&,
                       const Move&, const SearchStats&)> moveObserver{};
    RuleVariant ruleVariant{RuleVariant::Classic};
};

struct PlayedMove {
    Player player;
    Move move;
    SearchStats stats;
};

struct MatchRecord {
    std::string redAgent;
    std::string greenAgent;
    MatchOutcome outcome{MatchOutcome::PlyLimitUnresolved};
    GameState finalState{};
    std::vector<GameState> states;
    std::vector<PlayedMove> moves;
    std::size_t uniquePositions{};
    std::size_t repeatedPositions{};
    std::size_t maximumVisitCount{};
    std::optional<std::size_t> firstRepeatedPly;
    EvaluationBreakdown redProgress{};
    EvaluationBreakdown greenProgress{};
};

class MatchRunner {
public:
    MatchRunner(
        const BoardTopology& board,
        const MoveGenerator& generator,
        const Evaluator& evaluator
    );

    MatchRecord play(
        Agent& redAgent,
        Agent& greenAgent,
        const MatchOptions& options
    ) const;
    MatchRecord playFromState(
        Agent& redAgent,
        Agent& greenAgent,
        const GameState& initialState,
        const MatchOptions& options
    ) const;

private:
    const BoardTopology& board_;
    const MoveGenerator& generator_;
    const Evaluator& evaluator_;
};

const char* matchOutcomeName(MatchOutcome outcome);

} // namespace diamond_star
