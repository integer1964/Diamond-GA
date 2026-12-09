#include "diamond_star/match_runner.hpp"

#include "diamond_star/position_key.hpp"
#include "diamond_star/rules.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace diamond_star {
namespace {

bool isLegalSelection(
    const std::vector<Move>& legalMoves,
    const Move& selected
) {
    return std::find(legalMoves.begin(), legalMoves.end(), selected)
        != legalMoves.end();
}

std::uint64_t mixedSeed(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

} // namespace

MatchRunner::MatchRunner(
    const BoardTopology& board,
    const MoveGenerator& generator,
    const Evaluator& evaluator
)
    : board_(board), generator_(generator), evaluator_(evaluator) {}

MatchRecord MatchRunner::play(
    Agent& redAgent,
    Agent& greenAgent,
    const MatchOptions& options
) const {
    return playFromState(
        redAgent,
        greenAgent,
        GameState::initial(board_, options.ruleVariant),
        options
    );
}

MatchRecord MatchRunner::playFromState(
    Agent& redAgent,
    Agent& greenAgent,
    const GameState& initialState,
    const MatchOptions& options
) const {
    if (initialState.ruleVariant() != options.ruleVariant) {
        throw std::invalid_argument("Initial state rule variant does not match match options");
    }
    if (initialState.ruleVariant() != RuleVariant::Classic
        && initialState.ruleLayout() != board_.duelLayout()) {
        throw std::invalid_argument("Initial state rule layout does not match match board");
    }
    MatchRecord record;
    record.redAgent = redAgent.name();
    record.greenAgent = greenAgent.name();

    redAgent.reset();
    greenAgent.reset();
    std::mt19937_64 redRandom(
        mixedSeed(options.seed ^ 0xD1A40D5EEDULL)
    );
    std::mt19937_64 greenRandom(
        mixedSeed(options.seed ^ 0x6A33E05EEDULL)
    );
    GameState state = initialState;
    record.states.push_back(state);
    redAgent.observe(state);
    greenAgent.observe(state);

    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> visits;
    visits[positionKey(state)] = 1;
    record.maximumVisitCount = 1;

    bool finished = false;
    for (std::size_t ply = 0; ply < options.maxPlies; ++ply) {
        const GameResult before = Rules::result(state, board_);
        if (before == GameResult::RedWin || before == GameResult::GreenWin) {
            record.outcome = before == GameResult::RedWin
                ? MatchOutcome::RedWin
                : MatchOutcome::GreenWin;
            finished = true;
            break;
        }

        const std::vector<Move> legalMoves = generator_.generate(state);
        if (legalMoves.empty()) {
            record.outcome = MatchOutcome::NoMoveUnresolved;
            finished = true;
            break;
        }

        const Player player = state.turn();
        Agent& agent = player == Player::Red ? redAgent : greenAgent;
        std::mt19937_64& random = player == Player::Red
            ? redRandom : greenRandom;
        SearchStats stats;
        const Move move = agent.chooseMove(
            state, options.budget, random, stats
        );
        if (!isLegalSelection(legalMoves, move)) {
            throw std::runtime_error(agent.name() + " selected an illegal move");
        }
        if (options.moveObserver) {
            options.moveObserver(ply, state, agent, move, stats);
        }

        Rules::apply(state, move);
        record.moves.push_back({player, move, stats});
        record.states.push_back(state);
        redAgent.observe(state);
        greenAgent.observe(state);

        const PositionKey key = positionKey(state);
        std::size_t& count = visits[key];
        if (count != 0) {
            ++record.repeatedPositions;
            if (!record.firstRepeatedPly) {
                record.firstRepeatedPly = ply + 1;
            }
        }
        ++count;
        record.maximumVisitCount = std::max(record.maximumVisitCount, count);

        const GameResult after = Rules::result(state, board_);
        if (after != GameResult::Ongoing) {
            record.outcome = after == GameResult::RedWin
                ? MatchOutcome::RedWin
                : MatchOutcome::GreenWin;
            finished = true;
            break;
        }
    }

    if (!finished) {
        // A resumed swap win stays terminal even with a zero-ply cap.
        // Keep the historical zero-ply behavior for classic matches.
        const GameResult finalResult = state.ruleVariant() == RuleVariant::Classic
            ? GameResult::Ongoing : Rules::result(state, board_);
        record.outcome = finalResult == GameResult::RedWin ? MatchOutcome::RedWin
            : finalResult == GameResult::GreenWin ? MatchOutcome::GreenWin
            : MatchOutcome::PlyLimitUnresolved;
    }
    record.finalState = state;
    record.uniquePositions = visits.size();
    record.redProgress = evaluator_.breakdown(state, Player::Red);
    record.greenProgress = evaluator_.breakdown(state, Player::Green);
    return record;
}

const char* matchOutcomeName(MatchOutcome outcome) {
    switch (outcome) {
    case MatchOutcome::RedWin:
        return "RED_WIN";
    case MatchOutcome::GreenWin:
        return "GREEN_WIN";
    case MatchOutcome::PlyLimitUnresolved:
        return "PLY_LIMIT_UNRESOLVED";
    case MatchOutcome::NoMoveUnresolved:
        return "NO_MOVE_UNRESOLVED";
    }
    return "UNKNOWN";
}

} // namespace diamond_star
