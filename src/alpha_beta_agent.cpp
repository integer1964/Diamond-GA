#include "diamond_star/alpha_beta_agent.hpp"

#include "diamond_star/rules.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace diamond_star {
namespace {

constexpr double TerminalScore = 1'000'000.0;
constexpr double Infinity = std::numeric_limits<double>::infinity();

enum class BoundType {
    Exact,
    Lower,
    Upper,
};

struct TranspositionEntry {
    std::size_t depth{};
    double value{};
    BoundType bound{BoundType::Exact};
    Move bestMove{};
    bool hasBestMove{};
};

struct SearchResult {
    double value{};
    bool complete{};
};

struct RootResult {
    std::vector<std::size_t> bestIndices;
    double bestValue{-Infinity};
    bool complete{};
};

struct OrderedMove {
    Move move;
    double priority{};
    unsigned orderingClass{};
    std::uint32_t history{};
};

struct LearnedMoveOrdering {
    std::vector<std::array<std::optional<std::size_t>, 2>> killers;
    std::unordered_map<std::size_t, std::uint32_t> history;
    std::optional<Move> completedRootPv;

    static std::size_t key(Player player, const Move& move) {
        constexpr std::size_t MoveTypes =
            static_cast<std::size_t>(MoveType::GoalSwap) + 1;
        return ((static_cast<std::size_t>(player) * MoveTypes
                 + static_cast<std::size_t>(move.type))
                * BoardTopology::CellCount + move.from)
            * BoardTopology::CellCount + move.to;
    }

    unsigned killerRank(std::size_t moveKey, std::size_t ply) const {
        if (ply >= killers.size()) return 0;
        if (killers[ply][0] == moveKey) return 2;
        if (killers[ply][1] == moveKey) return 1;
        return 0;
    }

    std::uint32_t historyScore(std::size_t moveKey) const {
        const auto found = history.find(moveKey);
        return found == history.end() ? 0 : found->second;
    }

    void recordCutoff(Player player, const Move& move, std::size_t depth,
                      std::size_t ply) {
        const auto moveKey = key(player, move);
        if (killers.size() <= ply) killers.resize(ply + 1);
        auto& slots = killers[ply];
        if (slots[0] != moveKey) {
            slots[1] = slots[0];
            slots[0] = moveKey;
        }
        // Bound both the depth-square bonus and accumulation before arithmetic.
        constexpr std::uint32_t HistoryLimit = 1'000'000;
        const auto boundedDepth = static_cast<std::uint32_t>(
            std::min<std::size_t>(depth, 256)
        );
        auto& score = history[moveKey];
        score += std::min(boundedDepth * boundedDepth, HistoryLimit - score);
    }
};

struct SearchContext {
    const MoveGenerator& generator;
    const Evaluator& evaluator;
    const AlphaBetaConfig& config;
    const SearchBudget& budget;
    Player rootPlayer;
    SearchStats& stats;
    std::chrono::steady_clock::time_point start;
    const std::unordered_map<PositionKey, std::size_t, PositionKeyHash>&
        gameHistory;
    std::unordered_map<PositionKey, TranspositionEntry, PositionKeyHash>
        transpositions;
    LearnedMoveOrdering learnedOrdering;

    bool budgetReached() {
        const bool evaluationLimit = budget.maxEvaluations != 0
            && stats.evaluatedStates >= budget.maxEvaluations;
        const bool timeLimit = budget.timeLimit.count() != 0
            && std::chrono::steady_clock::now() - start >= budget.timeLimit;
        if (evaluationLimit || timeLimit) {
            stats.budgetExhausted = true;
            return true;
        }
        return false;
    }

    SearchResult evaluateLeaf(const GameState& state) {
        if (budgetReached()) {
            return {0.0, false};
        }
        ++stats.evaluatedStates;
        return {evaluator.evaluate(state, rootPlayer), true};
    }
};

double terminalValue(
    GameResult result,
    Player rootPlayer,
    std::size_t ply
) {
    const bool rootWon = (result == GameResult::RedWin
                          && rootPlayer == Player::Red)
        || (result == GameResult::GreenWin
            && rootPlayer == Player::Green);
    return rootWon
        ? TerminalScore - static_cast<double>(ply)
        : -TerminalScore + static_cast<double>(ply);
}

int nearestGoalDistance(
    const BoardTopology& board,
    Player player,
    Cell cell
) {
    int best = std::numeric_limits<int>::max();
    const Bitboard goal = board.goal(player);
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell target = static_cast<Cell>(index);
        if (contains(goal, target)) {
            best = std::min(best, board.distance(cell, target));
        }
    }
    return best;
}

double movePriority(
    const GameState& state,
    const Move& move,
    const Evaluator& evaluator
) {
    const BoardTopology& board = evaluator.board();
    const Player mover = state.turn();
    const Bitboard goal = board.goal(mover);
    const Bitboard home = board.home(mover);
    const int progress = nearestGoalDistance(board, mover, move.from)
        - nearestGoalDistance(board, mover, move.to);

    double priority = 20.0 * static_cast<double>(progress);
    if (!contains(goal, move.from) && contains(goal, move.to)) {
        priority += 120.0;
    }
    if (contains(goal, move.from) && !contains(goal, move.to)) {
        priority -= 160.0;
    }
    if (contains(home, move.from) && !contains(home, move.to)) {
        priority += 25.0;
    }
    if (move.type == MoveType::Jump) {
        priority += 2.0 * static_cast<double>(move.path.size());
    }
    return priority;
}

std::vector<Move> orderedMoves(
    const GameState& state,
    const std::vector<Move>& moves,
    const Evaluator& evaluator,
    const std::optional<Move>& preferred,
    const LearnedMoveOrdering* learned = nullptr,
    std::size_t ply = 0
) {
    std::vector<OrderedMove> ordered;
    ordered.reserve(moves.size());
    for (const Move& move : moves) {
        double priority = movePriority(state, move, evaluator);
        if (preferred && move == *preferred) {
            priority += 1'000'000.0;
        }
        ordered.push_back({move, priority});
        if (learned) {
            const auto moveKey = LearnedMoveOrdering::key(state.turn(), move);
            auto& candidate = ordered.back();
            candidate.orderingClass = preferred && move == *preferred
                ? 3 : learned->killerRank(moveKey, ply);
            candidate.history = learned->historyScore(moveKey);
        }
    }
    if (learned) {
        // Only reorder freshly generated legal moves; never replay a cached path.
        std::stable_sort(
            ordered.begin(), ordered.end(),
            [](const OrderedMove& left, const OrderedMove& right) {
                if (left.orderingClass != right.orderingClass) {
                    return left.orderingClass > right.orderingClass;
                }
                if (left.history != right.history) {
                    return left.history > right.history;
                }
                return left.priority > right.priority;
            }
        );
    } else {
        std::stable_sort(
            ordered.begin(), ordered.end(),
            [](const OrderedMove& left, const OrderedMove& right) {
                return left.priority > right.priority;
            }
        );
    }

    std::vector<Move> result;
    result.reserve(ordered.size());
    for (OrderedMove& candidate : ordered) {
        result.push_back(std::move(candidate.move));
    }
    return result;
}

SearchResult search(
    GameState& state,
    std::size_t depth,
    std::size_t ply,
    double alpha,
    double beta,
    std::unordered_set<PositionKey, PositionKeyHash>& path,
    SearchContext& context
) {
    context.stats.maximumDepthReached = std::max(
        context.stats.maximumDepthReached, ply
    );
    if (context.budgetReached()) {
        return {0.0, false};
    }

    const GameResult gameResult = Rules::result(
        state, context.evaluator.board()
    );
    if (gameResult != GameResult::Ongoing) {
        return {terminalValue(gameResult, context.rootPlayer, ply), true};
    }
    if (depth == 0) {
        return context.evaluateLeaf(state);
    }

    const PositionKey key = positionKey(state);
    const double originalAlpha = alpha;
    const double originalBeta = beta;
    std::optional<Move> preferred;
    auto transposition = context.transpositions.find(key);
    if (context.config.useTranspositionTable
        && transposition != context.transpositions.end()) {
        if (transposition->second.hasBestMove) {
            preferred = transposition->second.bestMove;
        }
        if (!context.config.usePathRepetitionValue
            && transposition->second.depth >= depth) {
            ++context.stats.transpositionHits;
            const TranspositionEntry& entry = transposition->second;
            if (entry.bound == BoundType::Exact) {
                return {entry.value, true};
            }
            if (entry.bound == BoundType::Lower) {
                alpha = std::max(alpha, entry.value);
            } else {
                beta = std::min(beta, entry.value);
            }
            if (alpha >= beta) {
                return {entry.value, true};
            }
        }
    }

    const std::vector<Move> generated = context.generator.generate(state);
    context.stats.generatedNodes += generated.size();
    if (generated.empty()) {
        return context.evaluateLeaf(state);
    }
    const std::vector<Move> moves = orderedMoves(
        state, generated, context.evaluator, preferred,
        context.config.useLearnedMoveOrdering ? &context.learnedOrdering : nullptr,
        ply
    );
    const bool maximizing = state.turn() == context.rootPlayer;
    double best = maximizing ? -Infinity : Infinity;
    Move bestMove = moves.front();
    bool found = false;

    for (const Move& move : moves) {
        if (context.budgetReached()) {
            return {0.0, false};
        }

        const Undo undo = Rules::apply(state, move);
        const PositionKey childKey = positionKey(state);
        SearchResult child;
        if (context.config.usePathRepetitionValue
            && path.contains(childKey)) {
            ++context.stats.repetitionHits;
            child = {context.config.repetitionValue, true};
        } else {
            const bool inserted = path.insert(childKey).second;
            child = search(
                state, depth - 1, ply + 1, alpha, beta, path, context
            );
            if (inserted) {
                path.erase(childKey);
            }
        }
        Rules::undo(state, undo);
        if (!child.complete) {
            return {0.0, false};
        }

        if (!found || (maximizing ? child.value > best : child.value < best)) {
            best = child.value;
            bestMove = move;
            found = true;
        }
        if (maximizing) {
            alpha = std::max(alpha, best);
        } else {
            beta = std::min(beta, best);
        }
        if (alpha >= beta) {
            ++context.stats.alphaBetaCutoffs;
            if (context.config.useLearnedMoveOrdering) {
                context.learnedOrdering.recordCutoff(state.turn(), move, depth, ply);
            }
            break;
        }
    }

    if (context.config.useTranspositionTable && found) {
        BoundType bound = BoundType::Exact;
        if (best <= originalAlpha) {
            bound = BoundType::Upper;
        } else if (best >= originalBeta) {
            bound = BoundType::Lower;
        }
        TranspositionEntry entry{depth, best, bound, bestMove, true};
        // Recursive insertions can rehash the table and invalidate iterators.
        const auto stored = context.transpositions.find(key);
        if (stored == context.transpositions.end()
            || stored->second.depth <= depth) {
            context.transpositions[key] = std::move(entry);
        }
    }
    return {best, true};
}

RootResult searchRoot(
    const GameState& root,
    const std::vector<Move>& legalMoves,
    std::size_t depth,
    SearchContext& context
) {
    GameState state = root;
    std::optional<Move> preferred;
    const auto rootEntry = context.transpositions.find(positionKey(root));
    if (rootEntry != context.transpositions.end()
        && rootEntry->second.hasBestMove) {
        preferred = rootEntry->second.bestMove;
    }
    if (context.config.useLearnedMoveOrdering
        && context.learnedOrdering.completedRootPv) {
        preferred = context.learnedOrdering.completedRootPv;
    }
    const std::vector<Move> moves = orderedMoves(
        root, legalMoves, context.evaluator, preferred,
        context.config.useLearnedMoveOrdering ? &context.learnedOrdering : nullptr
    );
    RootResult result;
    std::unordered_set<PositionKey, PositionKeyHash> path;
    path.insert(positionKey(root));
    Move bestMove = moves.front();
    double rootAlpha = -Infinity;

    for (std::size_t index = 0; index < moves.size(); ++index) {
        if (context.budgetReached()) {
            return result;
        }
        const Move& move = moves[index];
        const Undo undo = Rules::apply(state, move);
        const PositionKey childKey = positionKey(state);
        double historyPenalty = 0.0;
        if (context.config.useGameHistoryPenalty) {
            const auto historical = context.gameHistory.find(childKey);
            if (historical != context.gameHistory.end()) {
                historyPenalty = context.config.gameHistoryPenalty
                    * static_cast<double>(historical->second);
            }
        }
        SearchResult child;
        if (context.config.usePathRepetitionValue && path.contains(childKey)) {
            ++context.stats.repetitionHits;
            child = {context.config.repetitionValue, true};
        } else {
            path.insert(childKey);
            child = search(
                state,
                depth - 1,
                1,
                rootAlpha + historyPenalty,
                Infinity,
                path,
                context
            );
            // A minimizing child's fail-low value is only an upper bound. It
            // cannot be randomly selected as a tie without full-window checking.
            // Reuse the path and budget; an interrupted re-search discards this
            // iteration. Leaves are exact; zero jitter keeps the first best move.
            if (context.config.useLearnedMoveOrdering && context.config.rootScoreJitter > 0.0
                && depth > 1
                && child.complete && !result.bestIndices.empty()
                && std::abs(child.value - historyPenalty - result.bestValue) < 1e-9) {
                child = search(state, depth - 1, 1, -Infinity, Infinity, path, context);
            }
            path.erase(childKey);
        }

        if (child.complete && historyPenalty > 0.0) {
            child.value -= historyPenalty;
            ++context.stats.repetitionHits;
        }
        Rules::undo(state, undo);
        if (!child.complete) {
            return result;
        }

        if (result.bestIndices.empty() || child.value > result.bestValue) {
            result.bestValue = child.value;
            result.bestIndices.assign(1, index);
            bestMove = move;
        } else if (std::abs(child.value - result.bestValue) < 1e-9) {
            result.bestIndices.push_back(index);
        }
        rootAlpha = std::max(rootAlpha, result.bestValue);
    }

    result.complete = true;
    if (context.config.useTranspositionTable) {
        context.transpositions[positionKey(root)] = {
            depth, result.bestValue, BoundType::Exact, bestMove, true
        };
    }

    // Indices refer to the ordered vector. Return it through the original
    // legal-move vector by replacing the selected slots with exact matches.
    std::vector<std::size_t> originalIndices;
    originalIndices.reserve(result.bestIndices.size());
    for (const std::size_t orderedIndex : result.bestIndices) {
        const auto found = std::find(
            legalMoves.begin(), legalMoves.end(), moves[orderedIndex]
        );
        originalIndices.push_back(static_cast<std::size_t>(
            std::distance(legalMoves.begin(), found)
        ));
    }
    result.bestIndices = std::move(originalIndices);
    return result;
}

} // namespace

AlphaBetaAgent::AlphaBetaAgent(
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    AlphaBetaConfig config
)
    : generator_(generator), evaluator_(evaluator), config_(config) {
    if (config_.maximumDepth == 0) {
        throw std::invalid_argument("Alpha-Beta maximum depth must be positive");
    }
    if (!std::isfinite(config_.repetitionValue)) {
        throw std::invalid_argument("Alpha-Beta repetition value must be finite");
    }
    if (!std::isfinite(config_.gameHistoryPenalty)
        || config_.gameHistoryPenalty < 0.0) {
        throw std::invalid_argument(
            "Alpha-Beta history penalty must be finite and nonnegative"
        );
    }
    if (!std::isfinite(config_.rootScoreJitter)
        || config_.rootScoreJitter < 0.0) {
        throw std::invalid_argument(
            "Alpha-Beta root jitter must be finite and nonnegative"
        );
    }
}

std::string AlphaBetaAgent::name() const {
    std::ostringstream output;
    output << "alphabeta-id-d" << config_.maximumDepth;
    if (config_.useTranspositionTable) {
        output << "-tt";
    }
    if (config_.usePathRepetitionValue) {
        output << "-draw";
    }
    if (config_.useGameHistoryPenalty) {
        output << "-gh";
    }
    output << "-j" << config_.rootScoreJitter;
    if (config_.useLearnedMoveOrdering) {
        output << "-learned-order";
        if (config_.rootScoreJitter > 0.0) {
            output << "-verified-ties";
        }
    }
    return output.str();
}

void AlphaBetaAgent::reset() {
    gameHistory_.clear();
    lastObserved_.reset();
    lastCompletedDepth_ = 0;
    lastCompletedValue_.reset();
}

void AlphaBetaAgent::observe(const GameState& state) {
    const PositionKey key = positionKey(state);
    if (lastObserved_ && *lastObserved_ == key) {
        return;
    }
    ++gameHistory_[key];
    lastObserved_ = key;
}

Move AlphaBetaAgent::chooseMove(
    const GameState& state,
    const SearchBudget& budget,
    std::mt19937_64& random,
    SearchStats& stats
) {
    stats = {};
    lastCompletedDepth_ = 0;
    lastCompletedValue_.reset();
    const auto start = std::chrono::steady_clock::now();
    observe(state);
    const std::vector<Move> legalMoves = generator_.generate(state);
    stats.generatedNodes += legalMoves.size();
    if (legalMoves.empty()) {
        throw std::runtime_error("AlphaBetaAgent has no legal move");
    }

    GameState immediateState = state;
    for (const Move& move : legalMoves) {
        const Undo undo = Rules::apply(immediateState, move);
        const GameResult result = Rules::result(
            immediateState, evaluator_.board()
        );
        Rules::undo(immediateState, undo);
        if ((result == GameResult::RedWin && state.turn() == Player::Red)
            || (result == GameResult::GreenWin
                && state.turn() == Player::Green)) {
            stats.elapsed = std::chrono::steady_clock::now() - start;
            return move;
        }
    }

    SearchContext context{
        generator_, evaluator_, config_, budget, state.turn(), stats, start,
        gameHistory_, {}, {}
    };
    std::vector<std::size_t> selectedIndices;
    for (std::size_t depth = 1; depth <= config_.maximumDepth; ++depth) {
        const RootResult iteration = searchRoot(
            state, legalMoves, depth, context
        );
        if (!iteration.complete) {
            break;
        }
        selectedIndices = iteration.bestIndices;
        lastCompletedDepth_ = depth;
        lastCompletedValue_ = iteration.bestValue;
        if (config_.useLearnedMoveOrdering) {
            context.learnedOrdering.completedRootPv = legalMoves[selectedIndices.front()];
        }
        if (std::abs(iteration.bestValue) > 900'000.0) {
            break;
        }
    }

    if (selectedIndices.empty()) {
        const std::vector<Move> fallback = orderedMoves(
            state, legalMoves, evaluator_, std::nullopt
        );
        const auto found = std::find(
            legalMoves.begin(), legalMoves.end(), fallback.front()
        );
        selectedIndices.push_back(static_cast<std::size_t>(
            std::distance(legalMoves.begin(), found)
        ));
        stats.usedPolicyFallback = true;
    }

    std::size_t selected = selectedIndices.front();
    if (config_.rootScoreJitter > 0.0 && selectedIndices.size() > 1) {
        std::uniform_int_distribution<std::size_t> distribution(
            0, selectedIndices.size() - 1
        );
        selected = selectedIndices[distribution(random)];
    }
    stats.elapsed = std::chrono::steady_clock::now() - start;
    return legalMoves[selected];
}

const AlphaBetaConfig& AlphaBetaAgent::config() const {
    return config_;
}

std::size_t AlphaBetaAgent::lastCompletedDepth() const {
    return lastCompletedDepth_;
}

std::optional<double> AlphaBetaAgent::lastCompletedValue() const {
    return lastCompletedValue_;
}

} // namespace diamond_star
