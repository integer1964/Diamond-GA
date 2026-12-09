#include "diamond_star/evaluator.hpp"

#include "diamond_star/rules.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace diamond_star {
namespace {

constexpr double WinScore = 1'000'000.0;

constexpr std::size_t playerIndex(Player player) {
    return player == Player::Red ? 0 : 1;
}

std::vector<Cell> cellsIn(Bitboard board) {
    std::vector<Cell> result;
    result.reserve(static_cast<std::size_t>(populationCount(board)));
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell cell = static_cast<Cell>(index);
        if (contains(board, cell)) {
            result.push_back(cell);
        }
    }
    return result;
}

double scoreBreakdown(
    const EvaluationBreakdown& result,
    const EvaluationWeights& weights
) {
    const bool phaseGated = weights.phaseGateLateGameFeatures;
    const bool useBottleneck = !phaseGated || result.goalPieces >= 8;
    const bool useGoalOrder = !phaseGated
        || (result.goalPieces >= 1 && result.goalPieces <= 6);
    const bool useGoalEntry = !phaseGated || result.goalPieces == 9;
    return
        -weights.assignmentDistance * result.assignmentDistance
        - (useBottleneck ? weights.bottleneckDistance : 0.0)
            * result.bottleneckDistance
        - weights.isolationDistance * result.isolationDistance
        + weights.goalPieces * result.goalPieces
        + (useGoalOrder ? weights.deepGoalScore : 0.0)
            * result.deepGoalScore
        - (useGoalOrder ? weights.goalOrderViolations : 0.0)
            * result.goalOrderViolations
        + (useGoalEntry ? weights.goalEntryDestinations : 0.0)
            * result.goalEntryDestinations
        - weights.homePieces * result.homePieces
        + weights.mobility * result.mobility
        + weights.jumpMobility * result.jumpMobility
        - weights.blockedGoalCells * result.blockedGoalCells;
}

} // namespace

Evaluator::Evaluator(
    const BoardTopology& board,
    const MoveGenerator& generator,
    EvaluationWeights weights
)
    : board_(board),
      generator_(generator),
      weights_(weights),
      phaseRouter_(board) {
    for (const Player player : {Player::Red, Player::Green}) {
        const Bitboard goal = board_.goal(player);
        auto& depths = goalDepths_[playerIndex(player)];
        for (std::size_t goalIndex = 0;
             goalIndex < BoardTopology::CellCount; ++goalIndex) {
            const Cell goalCell = static_cast<Cell>(goalIndex);
            if (!contains(goal, goalCell)) {
                continue;
            }
            int depth = std::numeric_limits<int>::max();
            for (std::size_t outsideIndex = 0;
                 outsideIndex < BoardTopology::CellCount; ++outsideIndex) {
                const Cell outside = static_cast<Cell>(outsideIndex);
                if (contains(goal, outside)) {
                    continue;
                }
                depth = std::min(
                    depth, board_.distance(goalCell, outside)
                );
            }
            depths[goalIndex] = depth;
        }
    }
}

Evaluator::Evaluator(
    const BoardTopology& board,
    const MoveGenerator& generator,
    PhaseEvaluationWeights weights
)
    : board_(board),
      generator_(generator),
      weights_(weights.middlegame),
      phaseWeights_(std::move(weights)),
      phaseRouter_(board, phaseWeights_->router) {
    for (const Player player : {Player::Red, Player::Green}) {
        const Bitboard goal = board_.goal(player);
        auto& depths = goalDepths_[playerIndex(player)];
        for (std::size_t goalIndex = 0;
             goalIndex < BoardTopology::CellCount; ++goalIndex) {
            const Cell goalCell = static_cast<Cell>(goalIndex);
            if (!contains(goal, goalCell)) {
                continue;
            }
            int depth = std::numeric_limits<int>::max();
            for (std::size_t outsideIndex = 0;
                 outsideIndex < BoardTopology::CellCount; ++outsideIndex) {
                const Cell outside = static_cast<Cell>(outsideIndex);
                if (contains(goal, outside)) {
                    continue;
                }
                depth = std::min(
                    depth, board_.distance(goalCell, outside)
                );
            }
            depths[goalIndex] = depth;
        }
    }
}

Evaluator::Evaluator(
    const BoardTopology& board,
    const MoveGenerator& generator,
    LearnedEvaluationModel model
) : Evaluator(board, generator, EvaluationWeights{}) {
    model.validate();
    learnedModel_ = std::move(model);
}

Evaluator::Evaluator(const BoardTopology& board, const MoveGenerator& generator,
                     CompletionEvaluationModel model)
    : Evaluator(board, generator, EvaluationWeights{}) {
    model.validate();
    completionModel_ = std::move(model);
}

double Evaluator::evaluate(
    const GameState& state,
    Player perspective
) const {
    if (completionModel_) return completionModel_->evaluate(board_, state, perspective);
    if (learnedModel_) {
        return learnedModel_->evaluate(board_, generator_, state, perspective);
    }
    const GameResult result = Rules::result(state, board_);
    if ((result == GameResult::RedWin && perspective == Player::Red)
        || (result == GameResult::GreenWin && perspective == Player::Green)) {
        return WinScore;
    }
    if ((result == GameResult::RedWin && perspective == Player::Green)
        || (result == GameResult::GreenWin && perspective == Player::Red)) {
        return -WinScore;
    }

    return breakdown(state, perspective).total
        - breakdown(state, opponent(perspective)).total;
}

double Evaluator::evaluateFast(
    const GameState& state,
    Player perspective
) const {
    if (completionModel_) return completionModel_->evaluate(board_, state, perspective);
    if (learnedModel_) {
        return learnedModel_->evaluate(board_, generator_, state, perspective);
    }
    const GameResult result = Rules::result(state, board_);
    if ((result == GameResult::RedWin && perspective == Player::Red)
        || (result == GameResult::GreenWin
            && perspective == Player::Green)) {
        return WinScore;
    }
    if ((result == GameResult::RedWin && perspective == Player::Green)
        || (result == GameResult::GreenWin
            && perspective == Player::Red)) {
        return -WinScore;
    }

    const auto fastBreakdown = [this, &state](Player player) {
        EvaluationBreakdown approximate;
        const Bitboard pieces = state.pieces(player);
        const Bitboard goal = board_.goal(player);
        for (std::size_t pieceIndex = 0;
             pieceIndex < BoardTopology::CellCount;
             ++pieceIndex) {
            const Cell piece = static_cast<Cell>(pieceIndex);
            if (!contains(pieces, piece)) {
                continue;
            }
            int nearest = std::numeric_limits<int>::max();
            for (std::size_t goalIndex = 0;
                 goalIndex < BoardTopology::CellCount;
                 ++goalIndex) {
                const Cell target = static_cast<Cell>(goalIndex);
                if (contains(goal, target)) {
                    nearest = std::min(
                        nearest, board_.distance(piece, target)
                    );
                }
            }
            approximate.assignmentDistance += nearest;
            approximate.bottleneckDistance = std::max(
                approximate.bottleneckDistance, nearest
            );
        }
        approximate.isolationDistance = isolationDistance(state, player);
        approximate.goalPieces = goalOccupancy(state, player);
        approximate.deepGoalScore = deepGoalScore(state, player);
        approximate.goalOrderViolations = goalOrderViolations(state, player);
        approximate.homePieces = populationCount(
            pieces & board_.home(player)
        );
        approximate.blockedGoalCells = populationCount(
            state.pieces(opponent(player)) & goal
        );
        approximate.phase = phaseRouter_.phase(state, player);
        approximate.phaseBlend = phaseRouter_.blend(state, player);
        if (phaseWeights_) {
            approximate.total =
                approximate.phaseBlend.opening
                    * scoreBreakdown(approximate, phaseWeights_->opening)
                + approximate.phaseBlend.middlegame
                    * scoreBreakdown(approximate, phaseWeights_->middlegame)
                + approximate.phaseBlend.endgame
                    * scoreBreakdown(approximate, phaseWeights_->endgame);
        } else {
            approximate.total = scoreBreakdown(approximate, weights_);
        }
        return approximate;
    };

    return fastBreakdown(perspective).total
        - fastBreakdown(opponent(perspective)).total;
}

double Evaluator::evaluateSolo(
    const GameState& state,
    Player player
) const {
    if (learnedModel_ || completionModel_) {
        throw std::invalid_argument("Learned duel evaluation does not support solo play");
    }
    if (Rules::hasWon(state, player, board_)) {
        return WinScore;
    }
    return breakdown(state, player).total;
}

Evaluator::AssignmentMetrics Evaluator::assignmentMetrics(
    const GameState& state,
    Player player
) const {
    const std::vector<Cell> pieces = cellsIn(state.pieces(player));
    const std::vector<Cell> targets = cellsIn(board_.goal(player));
    if (pieces.size() != targets.size()) {
        throw std::invalid_argument(
            "Assignment distance requires one piece per target cell"
        );
    }

    constexpr int Infinity = std::numeric_limits<int>::max() / 4;
    const std::size_t stateCount = std::size_t{1} << targets.size();
    std::vector<int> bestTotal(stateCount, Infinity);
    std::vector<int> bestBottleneck(stateCount, Infinity);
    bestTotal[0] = 0;
    bestBottleneck[0] = 0;

    for (std::size_t mask = 0; mask < stateCount; ++mask) {
        const std::size_t pieceIndex = static_cast<std::size_t>(
            std::popcount(mask)
        );
        if (pieceIndex >= pieces.size()) {
            continue;
        }

        for (std::size_t targetIndex = 0;
             targetIndex < targets.size(); ++targetIndex) {
            const std::size_t targetBit = std::size_t{1} << targetIndex;
            if ((mask & targetBit) != 0) {
                continue;
            }
            const std::size_t next = mask | targetBit;
            const int distance = board_.distance(
                pieces[pieceIndex], targets[targetIndex]
            );
            if (bestTotal[mask] != Infinity) {
                bestTotal[next] = std::min(
                    bestTotal[next], bestTotal[mask] + distance
                );
            }
            if (bestBottleneck[mask] != Infinity) {
                bestBottleneck[next] = std::min(
                    bestBottleneck[next],
                    std::max(bestBottleneck[mask], distance)
                );
            }
        }
    }
    return {bestTotal.back(), bestBottleneck.back()};
}

int Evaluator::assignmentDistance(
    const GameState& state,
    Player player
) const {
    return assignmentMetrics(state, player).totalDistance;
}

int Evaluator::bottleneckDistance(
    const GameState& state,
    Player player
) const {
    return assignmentMetrics(state, player).bottleneckDistance;
}

int Evaluator::isolationDistance(
    const GameState& state,
    Player player
) const {
    const std::vector<Cell> pieces = cellsIn(state.pieces(player));
    if (pieces.size() < 2) {
        return 0;
    }

    int total = 0;
    for (std::size_t pieceIndex = 0;
         pieceIndex < pieces.size(); ++pieceIndex) {
        int nearest = std::numeric_limits<int>::max();
        for (std::size_t otherIndex = 0;
             otherIndex < pieces.size(); ++otherIndex) {
            if (pieceIndex == otherIndex) {
                continue;
            }
            nearest = std::min(
                nearest,
                board_.distance(pieces[pieceIndex], pieces[otherIndex])
            );
        }
        total += nearest;
    }
    return total;
}

int Evaluator::goalOccupancy(
    const GameState& state,
    Player player
) const {
    return populationCount(state.pieces(player) & board_.goal(player));
}

int Evaluator::deepGoalScore(
    const GameState& state,
    Player player
) const {
    const Bitboard occupiedGoal = state.pieces(player) & board_.goal(player);
    const auto& depths = goalDepths_[playerIndex(player)];
    int total = 0;
    for (std::size_t index = 0;
         index < BoardTopology::CellCount; ++index) {
        const Cell cell = static_cast<Cell>(index);
        if (contains(occupiedGoal, cell)) {
            total += depths[index];
        }
    }
    return total;
}

int Evaluator::goalOrderViolations(
    const GameState& state,
    Player player
) const {
    const Bitboard goal = board_.goal(player);
    const Bitboard ownGoalPieces = state.pieces(player) & goal;
    const auto& depths = goalDepths_[playerIndex(player)];
    int violations = 0;
    for (std::size_t occupiedIndex = 0;
         occupiedIndex < BoardTopology::CellCount; ++occupiedIndex) {
        const Cell occupied = static_cast<Cell>(occupiedIndex);
        if (!contains(ownGoalPieces, occupied)) {
            continue;
        }
        for (std::size_t targetIndex = 0;
             targetIndex < BoardTopology::CellCount; ++targetIndex) {
            const Cell target = static_cast<Cell>(targetIndex);
            if (contains(goal, target)
                && !state.isOccupied(target)
                && depths[targetIndex] > depths[occupiedIndex]) {
                ++violations;
            }
        }
    }
    return violations;
}

int Evaluator::goalEntryDestinations(
    const std::vector<Move>& moves,
    Player player
) const {
    const Bitboard goal = board_.goal(player);
    Bitboard destinations{};
    for (const Move& move : moves) {
        if (!contains(goal, move.from) && contains(goal, move.to)) {
            destinations |= bit(move.to);
        }
    }
    return populationCount(destinations);
}

EvaluationBreakdown Evaluator::breakdown(
    const GameState& state,
    Player player
) const {
    const std::vector<Move> moves = state.terminalSwapWinner()
        ? std::vector<Move>{} : generator_.generate(state.withTurn(player));

    EvaluationBreakdown result;
    const AssignmentMetrics assignment = assignmentMetrics(state, player);
    result.assignmentDistance = assignment.totalDistance;
    result.bottleneckDistance = assignment.bottleneckDistance;
    result.isolationDistance = isolationDistance(state, player);
    result.goalPieces = goalOccupancy(state, player);
    result.deepGoalScore = deepGoalScore(state, player);
    result.goalOrderViolations = goalOrderViolations(state, player);
    result.goalEntryDestinations = goalEntryDestinations(moves, player);
    result.homePieces = populationCount(
        state.pieces(player) & board_.home(player)
    );
    result.mobility = static_cast<int>(moves.size());
    result.jumpMobility = static_cast<int>(std::count_if(
        moves.begin(), moves.end(), [](const Move& move) {
            return move.type == MoveType::Jump;
        }
    ));
    result.blockedGoalCells = populationCount(
        state.pieces(opponent(player)) & board_.goal(player)
    );
    result.phase = phaseRouter_.phase(state, player);
    result.phaseBlend = phaseRouter_.blend(state, player);
    if (phaseWeights_) {
        result.total =
            result.phaseBlend.opening
                * scoreBreakdown(result, phaseWeights_->opening)
            + result.phaseBlend.middlegame
                * scoreBreakdown(result, phaseWeights_->middlegame)
            + result.phaseBlend.endgame
                * scoreBreakdown(result, phaseWeights_->endgame);
    } else {
        result.total = scoreBreakdown(result, weights_);
    }
    if (learnedModel_) {
        // Legacy feature fields remain diagnostics, not a learned attribution.
        // The two half-values still subtract to the complete duel evaluation.
        result.total = learnedModel_->evaluate(board_, generator_, state, player) / 2.0;
    }
    if (completionModel_) result.total = completionModel_->evaluate(board_, state, player) / 2.0;
    return result;
}

const EvaluationWeights& Evaluator::weights() const {
    return weights_;
}

const std::optional<PhaseEvaluationWeights>& Evaluator::phaseWeights() const {
    return phaseWeights_;
}

const PhaseRouter& Evaluator::phaseRouter() const {
    return phaseRouter_;
}

const BoardTopology& Evaluator::board() const {
    return board_;
}

const std::optional<LearnedEvaluationModel>& Evaluator::learnedModel() const {
    return learnedModel_;
}

const std::optional<CompletionEvaluationModel>& Evaluator::completionModel() const {
    return completionModel_;
}

} // namespace diamond_star
