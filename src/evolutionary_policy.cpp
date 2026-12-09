#include "diamond_star/evolutionary_policy.hpp"

#include "diamond_star/rules.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace diamond_star {
namespace {

int distanceToCamp(
    const BoardTopology& board,
    Bitboard camp,
    Cell cell
) {
    int best = std::numeric_limits<int>::max();
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell target = static_cast<Cell>(index);
        if (contains(camp, target)) {
            best = std::min(best, board.distance(cell, target));
        }
    }
    return best;
}

int nearestFriendlyDistance(
    const BoardTopology& board,
    Bitboard pieces,
    Cell movingPiece,
    Cell destination
) {
    pieces &= ~bit(movingPiece);
    int best = BoardTopology::CellCount;
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell cell = static_cast<Cell>(index);
        if (contains(pieces, cell)) {
            best = std::min(best, board.distance(destination, cell));
        }
    }
    return best;
}

int goalDepth(
    const BoardTopology& board,
    Bitboard goal,
    Cell cell
) {
    if (!contains(goal, cell)) {
        return 0;
    }
    int depth = BoardTopology::CellCount;
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell outside = static_cast<Cell>(index);
        if (!contains(goal, outside)) {
            depth = std::min(depth, board.distance(cell, outside));
        }
    }
    return depth;
}

int openNeighborCount(
    const BoardTopology& board,
    Bitboard occupied,
    Cell cell
) {
    return static_cast<int>(std::count_if(
        board.neighbors(cell).begin(),
        board.neighbors(cell).end(),
        [occupied](Cell neighbor) {
            return !contains(occupied, neighbor);
        }
    ));
}

int availableJumpCount(
    const BoardTopology& board,
    Bitboard occupied,
    Cell cell
) {
    return static_cast<int>(std::count_if(
        board.jumps(cell).begin(),
        board.jumps(cell).end(),
        [occupied](const JumpArc& jump) {
            return contains(occupied, jump.over)
                && !contains(occupied, jump.to);
        }
    ));
}

std::size_t phaseOffset(std::size_t phase) {
    return phase * StatePolicyFeatureCount;
}

std::uint64_t mixKey(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

std::uint64_t combineKey(std::uint64_t seed, std::uint64_t value) {
    return mixKey(seed ^ (value + 0x9e3779b97f4a7c15ULL));
}

std::uint64_t stableMoveKey(const Move& move) {
    std::uint64_t key = 0x4449414d4f4e4455ULL;
    key = combineKey(key, move.from);
    key = combineKey(key, move.to);
    key = combineKey(key, static_cast<std::uint8_t>(move.type));
    key = combineKey(key, move.path.size());
    for (const Cell cell : move.path) {
        key = combineKey(key, cell);
    }
    return key;
}

EvolutionaryDecoder effectiveDecoder(const EvolutionaryGenePolicy& policy) {
    if (policy.decoder == EvolutionaryDecoder::IndexModulo
        && policy.orderMovesByPolicy) {
        return EvolutionaryDecoder::PolicyRank;
    }
    return policy.decoder;
}

std::size_t stableKeyAction(
    const std::vector<Move>& moves,
    std::uint64_t gene
) {
    std::size_t best = 0;
    std::uint64_t bestPriority = 0;
    std::uint64_t bestMoveKey = 0;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const std::uint64_t moveKey = stableMoveKey(moves[index]);
        const std::uint64_t priority = mixKey(gene ^ moveKey);
        if (index == 0 || priority > bestPriority
            || (priority == bestPriority && moveKey < bestMoveKey)) {
            best = index;
            bestPriority = priority;
            bestMoveKey = moveKey;
        }
    }
    return best;
}

std::size_t stableTransitionKeyAction(
    const std::vector<Move>& moves,
    std::uint64_t gene
) {
    std::size_t best = 0;
    std::uint64_t bestPriority = 0;
    std::uint64_t bestTransitionKey = 0;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const std::uint64_t transitionKey = evolutionaryTransitionKey(moves[index]);
        const std::uint64_t priority = mixKey(gene ^ transitionKey);
        if (index == 0 || priority > bestPriority
            || (priority == bestPriority && transitionKey < bestTransitionKey)) {
            best = index;
            bestPriority = priority;
            bestTransitionKey = transitionKey;
        }
    }
    return best;
}

std::size_t featureBiasedKeyAction(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves,
    std::uint64_t gene
) {
    // Keep one quarter of the key space purely exploratory. This guarantees
    // that even moves strongly disfavored by the prior remain representable.
    if ((gene & 3ULL) == 0ULL) {
        return stableKeyAction(moves, gene);
    }

    constexpr double NoiseScale = 96.0;
    constexpr double Unit53 = 1.0 / 9007199254740992.0;
    std::size_t best = 0;
    double bestScore = std::numeric_limits<double>::lowest();
    std::uint64_t bestMoveKey = 0;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const std::uint64_t moveKey = stableMoveKey(moves[index]);
        const std::uint64_t randomBits = mixKey(gene ^ moveKey) >> 11U;
        const double noise = NoiseScale
            * static_cast<double>(randomBits) * Unit53;
        const double score = evolutionaryMovePriority(
            board, state, moves[index]
        ) + noise;
        if (index == 0 || score > bestScore + 1e-12
            || (std::abs(score - bestScore) <= 1e-12
                && moveKey < bestMoveKey)) {
            best = index;
            bestScore = score;
            bestMoveKey = moveKey;
        }
    }
    return best;
}

std::size_t hierarchicalKeyAction(
    const std::vector<Move>& moves,
    std::uint64_t gene
) {
    std::array<bool, BoardTopology::CellCount> seenSources{};
    Cell selectedSource = moves.front().from;
    std::uint64_t bestSourcePriority = 0;
    bool hasSource = false;
    for (const Move& move : moves) {
        if (seenSources[move.from]) {
            continue;
        }
        seenSources[move.from] = true;
        const std::uint64_t priority = mixKey(
            gene ^ combineKey(0x534f555243455f4bULL, move.from)
        );
        if (!hasSource || priority > bestSourcePriority
            || (priority == bestSourcePriority
                && move.from < selectedSource)) {
            selectedSource = move.from;
            bestSourcePriority = priority;
            hasSource = true;
        }
    }

    std::size_t best = 0;
    std::uint64_t bestMovePriority = 0;
    std::uint64_t bestMoveKey = 0;
    bool hasMove = false;
    const std::uint64_t destinationGene = mixKey(
        gene ^ 0x44455354494e4154ULL
    );
    for (std::size_t index = 0; index < moves.size(); ++index) {
        if (moves[index].from != selectedSource) {
            continue;
        }
        const std::uint64_t moveKey = stableMoveKey(moves[index]);
        const std::uint64_t priority = mixKey(destinationGene ^ moveKey);
        if (!hasMove || priority > bestMovePriority
            || (priority == bestMovePriority && moveKey < bestMoveKey)) {
            best = index;
            bestMovePriority = priority;
            bestMoveKey = moveKey;
            hasMove = true;
        }
    }
    return best;
}

double unitInterval(std::uint64_t value) {
    constexpr double Unit53 = 1.0 / 9007199254740992.0;
    return static_cast<double>(value >> 11U) * Unit53;
}

} // namespace

StatePolicyGeometry::StatePolicyGeometry(const BoardTopology& board) {
    for (const Player player : {Player::Red, Player::Green}) {
        const std::size_t playerOffset = player == Player::Red ? 0 : 1;
        const Bitboard goal = board.goal(player);
        for (std::size_t index = 0;
             index < BoardTopology::CellCount; ++index) {
            const Cell cell = static_cast<Cell>(index);
            goalDistances[playerOffset][index] = distanceToCamp(
                board, goal, cell
            );
            if (contains(goal, cell)) {
                goalDepths[playerOffset][index] = goalDepth(
                    board, goal, cell
                );
            }
        }
    }
}

StatePolicyFeatures statePolicyMoveFeatures(
    const BoardTopology& board,
    const GameState& state,
    const Move& move
) {
    return statePolicyMoveFeatureSet(board, state, {move}).front();
}

std::vector<StatePolicyFeatures> statePolicyMoveFeatureSet(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves
) {
    return statePolicyMoveFeatureSet(
        board, StatePolicyGeometry(board), state, moves
    );
}

std::vector<StatePolicyFeatures> statePolicyMoveFeatureSet(
    const BoardTopology& board,
    const StatePolicyGeometry& geometry,
    const GameState& state,
    const std::vector<Move>& moves
) {
    const Player player = state.turn();
    const std::size_t playerOffset = player == Player::Red ? 0 : 1;
    const Bitboard ownPieces = state.pieces(player);
    const Bitboard otherPieces = state.pieces(opponent(player));
    const Bitboard goal = board.goal(player);
    const Bitboard home = board.home(player);
    const auto& goalDistances = geometry.goalDistances[playerOffset];
    const auto& goalDepths = geometry.goalDepths[playerOffset];
    std::vector<Cell> ownCells;
    std::vector<Cell> opponentCells;
    ownCells.reserve(10);
    opponentCells.reserve(10);
    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell cell = static_cast<Cell>(index);
        if (contains(ownPieces, cell)) {
            ownCells.push_back(cell);
        }
        if (contains(otherPieces, cell)) {
            opponentCells.push_back(cell);
        }
    }
    const double averageDistance = ownCells.empty()
        ? 0.0
        : std::accumulate(
            ownCells.begin(), ownCells.end(), 0.0,
            [&](double total, Cell cell) {
                return total + goalDistances[cell];
            }
        ) / static_cast<double>(ownCells.size());

    const auto nearestFromList = [&](Cell cell,
                                     const std::vector<Cell>& candidates,
                                     Cell ignored) {
        int best = BoardTopology::CellCount;
        for (const Cell candidate : candidates) {
            if (candidate != ignored) {
                best = std::min(best, board.distance(cell, candidate));
            }
        }
        return best;
    };

    std::vector<StatePolicyFeatures> featureSet;
    featureSet.reserve(moves.size());
    for (const Move& move : moves) {
        const int sourceGoalDistance = goalDistances[move.from];
        const int targetGoalDistance = goalDistances[move.to];
        const int sourceFriendDistance = nearestFromList(
            move.from, ownCells, move.from
        );
        const int targetFriendDistance = nearestFromList(
            move.to, ownCells, move.from
        );
        const int sourceOpponentDistance = nearestFromList(
            move.from, opponentCells, static_cast<Cell>(BoardTopology::CellCount)
        );
        int targetOpponentDistance = nearestFromList(
            move.to, opponentCells, static_cast<Cell>(BoardTopology::CellCount)
        );

        Bitboard movedOccupied = state.occupied() & ~bit(move.from);
        movedOccupied |= bit(move.to);
        if (move.type == MoveType::GoalSwap) {
            GameState next = state;
            Rules::apply(next, move);
            movedOccupied = next.occupied();
            targetOpponentDistance = BoardTopology::CellCount;
            for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
                const Cell cell = static_cast<Cell>(index);
                if (next.hasPiece(opponent(player), cell)) {
                    targetOpponentDistance = std::min(
                        targetOpponentDistance, board.distance(move.to, cell)
                    );
                }
            }
        }
        const int sourceOpen = openNeighborCount(
            board, state.occupied(), move.from
        );
        const int targetOpen = openNeighborCount(
            board, movedOccupied, move.to
        );
        const int jumpOptions = availableJumpCount(
            board, movedOccupied, move.to
        );

        StatePolicyFeatures result{};
        result[0] = std::clamp(
            static_cast<double>(sourceGoalDistance - targetGoalDistance) / 4.0,
            -2.0,
            2.0
        );
        result[1] = !contains(goal, move.from) && contains(goal, move.to)
            ? 1.0 : 0.0;
        result[2] = contains(goal, move.from) && !contains(goal, move.to)
            ? 1.0 : 0.0;
        result[3] = contains(home, move.from) && !contains(home, move.to)
            ? 1.0 : 0.0;
        result[4] = move.type == MoveType::Jump
            ? std::min(1.0, static_cast<double>(move.path.size() - 1) / 6.0)
            : 0.0;
        result[5] = std::clamp(
            static_cast<double>(sourceFriendDistance - targetFriendDistance)
                / 4.0,
            -1.5,
            1.5
        );
        result[6] = static_cast<double>(jumpOptions) / 6.0;
        result[7] = std::clamp(
            (static_cast<double>(sourceGoalDistance) - averageDistance) / 6.0,
            -1.5,
            1.5
        );
        result[8] = std::clamp(
            static_cast<double>(
                sourceOpponentDistance - targetOpponentDistance
            ) / 4.0,
            -1.5,
            1.5
        );
        result[9] = static_cast<double>(
            goalDepths[move.to] - goalDepths[move.from]
        ) / 4.0;
        result[10] = static_cast<double>(targetOpen - sourceOpen) / 6.0;
        result[11] = std::clamp(
            (12.0 - static_cast<double>(targetGoalDistance)) / 12.0,
            -0.5,
            1.0
        );
        featureSet.push_back(result);
    }
    return featureSet;
}

StatePolicyWeights defaultStatePolicyWeights() {
    StatePolicyWeights weights{};
    const std::array<double, StatePolicyFeatureCount> opening{{
        8.0, 20.0, -45.0, 8.0, 1.0, 1.2,
        2.0, 1.5, 0.2, 1.0, 0.5, 0.5,
    }};
    const std::array<double, StatePolicyFeatureCount> middlegame{{
        10.0, 32.0, -65.0, 3.0, 1.5, 0.8,
        2.5, 0.8, 0.6, 2.5, 0.3, 1.0,
    }};
    const std::array<double, StatePolicyFeatureCount> endgame{{
        12.0, 65.0, -110.0, 1.0, 1.0, 0.3,
        1.0, 0.2, 0.1, 9.0, 0.2, 2.0,
    }};
    std::copy(opening.begin(), opening.end(), weights.begin());
    std::copy(
        middlegame.begin(),
        middlegame.end(),
        weights.begin() + phaseOffset(1)
    );
    std::copy(
        endgame.begin(),
        endgame.end(),
        weights.begin() + phaseOffset(2)
    );
    return weights;
}

StatePolicyWeights teacherStatePolicyWeights() {
    StatePolicyWeights weights = defaultStatePolicyWeights();
    const std::array<double, StatePolicyFeatureCount> learnedEndgame{{
        30.928272616254084,
        39.515876971449693,
        -107.45170401575241,
        1.8823886006981538,
        -6.7972710269284722,
        10.186171055933208,
        -7.0641676997859699,
        12.39256606350755,
        -4.9753279007659081,
        30.272715156144898,
        -34.427172344830758,
        3.1376484809117557,
    }};
    std::copy(
        learnedEndgame.begin(),
        learnedEndgame.end(),
        weights.begin() + phaseOffset(2)
    );
    return weights;
}

StatePolicyWeights multiTeacherStatePolicyWeights() {
    StatePolicyWeights weights = defaultStatePolicyWeights();
    const std::array<double, StatePolicyFeatureCount> learnedOpening{{
        31.118619540337747,
        16.489558032969775,
        -23.887248931740576,
        14.696787776638383,
        10.916332181005934,
        -0.30974603743425122,
        2.9113043495291651,
        6.7188150281543981,
        9.1601586259682417,
        3.1873503895866708,
        15.171267300341714,
        6.2645256766426085,
    }};
    const std::array<double, StatePolicyFeatureCount> learnedMiddlegame{{
        44.347549555276061,
        32.883006172863197,
        -39.873320516236831,
        10.857398696034261,
        8.1150376392351973,
        9.1383791655266311,
        3.7480685297917349,
        11.061769496065187,
        -3.2474115263733681,
        15.890344111432865,
        -1.7333348164503948,
        8.2395521181708666,
    }};
    std::copy(
        learnedOpening.begin(), learnedOpening.end(), weights.begin()
    );
    std::copy(
        learnedMiddlegame.begin(),
        learnedMiddlegame.end(),
        weights.begin() + phaseOffset(1)
    );
    return weights;
}

StatePolicyWeights shrunkMultiTeacherStatePolicyWeights() {
    StatePolicyWeights weights = defaultStatePolicyWeights();
    const std::array<double, StatePolicyFeatureCount> learnedOpening{{
        14.603915535539429,
        20.266237692087653,
        -42.09786062176746,
        10.252880512966103,
        3.6871921218416372,
        0.87176695208447641,
        2.3610884510046204,
        2.9724733392516183,
        2.5859960459059304,
        1.639365122564117,
        4.4171240418387843,
        2.0572445046855932,
    }};
    const std::array<double, StatePolicyFeatureCount> learnedMiddlegame{{
        28.788509870810273,
        34.369260048339783,
        -55.552580522431938,
        7.3404203576609506,
        5.0931938652321955,
        5.2644715179958457,
        3.309672359017084,
        6.2833130659448058,
        -1.4023637400906079,
        9.7415726617279574,
        -0.75925361583395168,
        4.8942949504152091,
    }};
    std::copy(
        learnedOpening.begin(), learnedOpening.end(), weights.begin()
    );
    std::copy(
        learnedMiddlegame.begin(),
        learnedMiddlegame.end(),
        weights.begin() + phaseOffset(1)
    );
    return weights;
}

double statePolicyMoveScore(
    const StatePolicyFeatures& features,
    std::span<const double, StatePolicyWeightCount> weights,
    PhaseBlend blend
) {
    double score = 0.0;
    const std::array<double, StatePolicyPhaseCount> phaseWeights{{
        blend.opening, blend.middlegame, blend.endgame,
    }};
    for (std::size_t phase = 0; phase < StatePolicyPhaseCount; ++phase) {
        for (std::size_t feature = 0;
             feature < StatePolicyFeatureCount; ++feature) {
            score += phaseWeights[phase]
                * weights[phaseOffset(phase) + feature]
                * features[feature];
        }
    }
    return score;
}

std::size_t statePolicyActionIndex(
    std::span<const StatePolicyFeatures> features,
    std::span<const double> weights,
    PhaseBlend blend
) {
    if (features.empty() || weights.size() != StatePolicyWeightCount) {
        throw std::invalid_argument("Invalid state policy action input");
    }
    const std::span<const double, StatePolicyWeightCount> policy(weights);
    std::size_t best = 0;
    double bestScore = std::numeric_limits<double>::lowest();
    for (std::size_t index = 0; index < features.size(); ++index) {
        const double score = statePolicyMoveScore(features[index], policy, blend);
        if (index == 0 || score > bestScore + 1e-12) {
            best = index;
            bestScore = score;
        }
    }
    return best;
}

bool mutatePolicyAcrossActionBoundary(
    std::span<double> weights,
    std::span<const StatePolicyFeatures> features,
    PhaseBlend blend,
    const StatePolicyWeights& prior,
    double maximumDistance,
    double weightLimit,
    std::mt19937_64& random
) {
    if (weights.size() != StatePolicyWeightCount || features.empty()
        || !std::isfinite(maximumDistance) || maximumDistance <= 0
        || !std::isfinite(weightLimit) || weightLimit <= 0) {
        throw std::invalid_argument("Invalid action-boundary mutation input");
    }
    const std::array<double, StatePolicyPhaseCount> phases{
        blend.opening, blend.middlegame, blend.endgame
    };
    const auto finite = [](double value) { return std::isfinite(value); };
    if (!std::all_of(weights.begin(), weights.end(), finite)
        || !std::all_of(prior.begin(), prior.end(), finite)
        || !std::all_of(phases.begin(), phases.end(), finite)
        || !std::all_of(features.begin(), features.end(), [&](const auto& move) {
            return std::all_of(move.begin(), move.end(), finite);
        })) {
        return false;
    }
    const double maximumSquaredDistance = maximumDistance * maximumDistance + 1e-12;
    if (!std::isfinite(maximumSquaredDistance)) return false;
    const auto original = statePolicyActionIndex(features, weights, blend);
    const std::span<const double, StatePolicyWeightCount> fixed(weights);
    const double originalScore = statePolicyMoveScore(features[original], fixed, blend);
    if (!std::isfinite(originalScore)) return false;
    std::vector<std::pair<double, StatePolicyWeights>> candidates;
    for (std::size_t action = 0; action < features.size(); ++action) {
        if (action == original) continue;
        StatePolicyWeights direction{};
        double denominator = 0;
        bool finiteDirection = true;
        for (std::size_t index = 0; index < weights.size(); ++index) {
            const auto feature = index % StatePolicyFeatureCount;
            const double difference = phases[index / StatePolicyFeatureCount]
                * (features[action][feature] - features[original][feature]);
            const double scale = std::max(1.0, std::abs(prior[index]));
            direction[index] = scale * scale * difference;
            if (!std::isfinite(difference) || !std::isfinite(direction[index])) {
                finiteDirection = false;
                break;
            }
            denominator += direction[index] * difference;
        }
        if (!finiteDirection || !std::isfinite(denominator) || denominator <= 1e-24) continue;
        const double actionScore = statePolicyMoveScore(features[action], fixed, blend);
        if (!std::isfinite(actionScore)) continue;
        const double scoreGap = originalScore - actionScore;
        if (!std::isfinite(scoreGap)) continue;
        const double gap = std::max(0.0, scoreGap);
        const double distance = (gap + 1e-8) / std::sqrt(denominator);
        if (!std::isfinite(distance) || distance > maximumDistance) continue;
        const double step = (gap + 1e-8) / denominator;
        if (!std::isfinite(step)) continue;

        // The weighted least-norm step crosses this pairwise action boundary.
        // Clipping may prevent the crossing, so verify the actual decoder below.
        StatePolicyWeights trial{};
        double actualSquaredDistance = 0;
        bool finiteTrial = true;
        for (std::size_t index = 0; index < weights.size(); ++index) {
            const double proposed = weights[index] + step * direction[index];
            // Clipping must not turn an overflow into an apparently valid step.
            if (!std::isfinite(proposed)) {
                finiteTrial = false;
                break;
            }
            trial[index] = std::clamp(proposed, -weightLimit, weightLimit);
            const double normalized = (trial[index] - weights[index])
                / std::max(1.0, std::abs(prior[index]));
            if (!std::isfinite(normalized)) {
                finiteTrial = false;
                break;
            }
            actualSquaredDistance += normalized * normalized;
        }
        if (!finiteTrial || !std::isfinite(actualSquaredDistance)
            || actualSquaredDistance > maximumSquaredDistance) {
            continue;
        }
        const double trialActionScore = statePolicyMoveScore(features[action], trial, blend);
        const double trialOriginalScore = statePolicyMoveScore(features[original], trial, blend);
        if (!std::isfinite(trialActionScore) || !std::isfinite(trialOriginalScore)
            || trialActionScore <= trialOriginalScore + 1e-12) {
            continue;
        }
        candidates.emplace_back(actualSquaredDistance, trial);
        std::stable_sort(candidates.begin(), candidates.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
        if (candidates.size() > 3) candidates.pop_back();
    }
    if (candidates.empty()) return false;
    std::uniform_int_distribution<std::size_t> choose(0, candidates.size() - 1);
    const auto& selected = candidates[choose(random)].second;
    // The decoder scores every action, not just the pair used to make the step.
    if (!std::all_of(features.begin(), features.end(), [&](const auto& move) {
        return std::isfinite(statePolicyMoveScore(move, selected, blend));
    })) {
        return false;
    }
    if (statePolicyActionIndex(features, selected, blend) == original) return false;
    std::copy(selected.begin(), selected.end(), weights.begin());
    return true;
}

double macroPolicyMoveScore(
    const StatePolicyFeatures& features,
    std::size_t macro,
    PhaseBlend blend
) {
    static const StatePolicyWeights DefaultWeights =
        defaultStatePolicyWeights();
    return macroPolicyMoveScore(features, macro, blend, DefaultWeights);
}

double macroPolicyMoveScore(
    const StatePolicyFeatures& features,
    std::size_t macro,
    PhaseBlend blend,
    const StatePolicyWeights& baseWeights
) {
    const double balanced = statePolicyMoveScore(
        features, baseWeights, blend
    );
    switch (macro % MacroPolicyCount) {
    case 0:
        return balanced;
    case 1: // Direct progress and safe goal entry.
        return balanced + 10.0 * features[0]
            + 20.0 * features[1] + 3.0 * features[11];
    case 2: // Evacuate lagging home pieces.
        return balanced + 22.0 * features[3]
            + 10.0 * features[7] - 2.0 * features[11];
    case 3: // Build and use jump infrastructure.
        return balanced + 8.0 * features[4]
            + 14.0 * features[6] + 4.0 * features[5];
    case 4: // Keep the group connected and mobile.
        return balanced + 13.0 * features[5]
            + 7.0 * features[10] + 4.0 * features[6]
            - 2.0 * features[8];
    case 5: // Seek useful interaction with opposing pieces.
        return balanced + 10.0 * features[8]
            + 7.0 * features[6] + 3.0 * features[4];
    case 6: // Fill deep goal cells without reopening the camp.
        return balanced + 35.0 * features[1]
            - 45.0 * features[2] + 18.0 * features[9]
            + 6.0 * features[11];
    case 7: // Preserve escape routes and tactical flexibility.
        return balanced + 12.0 * features[10]
            + 10.0 * features[6] + 5.0 * features[4];
    }
    return balanced;
}

std::array<double, MacroPolicyCount> macroPolicyMoveScores(
    const StatePolicyFeatures& features,
    PhaseBlend blend
) {
    static const StatePolicyWeights DefaultWeights = defaultStatePolicyWeights();
    const double balanced = statePolicyMoveScore(features, DefaultWeights, blend);
    // Keep each scalar expression's operation order, including its initial add.
    return {{
        balanced,
        balanced + 10.0 * features[0]
            + 20.0 * features[1] + 3.0 * features[11],
        balanced + 22.0 * features[3]
            + 10.0 * features[7] - 2.0 * features[11],
        balanced + 8.0 * features[4]
            + 14.0 * features[6] + 4.0 * features[5],
        balanced + 13.0 * features[5]
            + 7.0 * features[10] + 4.0 * features[6]
            - 2.0 * features[8],
        balanced + 10.0 * features[8]
            + 7.0 * features[6] + 3.0 * features[4],
        balanced + 35.0 * features[1]
            - 45.0 * features[2] + 18.0 * features[9]
            + 6.0 * features[11],
        balanced + 12.0 * features[10]
            + 10.0 * features[6] + 5.0 * features[4],
    }};
}

std::size_t decodeMacroFeatureKeyGene(
    const std::vector<Move>& moves,
    const std::vector<StatePolicyFeatures>& features,
    PhaseBlend blend,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
) {
    if (moves.empty() || features.size() != moves.size()) {
        throw std::invalid_argument(
            "Macro feature-key decoding needs one feature vector per move"
        );
    }

    // A move's own stable key is a direct anchor. Root-population coverage can
    // therefore encode legal moves without repeatedly sampling random genes.
    // If the anchored move later becomes illegal, the same gene naturally
    // falls back to the semantic macro decoder below.
    for (std::size_t index = 0; index < moves.size(); ++index) {
        if (stableMoveKey(moves[index]) == gene) {
            return index;
        }
    }

    const double explorationRate = std::clamp(
        policy.macroPureExplorationRate, 0.0, 1.0
    );
    const std::uint64_t control = mixKey(
        gene ^ 0x4d4143524f5f4b45ULL
    );
    if (unitInterval(control) < explorationRate) {
        return stableKeyAction(
            moves, gene ^ 0x4558504c4f52455fULL
        );
    }

    const double priorStrength = std::clamp(
        policy.macroPriorStrength, 0.0, 1.0
    );
    const std::size_t macro = static_cast<std::size_t>(
        mixKey(control ^ 0x504f4c4943595f49ULL) % MacroPolicyCount
    );
    std::size_t best = 0;
    double bestScore = std::numeric_limits<double>::lowest();
    std::uint64_t bestMoveKey = 0;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const std::uint64_t moveKey = stableMoveKey(moves[index]);
        const double prior = 0.5 + 0.5 * std::tanh(
            macroPolicyMoveScore(features[index], macro, blend) / 64.0
        );
        const double noise = unitInterval(mixKey(
            gene ^ moveKey ^ 0x4d4143524f5f4e4fULL
        ));
        const double score = priorStrength * prior
            + (1.0 - priorStrength) * noise;
        if (index == 0 || score > bestScore + 1e-12
            || (std::abs(score - bestScore) <= 1e-12
                && moveKey < bestMoveKey)) {
            best = index;
            bestScore = score;
            bestMoveKey = moveKey;
        }
    }
    return best;
}

std::size_t decodeMacroRankKeyGene(
    const std::vector<Move>& moves,
    const std::vector<StatePolicyFeatures>& features,
    PhaseBlend blend,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
) {
    if (moves.empty() || features.size() != moves.size()
        || policy.macroCandidateRanks == 0) {
        throw std::invalid_argument(
            "Macro rank-key decoding needs moves, features, and ranks"
        );
    }
    for (std::size_t index = 0; index < moves.size(); ++index) {
        if (stableMoveKey(moves[index]) == gene) {
            return index;
        }
    }

    const std::size_t macro = static_cast<std::size_t>(
        gene % MacroPolicyCount
    );
    const std::size_t rank = static_cast<std::size_t>(
        (gene / MacroPolicyCount) % policy.macroCandidateRanks
    );
    std::vector<std::size_t> order(moves.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    std::vector<double> scores;
    scores.reserve(moves.size());
    for (const StatePolicyFeatures& moveFeatures : features) {
        scores.push_back(macroPolicyMoveScore(
            moveFeatures, macro, blend
        ));
    }
    std::sort(order.begin(), order.end(), [&](std::size_t left,
                                               std::size_t right) {
        if (std::abs(scores[left] - scores[right]) > 1e-12) {
            return scores[left] > scores[right];
        }
        return stableMoveKey(moves[left]) < stableMoveKey(moves[right]);
    });
    return order[std::min(rank, order.size() - 1)];
}

double evolutionaryMovePriority(
    const BoardTopology& board,
    const GameState& state,
    const Move& move
) {
    const Player player = state.turn();
    const Bitboard goal = board.goal(player);
    const Bitboard home = board.home(player);
    const int progress = distanceToCamp(board, goal, move.from)
        - distanceToCamp(board, goal, move.to);

    double score = 12.0 * static_cast<double>(progress);
    if (!contains(goal, move.from) && contains(goal, move.to)) {
        score += 40.0;
    }
    if (contains(goal, move.from) && !contains(goal, move.to)) {
        score -= 80.0;
    }
    if (contains(home, move.from) && !contains(home, move.to)) {
        score += 8.0;
    }
    if (move.type == MoveType::Jump) {
        score += 0.75 * static_cast<double>(move.path.size());
    }

    const int isolation = nearestFriendlyDistance(
        board, state.pieces(player), move.from, move.to
    );
    score -= 0.35 * static_cast<double>(isolation);
    return score;
}

std::uint64_t evolutionaryMoveKey(const Move& move) {
    return stableMoveKey(move);
}

std::uint64_t evolutionaryTransitionKey(const Move& move) {
    const std::uint64_t endpoints =
        static_cast<std::uint64_t>(move.from) * BoardTopology::CellCount
        + static_cast<std::uint64_t>(move.to);
    // A swap changes both armies, but alternate routes still share one key.
    return endpoints + (move.type == MoveType::GoalSwap
        ? BoardTopology::CellCount * BoardTopology::CellCount : 0);
}

std::vector<std::size_t> evolutionaryMoveOrder(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves
) {
    std::vector<std::size_t> order(moves.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    std::vector<double> priorities;
    priorities.reserve(moves.size());
    for (const Move& move : moves) {
        priorities.push_back(evolutionaryMovePriority(board, state, move));
    }
    std::stable_sort(
        order.begin(), order.end(),
        [&priorities](std::size_t left, std::size_t right) {
            return priorities[left] > priorities[right];
        }
    );
    return order;
}

const char* evolutionaryDecoderName(EvolutionaryDecoder decoder) {
    switch (decoder) {
    case EvolutionaryDecoder::IndexModulo:
        return "index";
    case EvolutionaryDecoder::PolicyRank:
        return "ranked";
    case EvolutionaryDecoder::StableMoveKey:
        return "stable-key";
    case EvolutionaryDecoder::FeatureBiasedMoveKey:
        return "feature-key";
    case EvolutionaryDecoder::HierarchicalMoveKey:
        return "hierarchical-key";
    case EvolutionaryDecoder::MacroFeatureKey:
        return "macro-feature-key";
    case EvolutionaryDecoder::MacroRankKey:
        return "macro-rank-key";
    case EvolutionaryDecoder::StableTransitionKey:
        return "transition-key";
    }
    return "unknown";
}

std::size_t decodeEvolutionaryGene(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
) {
    if (moves.empty()) {
        throw std::invalid_argument("Cannot decode a gene without legal moves");
    }
    const EvolutionaryDecoder decoder = effectiveDecoder(policy);
    if (decoder == EvolutionaryDecoder::StableMoveKey) {
        return stableKeyAction(moves, gene);
    }
    if (decoder == EvolutionaryDecoder::StableTransitionKey) {
        return stableTransitionKeyAction(moves, gene);
    }
    if (decoder == EvolutionaryDecoder::FeatureBiasedMoveKey) {
        return featureBiasedKeyAction(board, state, moves, gene);
    }
    if (decoder == EvolutionaryDecoder::HierarchicalMoveKey) {
        return hierarchicalKeyAction(moves, gene);
    }
    if (decoder == EvolutionaryDecoder::MacroFeatureKey) {
        const std::vector<StatePolicyFeatures> features =
            statePolicyMoveFeatureSet(board, state, moves);
        const PhaseBlend blend = PhaseRouter(board).blend(
            state, state.turn()
        );
        return decodeMacroFeatureKeyGene(
            moves, features, blend, gene, policy
        );
    }
    if (decoder == EvolutionaryDecoder::MacroRankKey) {
        const std::vector<StatePolicyFeatures> features =
            statePolicyMoveFeatureSet(board, state, moves);
        const PhaseBlend blend = PhaseRouter(board).blend(
            state, state.turn()
        );
        return decodeMacroRankKeyGene(
            moves, features, blend, gene, policy
        );
    }
    const std::size_t rank = static_cast<std::size_t>(gene % moves.size());
    if (decoder == EvolutionaryDecoder::IndexModulo) {
        return rank;
    }
    return evolutionaryMoveOrder(board, state, moves)[rank];
}

std::uint64_t encodeEvolutionaryMove(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves,
    std::size_t moveIndex,
    const EvolutionaryGenePolicy& policy
) {
    if (moveIndex >= moves.size()) {
        throw std::invalid_argument("Cannot encode an out-of-range move");
    }
    const EvolutionaryDecoder decoder = effectiveDecoder(policy);
    if (decoder == EvolutionaryDecoder::IndexModulo) {
        return moveIndex;
    }
    if (decoder == EvolutionaryDecoder::PolicyRank) {
        const std::vector<std::size_t> order = evolutionaryMoveOrder(
            board, state, moves
        );
        const auto found = std::find(order.begin(), order.end(), moveIndex);
        return static_cast<std::uint64_t>(std::distance(order.begin(), found));
    }

    if (decoder == EvolutionaryDecoder::MacroFeatureKey
        || decoder == EvolutionaryDecoder::MacroRankKey) {
        const std::uint64_t anchor = stableMoveKey(moves[moveIndex]);
        const auto firstCollision = std::find_if(
            moves.begin(), moves.end(), [&](const Move& move) {
                return stableMoveKey(move) == anchor;
            }
        );
        if (static_cast<std::size_t>(
                std::distance(moves.begin(), firstCollision)
            ) == moveIndex) {
            return anchor;
        }
    }

    std::vector<StatePolicyFeatures> macroFeatures;
    PhaseBlend macroBlend{};
    if (decoder == EvolutionaryDecoder::MacroFeatureKey
        || decoder == EvolutionaryDecoder::MacroRankKey) {
        macroFeatures = statePolicyMoveFeatureSet(board, state, moves);
        macroBlend = PhaseRouter(board).blend(state, state.turn());
    }

    const auto decodeCandidate = [&](std::uint64_t candidateGene) {
        if (decoder == EvolutionaryDecoder::MacroFeatureKey) {
            return decodeMacroFeatureKeyGene(
                moves, macroFeatures, macroBlend, candidateGene, policy
            );
        }
        if (decoder == EvolutionaryDecoder::MacroRankKey) {
            return decodeMacroRankKeyGene(
                moves, macroFeatures, macroBlend, candidateGene, policy
            );
        }
        return decodeEvolutionaryGene(
            board, state, moves, candidateGene, policy
        );
    };

    const bool transitionDecoder = decoder == EvolutionaryDecoder::StableTransitionKey;
    const std::uint64_t transitionKey = transitionDecoder
        ? evolutionaryTransitionKey(moves[moveIndex]) : 0;
    std::uint64_t candidate = transitionDecoder
        ? mixKey(transitionKey)
        : mixKey(stableMoveKey(moves[moveIndex])
                 ^ (static_cast<std::uint64_t>(moveIndex) << 32U));
    constexpr std::size_t MaximumAttempts = 1U << 18U;
    for (std::size_t attempt = 0; attempt < MaximumAttempts; ++attempt) {
        const std::size_t decoded = decodeCandidate(candidate);
        if (transitionDecoder
                ? evolutionaryTransitionKey(moves[decoded]) == transitionKey
                : decoded == moveIndex) {
            return candidate;
        }
        candidate = mixKey(candidate + 0x9e3779b97f4a7c15ULL);
    }
    if (transitionDecoder) {
        // mixKey(0x31628af67b2131ab) is UINT64_MAX. Its bijectivity makes this
        // a guaranteed endpoint-only fallback if the ordinary inverse search fails.
        return transitionKey ^ 0x31628af67b2131abULL;
    }
    throw std::runtime_error(
        "Could not encode the requested move for the evolutionary decoder"
    );
}

std::uint64_t randomEvolutionaryGene(
    const EvolutionaryGenePolicy& policy,
    std::mt19937_64& random
) {
    if (effectiveDecoder(policy) == EvolutionaryDecoder::PolicyRank
        && policy.guidedGeneProbability > 0.0) {
        std::bernoulli_distribution useGuided(policy.guidedGeneProbability);
        if (useGuided(random)) {
            std::uniform_int_distribution<std::uint64_t> rank(
                0,
                static_cast<std::uint64_t>(policy.guidedRankCount - 1)
            );
            return rank(random);
        }
    }
    return random();
}

} // namespace diamond_star
