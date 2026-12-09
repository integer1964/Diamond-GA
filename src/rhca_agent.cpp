#include "diamond_star/rhca_agent.hpp"

#include "diamond_star/evolutionary_policy.hpp"
#include "diamond_star/rhca_model_io.hpp"
#include "diamond_star/rules.hpp"
#include "diamond_star/state_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace diamond_star {
namespace {

constexpr double WinScore = 1'000'000.0;

struct Genome {
    std::vector<std::uint64_t> genes;
    std::vector<double> policyWeights;
    double fitness{std::numeric_limits<double>::lowest()};
    double total{};
    double totalWeight{};
    double worst{std::numeric_limits<double>::max()};
    std::size_t samples{};
    std::vector<std::pair<double, double>> outcomes;

    void resetFitness() {
        fitness = std::numeric_limits<double>::lowest();
        total = 0.0;
        totalWeight = 0.0;
        worst = std::numeric_limits<double>::max();
        samples = 0;
        outcomes.clear();
    }

    void addSample(double score, double weight = 1.0) {
        total += weight * score;
        totalWeight += weight;
        worst = std::min(worst, score);
        ++samples;
        outcomes.emplace_back(score, weight);
    }

    void finishFitness(
        double worstCaseWeight,
        double cvarWeight,
        double cvarFraction
    ) {
        if (samples == 0) {
            fitness = std::numeric_limits<double>::lowest();
            return;
        }
        const double mean = total / totalWeight;
        double cvar = mean;
        if (cvarWeight > 0.0) {
            std::vector<std::pair<double, double>> ordered = outcomes;
            std::stable_sort(
                ordered.begin(), ordered.end(),
                [](const auto& left, const auto& right) {
                    return left.first < right.first;
                }
            );
            const double targetWeight = cvarFraction * totalWeight;
            double includedWeight = 0.0;
            double tailTotal = 0.0;
            for (const auto& [score, weight] : ordered) {
                const double take = std::min(
                    weight, targetWeight - includedWeight
                );
                if (take > 0.0) {
                    tailTotal += take * score;
                    includedWeight += take;
                }
                if (includedWeight + 1e-12 >= targetWeight) {
                    break;
                }
            }
            if (includedWeight > 0.0) {
                cvar = tailTotal / includedWeight;
            }
        }
        const double meanWeight = 1.0 - worstCaseWeight - cvarWeight;
        fitness = meanWeight * mean
            + cvarWeight * cvar
            + worstCaseWeight * worst;
    }
};

RhcaGenomeSnapshot snapshot(const Genome& genome) {
    return {genome.genes, genome.policyWeights, genome.fitness, genome.samples};
}

Genome restore(const RhcaGenomeSnapshot& saved) {
    Genome genome;
    genome.genes = saved.genes;
    genome.policyWeights = saved.weights;
    genome.fitness = saved.fitness;
    genome.samples = saved.samples;
    return genome;
}

std::vector<RhcaGenomeSnapshot> snapshots(const std::vector<Genome>& population) {
    std::vector<RhcaGenomeSnapshot> result;
    result.reserve(population.size());
    for (const auto& genome : population) result.push_back(snapshot(genome));
    return result;
}

std::vector<Genome> restoreAll(const std::vector<RhcaGenomeSnapshot>& population) {
    std::vector<Genome> result;
    result.reserve(population.size());
    for (const auto& genome : population) result.push_back(restore(genome));
    return result;
}

std::string modelIdentity(const RhcaConfig& config, const Evaluator* evaluator = nullptr) {
    RhcaModelDefinition model;
    model.search = config;
    if (evaluator) {
        model.evaluation = evaluator->weights();
        model.phaseEvaluation = evaluator->phaseWeights();
    }
    std::ostringstream output;
    writeRhcaModel(output, model);
    return output.str();
}

std::string captureIdentity(const RhcaGenerationCapture& capture) {
    std::ostringstream output;
    output << capture.generation << ' ' << capture.horizon << ' ' << capture.legalMoves
           << ' ' << duelLayoutName(capture.layout) << '\n'
           << stateSpec(capture.state, capture.layout) << '\n'
           << capture.searchIdentity << capture.evaluationIdentity;
    std::vector<std::string> history;
    for (const auto& [key, count] : capture.history) {
        history.push_back(stateSpec(GameState(key.red, key.green, key.turn,
                                             key.ruleVariant, key.ruleLayout, key.swapWinner),
                                    capture.layout)
                          + " " + std::to_string(count));
    }
    std::sort(history.begin(), history.end());
    for (const auto& entry : history) output << entry << '\n';
    output << capture.randomBefore << '\n' << capture.randomAfter << '\n' << std::hexfloat;
    for (const auto* population : {&capture.parents, &capture.opponentParents,
                                   &capture.children, &capture.opponentChildren,
                                   &capture.opponentArchive}) {
        output << population->size() << '\n';
        for (const auto& genome : *population) {
            output << genome.genes.size() << ' ' << genome.weights.size() << ' '
                   << genome.samples << ' ' << genome.fitness << '\n';
            for (const auto gene : genome.genes) output << gene << ' ';
            output << '\n';
            for (const auto weight : genome.weights) output << weight << ' ';
            output << '\n';
        }
    }
    return output.str();
}

bool sameGenome(const Genome& left, const Genome& right) {
    if (!left.policyWeights.empty() || !right.policyWeights.empty()) {
        return left.policyWeights == right.policyWeights;
    }
    return left.genes == right.genes;
}

struct PairResult {
    double rootFitness{};
    bool complete{};
};

struct PolicyWitness {
    const std::vector<StatePolicyFeatures>* features;
    PhaseBlend blend;
};

struct CoevolutionContext {
    const MoveGenerator& generator;
    const Evaluator& evaluator;
    const StatePolicyGeometry& policyGeometry;
    const RhcaConfig& config;
    SearchBudget budget;
    const std::unordered_map<PositionKey, std::size_t, PositionKeyHash>& history;
    Player rootPlayer;
    SearchStats& stats;
    std::chrono::steady_clock::time_point start;
    std::unordered_map<PositionKey, double, PositionKeyHash> evaluations;
    std::unordered_map<PositionKey, double, PositionKeyHash> fastEvaluations;
    std::unordered_map<
        PositionKey,
        std::vector<std::size_t>,
        PositionKeyHash
    > policyOrders;
    std::unordered_map<
        PositionKey,
        std::vector<Move>,
        PositionKeyHash
    > moveCache;
    std::unordered_map<
        PositionKey,
        std::vector<StatePolicyFeatures>,
        PositionKeyHash
    > policyFeatures;
    std::unordered_map<
        PositionKey,
        std::array<std::vector<std::size_t>, MacroPolicyCount>,
        PositionKeyHash
    > macroOrders;
    std::array<std::vector<PolicyWitness>, 2> policyWitnesses{};
    std::array<std::size_t, 2> nextWitness{};

    // Pair rollouts do not retain move references across this boundary.
    void trimTimedMoveCache() {
        if (budget.timeLimit.count() != 0 && moveCache.size() > 256) {
            moveCache.clear();
        }
    }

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

    bool evaluate(
        const GameState& state,
        double& score,
        bool forcePrecise = false
    ) {
        if (budget.timeLimit.count() != 0 && budgetReached()) {
            return false;
        }
        const PositionKey key = positionKey(state);
        const bool useFast = config.useFastEvolutionEvaluation
            && !forcePrecise;
        auto& cache = useFast ? fastEvaluations : evaluations;
        const auto existing = cache.find(key);
        if (existing != cache.end()) {
            ++stats.transpositionHits;
            score = existing->second;
            return true;
        }
        if (budgetReached()) {
            return false;
        }
        score = useFast
            ? evaluator.evaluateFast(state, rootPlayer)
            : evaluator.evaluate(state, rootPlayer);
        ++stats.evaluatedStates;
        stats.fastEvaluatedStates += static_cast<std::size_t>(useFast);
        cache.emplace(key, score);
        if (budget.timeLimit.count() != 0 && budgetReached()) {
            return false;
        }
        return true;
    }

    const std::vector<std::size_t>& policyOrder(
        const GameState& state,
        const std::vector<Move>& moves
    ) {
        const PositionKey key = positionKey(state);
        const auto existing = policyOrders.find(key);
        if (existing != policyOrders.end()) {
            return existing->second;
        }
        auto [inserted, unused] = policyOrders.emplace(
            key,
            evolutionaryMoveOrder(evaluator.board(), state, moves)
        );
        static_cast<void>(unused);
        return inserted->second;
    }

    std::size_t decode(
        const GameState& state,
        const std::vector<Move>& moves,
        std::uint64_t gene
    ) {
        const bool ranked = config.evolutionaryDecoder
                == EvolutionaryDecoder::PolicyRank
            || (config.evolutionaryDecoder
                    == EvolutionaryDecoder::IndexModulo
                && config.usePolicyOrderedGenes);
        if (ranked) {
            const std::size_t rank = static_cast<std::size_t>(
                gene % moves.size()
            );
            return policyOrder(state, moves)[rank];
        }
        const EvolutionaryGenePolicy policy{
            .orderMovesByPolicy = config.usePolicyOrderedGenes,
            .guidedGeneProbability = config.guidedGeneProbability,
            .guidedRankCount = config.guidedRankCount,
            .decoder = config.evolutionaryDecoder,
            .macroPriorStrength = config.macroPriorStrength,
            .macroPureExplorationRate =
                config.macroPureExplorationRate,
            .macroCandidateRanks = config.macroPolicyCandidateRanks,
        };
        if (config.evolutionaryDecoder
            == EvolutionaryDecoder::MacroRankKey) {
            for (std::size_t index = 0; index < moves.size(); ++index) {
                if (evolutionaryMoveKey(moves[index]) == gene) {
                    return index;
                }
            }
            return macroAction(state, moves, gene);
        }
        if (config.evolutionaryDecoder
            == EvolutionaryDecoder::MacroFeatureKey) {
            const auto& moveFeatures = features(state, moves);
            const PhaseBlend blend = evaluator.phaseRouter().blend(
                state, state.turn()
            );
            return decodeMacroFeatureKeyGene(
                moves, moveFeatures, blend, gene, policy
            );
        }
        return decodeEvolutionaryGene(
            evaluator.board(),
            state,
            moves,
            gene,
            policy
        );
    }

    const std::vector<StatePolicyFeatures>& features(
        const GameState& state,
        const std::vector<Move>& moves
    ) {
        const PositionKey key = positionKey(state);
        const auto existing = policyFeatures.find(key);
        if (existing != policyFeatures.end()) {
            return existing->second;
        }
        std::vector<StatePolicyFeatures> generated =
            statePolicyMoveFeatureSet(
                evaluator.board(), policyGeometry, state, moves
            );
        const auto& stored = policyFeatures.emplace(key, std::move(generated)).first->second;
        if (config.useBehavioralPolicyMutation && stored.size() > 1) {
            const auto player = static_cast<std::size_t>(state.turn());
            auto& witnesses = policyWitnesses[player];
            const PolicyWitness witness{&stored, evaluator.phaseRouter().blend(state, state.turn())};
            if (witnesses.size() < 64) {
                witnesses.push_back(witness);
            } else {
                witnesses[nextWitness[player]++ % witnesses.size()] = witness;
            }
        }
        return stored;
    }

    std::size_t policyAction(
        const GameState& state,
        const std::vector<Move>& moves,
        const Genome& genome
    ) {
        if (genome.policyWeights.size() != StatePolicyWeightCount) {
            throw std::logic_error(
                "State-conditioned RHCA genome has invalid policy size"
            );
        }
        const auto& moveFeatures = features(state, moves);
        const PhaseBlend blend = evaluator.phaseRouter().blend(
            state, state.turn()
        );
        const std::size_t best = statePolicyActionIndex(
            moveFeatures, genome.policyWeights, blend
        );
        ++stats.statePolicyDecisions;
        return best;
    }

    std::size_t macroAction(
        const GameState& state,
        const std::vector<Move>& moves,
        std::uint64_t gene
    ) {
        const std::size_t macro = static_cast<std::size_t>(
            gene % MacroPolicyCount
        );
        const std::size_t rank = static_cast<std::size_t>(
            (gene / MacroPolicyCount) % config.macroPolicyCandidateRanks
        );
        const PositionKey key = positionKey(state);
        auto [entry, unused] = macroOrders.try_emplace(key);
        static_cast<void>(unused);
        std::vector<std::size_t>& order = entry->second[macro];
        if (order.empty()) {
            const auto& moveFeatures = features(state, moves);
            const PhaseBlend blend = evaluator.phaseRouter().blend(
                state, state.turn()
            );
            order.resize(moves.size());
            std::iota(order.begin(), order.end(), std::size_t{});
            std::vector<double> scores;
            scores.reserve(moves.size());
            static const StatePolicyWeights DefaultPolicy =
                defaultStatePolicyWeights();
            static const StatePolicyWeights TeacherPolicy =
                teacherStatePolicyWeights();
            const StatePolicyWeights& basePolicy =
                config.useTeacherPolicyPrior
                    ? TeacherPolicy : DefaultPolicy;
            for (const StatePolicyFeatures& feature : moveFeatures) {
                scores.push_back(macroPolicyMoveScore(
                    feature, macro, blend, basePolicy
                ));
            }
            std::stable_sort(
                order.begin(), order.end(),
                [&scores, &moves, this](
                    std::size_t left, std::size_t right
                ) {
                    if (std::abs(scores[left] - scores[right]) > 1e-12) {
                        return scores[left] > scores[right];
                    }
                    if (config.evolutionaryDecoder
                        == EvolutionaryDecoder::MacroRankKey) {
                        return evolutionaryMoveKey(moves[left])
                            < evolutionaryMoveKey(moves[right]);
                    }
                    return false;
                }
            );
        }
        ++stats.statePolicyDecisions;
        return order[std::min(rank, order.size() - 1)];
    }

    const std::vector<Move>& moves(const GameState& state) {
        const PositionKey key = positionKey(state);
        const auto existing = moveCache.find(key);
        if (existing != moveCache.end()) {
            return existing->second;
        }
        std::vector<Move> generated = generator.generate(state);
        stats.generatedNodes += generated.size();
        return moveCache.emplace(key, std::move(generated)).first->second;
    }
};

EvolutionaryGenePolicy genePolicy(const RhcaConfig& config) {
    return {
        .orderMovesByPolicy = config.usePolicyOrderedGenes,
        .guidedGeneProbability = config.guidedGeneProbability,
        .guidedRankCount = config.guidedRankCount,
        .decoder = config.evolutionaryDecoder,
        .macroPriorStrength = config.macroPriorStrength,
        .macroPureExplorationRate = config.macroPureExplorationRate,
        .macroCandidateRanks = config.macroPolicyCandidateRanks,
    };
}

bool rootWon(GameResult result, Player rootPlayer) {
    return (result == GameResult::RedWin && rootPlayer == Player::Red)
        || (result == GameResult::GreenWin && rootPlayer == Player::Green);
}

double terminalFitness(
    GameResult result,
    Player rootPlayer,
    std::size_t ply,
    std::size_t horizon
) {
    const double urgency = static_cast<double>(
        horizon - std::min(ply, horizon)
    );
    return rootWon(result, rootPlayer)
        ? WinScore + urgency
        : -WinScore - urgency;
}

int distanceToGoal(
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

double reactiveMovePriority(
    const BoardTopology& board,
    Player player,
    const Move& move
) {
    const Bitboard goal = board.goal(player);
    const Bitboard home = board.home(player);
    const int progress = distanceToGoal(board, player, move.from)
        - distanceToGoal(board, player, move.to);
    double priority = 10.0 * static_cast<double>(progress);
    if (!contains(goal, move.from) && contains(goal, move.to)) {
        priority += 30.0;
    }
    if (contains(home, move.from) && !contains(home, move.to)) {
        priority += 5.0;
    }
    if (move.type == MoveType::Jump) {
        priority += static_cast<double>(move.path.size());
    }
    return priority;
}

std::vector<std::size_t> reactiveMoveIndices(
    const GameState& state,
    const std::vector<Move>& moves,
    std::size_t sampleSize,
    const BoardTopology& board
) {
    const std::size_t moveCount = moves.size();
    const std::size_t count = std::min(moveCount, sampleSize);
    std::vector<std::size_t> indices;
    indices.reserve(count);
    if (count == 0) {
        return indices;
    }

    std::vector<std::size_t> ranked(moveCount);
    std::iota(ranked.begin(), ranked.end(), std::size_t{});
    const Player player = state.turn();
    std::vector<double> priorities;
    priorities.reserve(moveCount);
    for (const Move& move : moves) {
        priorities.push_back(reactiveMovePriority(board, player, move));
    }
    std::stable_sort(
        ranked.begin(), ranked.end(),
        [&priorities](std::size_t left, std::size_t right) {
            return priorities[left] > priorities[right];
        }
    );
    const std::size_t guidedCount = (count + 1) / 2;
    indices.insert(
        indices.end(), ranked.begin(), ranked.begin() + guidedCount
    );

    const std::size_t offset = PositionKeyHash{}(positionKey(state))
        % moveCount;
    for (std::size_t sample = 0; indices.size() < count; ++sample) {
        const std::size_t candidate =
            (offset + sample * moveCount / count) % moveCount;
        if (std::find(indices.begin(), indices.end(), candidate)
            == indices.end()) {
            indices.push_back(candidate);
        }
    }
    return indices;
}

Move chooseReactiveOpponentMove(
    GameState& state,
    const std::vector<Move>& moves,
    CoevolutionContext& context,
    double& fallback,
    bool forcePrecise
) {
    const Player opponentPlayer = state.turn();
    for (const Move& move : moves) {
        const Undo undo = Rules::apply(state, move);
        const bool wins = Rules::hasWon(
            state, opponentPlayer, context.evaluator.board()
        );
        Rules::undo(state, undo);
        if (wins) {
            return move;
        }
    }

    if (context.config.useFastReactiveOpponent && !forcePrecise) {
        return moves[context.policyOrder(state, moves).front()];
    }

    const std::vector<std::size_t> indices = reactiveMoveIndices(
        state,
        moves,
        context.config.reactiveOpponentSampleSize,
        context.evaluator.board()
    );
    std::size_t bestIndex = indices.empty() ? 0 : indices.front();
    double bestScore = std::numeric_limits<double>::max();
    double bestRawScore = fallback;
    bool found = false;
    for (const std::size_t index : indices) {
        const Undo undo = Rules::apply(state, moves[index]);
        double score = fallback;
        const bool evaluated = context.evaluate(
            state, score, forcePrecise
        );
        double rankingScore = score;
        const auto historical = context.history.find(positionKey(state));
        if (historical != context.history.end()) {
            rankingScore -= context.config.gameHistoryRepetitionPenalty
                * static_cast<double>(historical->second);
        }
        Rules::undo(state, undo);
        if (!evaluated) {
            break;
        }
        if (!found || rankingScore < bestScore) {
            found = true;
            bestScore = rankingScore;
            bestRawScore = score;
            bestIndex = index;
        }
    }
    if (found) {
        fallback = bestRawScore;
    }
    return moves[bestIndex];
}

PairResult tacticalRootMoveScore(
    const GameState& root,
    const Move& rootMove,
    CoevolutionContext& context
) {
    GameState afterRoot = root;
    Rules::apply(afterRoot, rootMove);
    const GameResult rootResult = Rules::result(
        afterRoot, context.evaluator.board()
    );
    if (rootResult != GameResult::Ongoing) {
        return {
            terminalFitness(
                rootResult, context.rootPlayer, 1,
                context.config.horizonPlies
            ),
            true,
        };
    }

    const std::vector<Move>& opponentMoves = context.moves(afterRoot);
    if (opponentMoves.empty()) {
        double score = 0.0;
        const bool complete = context.evaluate(afterRoot, score, true);
        return {score, complete};
    }
    for (const Move& move : opponentMoves) {
        GameState probe = afterRoot;
        Rules::apply(probe, move);
        const GameResult result = Rules::result(
            probe, context.evaluator.board()
        );
        if (result != GameResult::Ongoing
            && !rootWon(result, context.rootPlayer)) {
            return {
                terminalFitness(
                    result, context.rootPlayer, 2,
                    context.config.horizonPlies
                ),
                true,
            };
        }
    }

    std::vector<std::size_t> opponentIndices = reactiveMoveIndices(
        afterRoot,
        opponentMoves,
        context.config.tacticalOpponentMoves,
        context.evaluator.board()
    );
    double preciseFallback = 0.0;
    const Move preciseReply = chooseReactiveOpponentMove(
        afterRoot,
        opponentMoves,
        context,
        preciseFallback,
        true
    );
    const auto preciseReplyIndex = std::find(
        opponentMoves.begin(), opponentMoves.end(), preciseReply
    );
    if (preciseReplyIndex != opponentMoves.end()) {
        const std::size_t index = static_cast<std::size_t>(
            std::distance(opponentMoves.begin(), preciseReplyIndex)
        );
        if (std::find(
                opponentIndices.begin(), opponentIndices.end(), index
            ) == opponentIndices.end()) {
            opponentIndices.push_back(index);
        }
    }

    double worstReply = std::numeric_limits<double>::max();
    bool foundOpponent = false;
    for (const std::size_t opponentIndex : opponentIndices) {
        if (context.budgetReached()) {
            return {worstReply, false};
        }
        GameState afterOpponent = afterRoot;
        Rules::apply(afterOpponent, opponentMoves[opponentIndex]);
        const std::vector<Move>& rootReplies = context.moves(afterOpponent);
        if (rootReplies.empty()) {
            double score = preciseFallback;
            if (!context.evaluate(afterOpponent, score, true)) {
                return {score, false};
            }
            worstReply = std::min(worstReply, score);
            foundOpponent = true;
            continue;
        }

        double bestResponse = std::numeric_limits<double>::lowest();
        bool immediateWin = false;
        for (const Move& reply : rootReplies) {
            GameState probe = afterOpponent;
            Rules::apply(probe, reply);
            const GameResult result = Rules::result(
                probe, context.evaluator.board()
            );
            if (result != GameResult::Ongoing
                && rootWon(result, context.rootPlayer)) {
                bestResponse = terminalFitness(
                    result, context.rootPlayer, 3,
                    context.config.horizonPlies
                );
                immediateWin = true;
                break;
            }
        }
        if (!immediateWin) {
            const std::vector<std::size_t> replyIndices = reactiveMoveIndices(
                afterOpponent,
                rootReplies,
                context.config.tacticalReplyMoves,
                context.evaluator.board()
            );
            for (const std::size_t replyIndex : replyIndices) {
                GameState leaf = afterOpponent;
                Rules::apply(leaf, rootReplies[replyIndex]);
                double score = preciseFallback;
                if (!context.evaluate(leaf, score, true)) {
                    return {score, false};
                }
                const auto historical = context.history.find(
                    positionKey(leaf)
                );
                if (historical != context.history.end()) {
                    score -= context.config.gameHistoryRepetitionPenalty
                        * static_cast<double>(historical->second);
                }
                bestResponse = std::max(bestResponse, score);
            }
        }
        worstReply = std::min(worstReply, bestResponse);
        foundOpponent = true;
    }
    return {
        foundOpponent ? worstReply : preciseFallback,
        foundOpponent,
    };
}

PairResult evaluatePair(
    const GameState& root,
    const Genome& rootGenome,
    const Genome& opponentGenome,
    CoevolutionContext& context,
    bool reactiveOpponent = false,
    bool forcePreciseReactiveOpponent = false,
    bool forcePreciseFitness = false,
    std::vector<Move>* trajectory = nullptr,
    bool forcePolicyOpponent = false
) {
    context.trimTimedMoveCache();
    if (context.budget.timeLimit.count() != 0 && context.budgetReached()) {
        return {0.0, false};
    }
    GameState state = root;
    std::unordered_set<PositionKey, PositionKeyHash> path;
    path.insert(positionKey(state));
    std::size_t rootGene = 0;
    std::size_t opponentGene = 0;
    double historicalPenalty = 0.0;
    double fallback = 0.0;
    if (!context.evaluate(state, fallback, forcePreciseFitness)) {
        return {fallback, false};
    }

    for (std::size_t ply = 0; ply < context.config.horizonPlies; ++ply) {
        const GameResult before = Rules::result(
            state, context.evaluator.board()
        );
        if (before != GameResult::Ongoing) {
            return {
                terminalFitness(
                    before,
                    context.rootPlayer,
                    ply,
                    context.config.horizonPlies
                ),
                true,
            };
        }
        if (context.budgetReached()) {
            return {fallback, false};
        }

        const std::vector<Move>& moves = context.moves(state);
        if (moves.empty()) {
            break;
        }

        const bool rootTurn = state.turn() == context.rootPlayer;
        Move move = moves.front();
        const Move* immediateWin = nullptr;
        if (context.config.useImmediateWinClosure) {
            const Player actor = state.turn();
            const auto& board = context.evaluator.board();
            const Bitboard goal = board.goal(actor);
            if (populationCount(state.pieces(actor) & goal) == 9) {
                for (const Move& candidate : moves) {
                    if (contains(goal, candidate.from) || !contains(goal, candidate.to)) {
                        continue;
                    }
                    GameState probe = state;
                    Rules::apply(probe, candidate);
                    if (Rules::hasWon(probe, actor, board)) {
                        immediateWin = &candidate;
                        break;
                    }
                }
            }
        }
        if (immediateWin) {
            move = *immediateWin;
        } else if (rootTurn) {
            if (context.config.useMacroPolicyGenes && rootGene > 0) {
                move = moves[context.macroAction(
                    state,
                    moves,
                    rootGenome.genes[
                        std::min(rootGene, rootGenome.genes.size() - 1)
                    ]
                )];
            } else if (context.config.useStateConditionedPolicy
                       && rootGene > 0) {
                move = moves[context.policyAction(
                    state, moves, rootGenome
                )];
            } else {
                const std::uint64_t gene = rootGenome.genes[
                    std::min(rootGene, rootGenome.genes.size() - 1)
                ];
                move = moves[context.decode(state, moves, gene)];
            }
            ++rootGene;
        } else if (reactiveOpponent) {
            move = chooseReactiveOpponentMove(
                state,
                moves,
                context,
                fallback,
                forcePreciseReactiveOpponent
            );
        } else if (context.config.useMacroPolicyGenes) {
            move = moves[context.macroAction(
                state,
                moves,
                opponentGenome.genes[
                    std::min(opponentGene, opponentGenome.genes.size() - 1)
                ]
            )];
            ++opponentGene;
        } else if (context.config.useStateConditionedPolicy || forcePolicyOpponent) {
            move = moves[context.policyAction(
                state, moves, opponentGenome
            )];
            ++opponentGene;
        } else {
            const std::uint64_t gene = opponentGenome.genes[
                std::min(opponentGene, opponentGenome.genes.size() - 1)
            ];
            move = moves[context.decode(state, moves, gene)];
            ++opponentGene;
        }
        if (context.budget.timeLimit.count() != 0 && context.budgetReached()) {
            return {fallback, false};
        }
        if (trajectory) trajectory->push_back(move);
        Rules::apply(state, move);
        context.stats.maximumDepthReached = std::max(
            context.stats.maximumDepthReached, ply + 1
        );

        const GameResult after = Rules::result(
            state, context.evaluator.board()
        );
        if (after != GameResult::Ongoing) {
            return {
                terminalFitness(
                    after,
                    context.rootPlayer,
                    ply + 1,
                    context.config.horizonPlies
                ),
                true,
            };
        }

        const PositionKey key = positionKey(state);
        const auto historical = context.history.find(key);
        if (historical != context.history.end()) {
            historicalPenalty += context.config.gameHistoryRepetitionPenalty
                * static_cast<double>(historical->second);
            ++context.stats.repetitionHits;
        }
        if (!path.insert(key).second) {
            ++context.stats.repetitionHits;
            return {
                fallback - context.config.pathRepetitionPenalty
                    - historicalPenalty,
                true,
            };
        }
    }

    double score = fallback;
    if (!context.evaluate(state, score, forcePreciseFitness)) {
        return {fallback, false};
    }
    return {score - historicalPenalty, true};
}

Genome randomGenome(
    std::size_t geneCount,
    const RhcaConfig& config,
    std::mt19937_64& random
) {
    Genome genome;
    genome.genes.resize(geneCount);
    const EvolutionaryGenePolicy policy = genePolicy(config);
    std::generate(genome.genes.begin(), genome.genes.end(), [&] {
        return randomEvolutionaryGene(policy, random);
    });
    if (config.useStateConditionedPolicy) {
        const StatePolicyWeights defaults = resolvedStatePolicyWeights(config);
        std::normal_distribution<double> perturb(
            0.0, config.policyInitialNoise
        );
        genome.policyWeights.reserve(defaults.size());
        for (const double base : defaults) {
            const double scale = std::max(1.0, std::abs(base));
            genome.policyWeights.push_back(std::clamp(
                base + perturb(random) * scale,
                -config.policyWeightLimit,
                config.policyWeightLimit
            ));
        }
    }
    return genome;
}

void warmStartGenome(
    Genome& genome,
    const std::vector<std::uint64_t>& previous,
    std::size_t geneCount,
    const RhcaConfig& config,
    std::mt19937_64& random
) {
    genome.genes = previous;
    if (!genome.genes.empty()) {
        genome.genes.erase(genome.genes.begin());
    }
    const EvolutionaryGenePolicy policy = genePolicy(config);
    while (genome.genes.size() < geneCount) {
        genome.genes.push_back(randomEvolutionaryGene(policy, random));
    }
    genome.genes.resize(geneCount);
    genome.resetFitness();
}

Genome makeChild(
    const std::vector<Genome>& population,
    const RhcaConfig& config,
    std::mt19937_64& random,
    SearchStats& stats,
    bool rootPopulation,
    RhcaSequenceBirth* trace = nullptr
) {
    auto selectParent = [&]() -> const Genome& {
        if (config.parentTournamentSize == 0) {
            std::uniform_int_distribution<std::size_t> chooseElite(
                0, config.eliteCount - 1
            );
            return population[chooseElite(random)];
        }
        std::uniform_int_distribution<std::size_t> choose(
            0, population.size() - 1
        );
        const Genome* best = nullptr;
        for (std::size_t sample = 0;
             sample < config.parentTournamentSize; ++sample) {
            const Genome& candidate = population[choose(random)];
            if (best == nullptr || candidate.fitness > best->fitness) {
                best = &candidate;
            }
        }
        return *best;
    };
    const Genome& first = selectParent();
    if (rootPopulation && config.rootSelectionOnly) {
        Genome child = first;
        child.resetFitness();
        return child;
    }
    const Genome& second = selectParent();
    Genome child = first;
    if (trace) {
        trace->firstParent = static_cast<std::size_t>(&first - population.data());
        trace->secondParent = static_cast<std::size_t>(&second - population.data());
        trace->fromSecond.assign(child.genes.size(), false);
        trace->mutated.assign(child.genes.size(), false);
    }
    std::bernoulli_distribution crossover(config.crossoverRate);
    std::bernoulli_distribution chooseSecond(0.5);
    if (crossover(random)) {
        for (std::size_t index = 0; index < child.genes.size(); ++index) {
            if (chooseSecond(random)) {
                child.genes[index] = second.genes[index];
                if (trace) trace->fromSecond[index] = true;
            }
        }
        if (config.useStateConditionedPolicy) {
            std::uniform_real_distribution<double> blend(0.0, 1.0);
            for (std::size_t index = 0;
                 index < child.policyWeights.size(); ++index) {
                if (chooseSecond(random)) {
                    child.policyWeights[index] = second.policyWeights[index];
                } else if (chooseSecond(random)) {
                    const double amount = blend(random);
                    child.policyWeights[index] =
                        amount * first.policyWeights[index]
                        + (1.0 - amount) * second.policyWeights[index];
                }
            }
        }
    }
    if (trace) trace->preMutationGenes = child.genes;
    std::bernoulli_distribution mutate(config.mutationRate);
    std::bernoulli_distribution mutateRoot(
        config.rootActionMutationRate < 0.0
            ? config.mutationRate : config.rootActionMutationRate
    );
    const EvolutionaryGenePolicy policy = genePolicy(config);
    for (std::size_t index = 0; index < child.genes.size(); ++index) {
        const bool rootAction = rootPopulation && index == 0;
        const bool changed = rootAction && config.rootActionMutationRate >= 0.0
            ? mutateRoot(random) : mutate(random);
        if (trace) trace->mutated[index] = changed;
        if (rootAction) {
            ++stats.rootActionMutationTrials;
            stats.rootActionMutationEvents += changed;
        }
        if (changed) {
            child.genes[index] = randomEvolutionaryGene(policy, random);
        }
    }
    if (config.useStateConditionedPolicy) {
        std::normal_distribution<double> perturb(
            0.0, config.policyMutationStddev
        );
        const StatePolicyWeights defaults = resolvedStatePolicyWeights(config);
        for (std::size_t index = 0;
             index < child.policyWeights.size(); ++index) {
            if (mutate(random)) {
                const double scale = std::max(
                    1.0, std::abs(defaults[index])
                );
                child.policyWeights[index] = std::clamp(
                    child.policyWeights[index] + perturb(random) * scale,
                    -config.policyWeightLimit,
                    config.policyWeightLimit
                );
            }
        }
    }
    child.resetFitness();
    return child;
}

std::vector<Genome> nextGeneration(
    const std::vector<Genome>& population,
    const RhcaConfig& config,
    std::mt19937_64& random,
    SearchStats& stats,
    std::size_t rootMoveCount = 0,
    const std::vector<PolicyWitness>* witnesses = nullptr,
    std::vector<RhcaSequenceBirth>* traces = nullptr
) {
    std::vector<Genome> next;
    next.reserve(config.populationSize);
    std::vector<std::size_t> eliteIndices;
    eliteIndices.reserve(config.eliteCount);
    std::unordered_set<std::size_t> representedActions;
    const std::size_t diverseElites = rootMoveCount == 0
        ? 0
        : std::min(config.rootActionEliteCount, config.eliteCount);
    for (std::size_t index = 0;
         index < population.size() && eliteIndices.size() < diverseElites;
         ++index) {
        const std::size_t action = static_cast<std::size_t>(
            population[index].genes.front() % rootMoveCount
        );
        if (representedActions.insert(action).second) {
            eliteIndices.push_back(index);
        }
    }
    for (std::size_t index = 0;
         index < population.size()
             && eliteIndices.size() < config.eliteCount;
         ++index) {
        if (std::find(eliteIndices.begin(), eliteIndices.end(), index)
            == eliteIndices.end()) {
            eliteIndices.push_back(index);
        }
    }
    for (const std::size_t elite : eliteIndices) {
        next.push_back(population[elite]);
        next.back().resetFitness();
    }
    while (next.size() < config.populationSize) {
        const bool immigrant = config.randomImmigrants > 0
            && next.size() >= config.populationSize
                - config.randomImmigrants;
        if (immigrant || config.resampleOffspring) {
            next.push_back(randomGenome(
                population.front().genes.size(), config, random
            ));
            ++stats.priorSampledOffspring;
        } else {
            const bool rootPopulation = rootMoveCount != 0;
            const bool selectionOnly = rootPopulation && config.rootSelectionOnly;
            RhcaSequenceBirth* trace = nullptr;
            if (traces && !selectionOnly) {
                traces->emplace_back();
                trace = &traces->back();
                trace->slot = next.size();
            }
            next.push_back(makeChild(population, config, random, stats, rootPopulation, trace));
            if (selectionOnly) {
                ++stats.rootSelectionOffspring;
            } else {
                ++stats.geneticOffspring;
                stats.rootGeneticOffspring += rootPopulation;
            }
            if (!selectionOnly && config.useBehavioralPolicyMutation
                && witnesses && !witnesses->empty()) {
                std::uniform_int_distribution<std::size_t> choose(0, witnesses->size() - 1);
                const auto& witness = (*witnesses)[choose(random)];
                ++stats.behavioralMutationAttempts;
                stats.behavioralMutationChanges += mutatePolicyAcrossActionBoundary(
                    next.back().policyWeights, *witness.features, witness.blend,
                    resolvedStatePolicyWeights(config), 0.5, config.policyWeightLimit, random
                );
            }
        }
    }
    return next;
}

std::vector<std::size_t> pairingOrder(
    std::size_t populationSize,
    std::mt19937_64& random
) {
    std::vector<std::size_t> order(populationSize);
    std::iota(order.begin(), order.end(), std::size_t{});
    std::shuffle(order.begin(), order.end(), random);
    return order;
}

std::vector<std::size_t> opponentIndices(
    std::size_t rootIndex,
    const std::vector<std::size_t>& order,
    std::size_t sampleSize,
    bool includeChampion
) {
    std::vector<std::size_t> indices;
    indices.reserve(sampleSize);

    // Shuffled cyclic assignments guarantee coverage of every rival. The
    // hybrid variant also gives every root genome the current rival champion.
    if (includeChampion) {
        indices.push_back(0);
    }
    for (std::size_t offset = 0; indices.size() < sampleSize; ++offset) {
        const std::size_t candidate = order[
            (rootIndex + offset) % order.size()
        ];
        if (std::find(indices.begin(), indices.end(), candidate)
            == indices.end()) {
            indices.push_back(candidate);
        }
    }
    return indices;
}

Genome macroAnchorGenome(std::size_t anchor, std::size_t geneCount);

SearchBudget evolutionBudget(
    const SearchBudget& total,
    double reserveFraction
) {
    if (reserveFraction <= 0.0) {
        return total;
    }
    const double fraction = 1.0 - reserveFraction;
    SearchBudget result = total;
    if (result.maxEvaluations != 0) {
        result.maxEvaluations = std::max<std::size_t>(
            1,
            static_cast<std::size_t>(
                std::floor(fraction * result.maxEvaluations)
            )
        );
    }
    if (result.timeLimit.count() != 0) {
        result.timeLimit = std::chrono::milliseconds{
            std::max<std::chrono::milliseconds::rep>(
                1,
                static_cast<std::chrono::milliseconds::rep>(
                    std::floor(fraction * result.timeLimit.count())
                )
            )
        };
    }
    return result;
}

bool evaluateAndSort(
    const GameState& root,
    std::vector<Genome>& roots,
    std::vector<Genome>& opponents,
    const std::vector<Genome>& opponentArchive,
    CoevolutionContext& context,
    std::mt19937_64& random
) {
    for (Genome& genome : roots) {
        genome.resetFitness();
    }
    for (Genome& genome : opponents) {
        genome.resetFitness();
    }

    const std::vector<std::size_t> order = pairingOrder(
        opponents.size(), random
    );
    const std::size_t archiveSamples = std::min({
        context.config.opponentArchiveSamples,
        opponentArchive.size(),
        context.config.opponentSubpopulationSize > 1
            ? context.config.opponentSubpopulationSize - 1
            : std::size_t{},
    });
    const std::size_t currentOpponentSamples =
        context.config.opponentSubpopulationSize - archiveSamples;
    bool complete = true;
    for (std::size_t rootIndex = 0;
         rootIndex < roots.size() && complete; ++rootIndex) {
        // A timed interruption must not publish a partly sampled root candidate.
        struct TimedRootCompletion {
            Genome& genome;
            bool enabled;
            bool complete = false;
            ~TimedRootCompletion() {
                if (enabled && !complete) genome.resetFitness();
            }
        } rootCompletion{roots[rootIndex], context.budget.timeLimit.count() != 0};
        const std::vector<std::size_t> rivals = opponentIndices(
            rootIndex,
            order,
            currentOpponentSamples,
            context.config.alwaysIncludeRivalChampion
        );
        for (const std::size_t opponentIndex : rivals) {
            if (context.budgetReached()) {
                complete = false;
                break;
            }
            const PairResult result = evaluatePair(
                root,
                roots[rootIndex],
                opponents[opponentIndex],
                context
            );
            ++context.stats.coevolutionPairings;
            if (!result.complete) {
                complete = false;
                break;
            }
            roots[rootIndex].addSample(result.rootFitness);
            opponents[opponentIndex].addSample(-result.rootFitness);
        }
        for (std::size_t sample = 0;
             sample < archiveSamples && complete;
             ++sample) {
            if (context.budgetReached()) {
                complete = false;
                break;
            }
            const std::size_t archiveIndex =
                (rootIndex + sample) % opponentArchive.size();
            const PairResult result = evaluatePair(
                root,
                roots[rootIndex],
                opponentArchive[archiveIndex],
                context
            );
            ++context.stats.opponentArchiveRollouts;
            if (!result.complete) {
                complete = false;
                break;
            }
            roots[rootIndex].addSample(result.rootFitness);
        }
        for (std::size_t anchor = 0;
             anchor < context.config.fixedOpponentPortfolioSize
                 && complete;
             ++anchor) {
            if (context.budgetReached()) {
                complete = false;
                break;
            }
            const Genome fixedOpponent = macroAnchorGenome(
                anchor, opponents.front().genes.size()
            );
            const PairResult result = evaluatePair(
                root,
                roots[rootIndex],
                fixedOpponent,
                context
            );
            ++context.stats.fixedOpponentRollouts;
            if (!result.complete) {
                complete = false;
                break;
            }
            roots[rootIndex].addSample(
                result.rootFitness,
                context.config.fixedOpponentPortfolioWeight
            );
        }
        if (complete && context.config.reactiveOpponentWeight > 0.0) {
            const PairResult result = evaluatePair(
                root,
                roots[rootIndex],
                opponents.front(),
                context,
                true
            );
            ++context.stats.reactiveRollouts;
            if (!result.complete) {
                complete = false;
                break;
            }
            roots[rootIndex].addSample(
                result.rootFitness,
                context.config.reactiveOpponentWeight
            );
        }
        rootCompletion.complete = complete;
    }

    for (Genome& genome : roots) {
        genome.finishFitness(
            context.config.worstCaseWeight,
            context.config.cvarWeight,
            context.config.cvarFraction
        );
    }
    for (Genome& genome : opponents) {
        genome.finishFitness(
            context.config.worstCaseWeight,
            context.config.cvarWeight,
            context.config.cvarFraction
        );
    }
    const auto fitter = [](const Genome& left, const Genome& right) {
        return left.fitness > right.fitness;
    };
    std::stable_sort(roots.begin(), roots.end(), fitter);
    std::stable_sort(opponents.begin(), opponents.end(), fitter);
    return complete;
}

void updateOpponentArchive(
    std::vector<Genome>& archive,
    const Genome& champion,
    std::size_t maximumSize
) {
    if (maximumSize == 0
        || std::any_of(
            archive.begin(), archive.end(),
            [&champion](const Genome& stored) {
                return sameGenome(stored, champion);
            })) {
        return;
    }
    if (archive.size() == maximumSize) {
        archive.erase(archive.begin());
    }
    archive.push_back(champion);
}

double normalizedPolicyDistance(
    const std::vector<double>& left,
    const std::vector<double>& right
) {
    if (left.size() != StatePolicyWeightCount
        || right.size() != StatePolicyWeightCount) {
        return std::numeric_limits<double>::infinity();
    }
    const StatePolicyWeights defaults = defaultStatePolicyWeights();
    double squared = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        const double scale = std::max(1.0, std::abs(defaults[index]));
        const double difference = (left[index] - right[index]) / scale;
        squared += difference * difference;
    }
    return std::sqrt(squared / static_cast<double>(left.size()));
}

void updatePersistentPolicyArchive(
    std::vector<std::vector<double>>& archive,
    const std::vector<double>& policy,
    std::size_t maximumSize,
    double minimumDistance
) {
    if (maximumSize == 0 || policy.size() != StatePolicyWeightCount) {
        return;
    }
    const bool duplicate = std::any_of(
        archive.begin(), archive.end(),
        [&](const std::vector<double>& stored) {
            return normalizedPolicyDistance(stored, policy)
                < minimumDistance;
        }
    );
    if (duplicate) {
        return;
    }
    if (archive.size() == maximumSize) {
        archive.erase(archive.begin());
    }
    archive.push_back(policy);
}

Genome storedPolicyGenome(const std::vector<double>& policy) {
    Genome genome;
    genome.genes.push_back(0);
    genome.policyWeights = policy;
    genome.resetFitness();
    return genome;
}

Genome macroAnchorGenome(std::size_t anchor, std::size_t geneCount) {
    static constexpr std::array<std::size_t, MacroPolicyCount> Styles{{
        0, 1, 3, 4, 6, 7, 2, 5,
    }};
    Genome genome;
    genome.genes.assign(geneCount, Styles[anchor % Styles.size()]);
    genome.resetFitness();
    return genome;
}

void updateRootActionArchive(
    const GameState& root,
    const std::vector<Move>& legalMoves,
    const std::vector<Genome>& population,
    CoevolutionContext& context,
    std::unordered_map<std::size_t, Genome>& archive
) {
    for (const Genome& candidate : population) {
        if (candidate.samples == 0) {
            continue;
        }
        const std::size_t action = context.decode(
            root, legalMoves, candidate.genes.front()
        );
        const auto existing = archive.find(action);
        if (existing == archive.end()
            || candidate.fitness > existing->second.fitness) {
            archive.insert_or_assign(action, candidate);
        }
    }
}

} // namespace

StatePolicyWeights resolvedStatePolicyWeights(const RhcaConfig& config) {
    if (config.policyPriorWeights) {
        return *config.policyPriorWeights;
    }
    switch (config.statePolicyPrior) {
    case RhcaConfig::StatePolicyPrior::Default:
        return defaultStatePolicyWeights();
    case RhcaConfig::StatePolicyPrior::MultiTeacher:
        return multiTeacherStatePolicyWeights();
    case RhcaConfig::StatePolicyPrior::ShrunkMultiTeacher:
        return shrunkMultiTeacherStatePolicyWeights();
    }
    throw std::invalid_argument("Unknown RHCA state policy prior");
}

RhcaAgent::RhcaAgent(
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    RhcaConfig config
)
    : generator_(generator),
      evaluator_(evaluator),
      policyGeometry_(evaluator.board()),
      config_(config) {
    if (config_.useBehavioralPolicyMutation && !config_.useStateConditionedPolicy) {
        throw std::invalid_argument("Behavioral mutation requires a state-conditioned policy");
    }
    if (config_.policyPriorWeights) {
        if (!config_.useStateConditionedPolicy
            || !std::all_of(config_.policyPriorWeights->begin(),
                           config_.policyPriorWeights->end(),
                           [](double value) { return std::isfinite(value); })) {
            throw std::invalid_argument("Invalid explicit RHCA policy prior");
        }
    }
    const bool supportsMacroAnchors = config_.useMacroPolicyGenes
        || config_.evolutionaryDecoder
            == EvolutionaryDecoder::MacroRankKey;
    if (config_.horizonPlies < 2
        || config_.populationSize < 3
        || config_.eliteCount < 2
        || config_.eliteCount >= config_.populationSize
        || config_.opponentSubpopulationSize == 0
        || config_.opponentSubpopulationSize > config_.populationSize
         || (config_.reactiveOpponentWeight > 0.0
             && config_.reactiveOpponentSampleSize == 0)
         || config_.maximumGenerations == 0
         || config_.guidedRankCount == 0
         || config_.parentTournamentSize > config_.populationSize
         || config_.rootActionEliteCount > config_.eliteCount
         || config_.opponentArchiveSamples
             > config_.opponentSubpopulationSize
         || (config_.opponentArchiveSize == 0)
             != (config_.opponentArchiveSamples == 0)
         || config_.finalValidationCandidates > config_.populationSize
         || config_.finalScreenCandidates > config_.populationSize
         || (config_.finalScreenCandidates > 0
             && config_.finalValidationCandidates == 0)
         || (config_.finalScreenCandidates > 0
             && config_.finalScreenCandidates
                 < config_.finalValidationCandidates)
         || config_.randomImmigrants + config_.eliteCount
              >= config_.populationSize
         || (config_.usePersistentOpponentArchive
             && (!config_.useStateConditionedPolicy
                 || config_.persistentOpponentArchiveSize == 0))
         || config_.macroPolicyCandidateRanks == 0
         || (config_.useStateConditionedPolicy
             && config_.useMacroPolicyGenes)
         || (config_.useTacticalMinimaxValidation
             && (config_.finalValidationCandidates == 0
                 || config_.tacticalOpponentMoves == 0
                 || config_.tacticalReplyMoves == 0))
         || config_.macroValidationAnchors > MacroPolicyCount
         || config_.fixedOpponentPortfolioSize > MacroPolicyCount
         || (config_.fixedOpponentPortfolioSize > 0
             && !supportsMacroAnchors)
         || (config_.macroValidationAnchors > 0
             && (!supportsMacroAnchors
                 || config_.finalValidationCandidates == 0))
         || (config_.useTeacherPolicyPrior
             && !config_.useMacroPolicyGenes)
         || (config_.statePolicyPrior
                 != RhcaConfig::StatePolicyPrior::Default
             && !config_.useStateConditionedPolicy)
         || (config_.statePolicyPrior
                 != RhcaConfig::StatePolicyPrior::Default
             && config_.useTeacherPolicyPrior)) {
        throw std::invalid_argument(
            "RHCA sizes and counts are inconsistent"
        );
    }
    if (config_.usePolicyFallback
        && (config_.policyFallbackGoalLimit < 0
            || config_.policyFallbackGoalLimit > 10)) {
        throw std::invalid_argument(
            "RHCA policy fallback goal limit must be between zero and ten"
        );
    }
    if (!std::isfinite(config_.rootActionMutationRate)
        || (config_.rootActionMutationRate != -1.0
            && (config_.rootActionMutationRate < 0.0
                || config_.rootActionMutationRate > 1.0))
        || (config_.rootSelectionOnly
            && (config_.resampleOffspring || config_.useBehavioralPolicyMutation
                || config_.rootActionMutationRate != -1.0))
        || (config_.resampleOffspring && config_.rootActionMutationRate != -1.0)) {
        throw std::invalid_argument("Invalid or conflicting root offspring controls");
    }
    if (!std::isfinite(config_.crossoverRate)
        || !std::isfinite(config_.mutationRate)
        || !std::isfinite(config_.worstCaseWeight)
         || !std::isfinite(config_.reactiveOpponentWeight)
         || !std::isfinite(config_.maximumImmediateSacrifice)
         || !std::isfinite(config_.guidedGeneProbability)
         || !std::isfinite(config_.finalValidationReserveFraction)
         || !std::isfinite(config_.finalScreenWeight)
         || !std::isfinite(config_.finalValidationWeight)
         || !std::isfinite(config_.policyInitialNoise)
         || !std::isfinite(config_.policyMutationStddev)
         || !std::isfinite(config_.policyWeightLimit)
         || !std::isfinite(config_.cvarWeight)
         || !std::isfinite(config_.cvarFraction)
         || !std::isfinite(config_.persistentPolicyMinimumDistance)
         || !std::isfinite(config_.tacticalValidationWeight)
         || !std::isfinite(config_.fixedOpponentPortfolioWeight)
         || !std::isfinite(config_.immediateRootScoreWeight)
         || !std::isfinite(config_.macroPriorStrength)
         || !std::isfinite(config_.macroPureExplorationRate)
        || config_.crossoverRate < 0.0
        || config_.crossoverRate > 1.0
        || config_.mutationRate < 0.0
        || config_.mutationRate > 1.0
        || config_.worstCaseWeight < 0.0
        || config_.worstCaseWeight > 1.0
         || config_.reactiveOpponentWeight < 0.0
         || config_.maximumImmediateSacrifice < 0.0
         || config_.guidedGeneProbability < 0.0
         || config_.guidedGeneProbability > 1.0
         || config_.finalValidationReserveFraction < 0.0
         || config_.finalValidationReserveFraction >= 1.0
         || config_.finalScreenWeight < 0.0
         || config_.finalScreenWeight > 1.0
         || config_.finalValidationWeight < 0.0
         || config_.finalValidationWeight > 1.0
         || config_.policyInitialNoise < 0.0
         || config_.policyMutationStddev < 0.0
         || config_.policyWeightLimit <= 0.0
         || config_.cvarWeight < 0.0
         || config_.cvarWeight > 1.0
         || config_.cvarFraction <= 0.0
         || config_.cvarFraction > 1.0
         || config_.worstCaseWeight + config_.cvarWeight > 1.0
         || config_.persistentPolicyMinimumDistance < 0.0
         || config_.fixedOpponentPortfolioWeight <= 0.0
         || config_.immediateRootScoreWeight < 0.0
         || config_.immediateRootScoreWeight > 1.0
         || config_.macroPriorStrength < 0.0
         || config_.macroPriorStrength > 1.0
         || config_.macroPureExplorationRate <= 0.0
         || config_.macroPureExplorationRate > 1.0
         || config_.tacticalValidationWeight < 0.0
         || config_.tacticalValidationWeight > 1.0) {
        throw std::invalid_argument(
            "RHCA rates and risk weight must be between zero and one"
        );
    }
    if (!std::isfinite(config_.pathRepetitionPenalty)
        || !std::isfinite(config_.gameHistoryRepetitionPenalty)
        || config_.pathRepetitionPenalty < 0.0
        || config_.gameHistoryRepetitionPenalty < 0.0) {
        throw std::invalid_argument(
            "RHCA repetition penalties must be finite and nonnegative"
        );
    }
    if (config_.useAdaptiveHorizon
        && (config_.endgameGoalPieces < 1
            || config_.endgameGoalPieces > 10
            || config_.finishGoalPieces < config_.endgameGoalPieces
            || config_.finishGoalPieces > 10
            || config_.endgameHorizonPlies < config_.horizonPlies
            || config_.finishHorizonPlies
                < config_.endgameHorizonPlies)) {
        throw std::invalid_argument(
            "RHCA adaptive horizons need ordered 1-10 thresholds and "
            "nondecreasing horizons"
        );
    }
    if ((config_.finalValidationCandidates == 0)
        != (config_.finalValidationReserveFraction == 0.0)) {
        throw std::invalid_argument(
            "RHCA final validation needs both candidates and reserve"
        );
    }
    if (config_.usePersistentOpponentArchive
        && config_.opponentArchiveSize == 0) {
        throw std::invalid_argument(
            "Persistent RHCA opponents require local archive sampling"
        );
    }
}

std::string RhcaAgent::name() const {
    std::ostringstream output;
    output << "rhca-h" << config_.horizonPlies
           << "-p" << config_.populationSize
           << "-e" << config_.eliteCount
           << "-s" << config_.opponentSubpopulationSize
           << "-g" << config_.maximumGenerations
           << "-m" << config_.mutationRate
           << "-r" << config_.worstCaseWeight;
    if (config_.rootActionMutationRate >= 0.0) {
        output << "-root-m" << config_.rootActionMutationRate;
    }
    if (config_.rootSelectionOnly) output << "-root-selection-only";
    if (config_.resampleOffspring) {
        output << "-prior-resampling";
    } else if (config_.crossoverRate == 0.0) {
        output << "-no-crossover";
    }
    if (config_.maximumStagnantGenerations != 0) {
        output << "-novelty-stop" << config_.maximumStagnantGenerations;
    }
    if (config_.reactiveOpponentWeight > 0.0) {
        output << "-ro" << config_.reactiveOpponentSampleSize
               << "x" << config_.reactiveOpponentWeight;
    }
    if (config_.usePolicyFallback) {
        output << "-sf" << config_.maximumImmediateSacrifice
               << "g" << config_.policyFallbackGoalLimit;
        if (!config_.executePolicyFallback) output << "-shadow-only";
    }
    if (config_.immediateRootScoreWeight > 0.0) {
        output << "-root-blend" << config_.immediateRootScoreWeight;
    }
    if (config_.useWarmStart) {
        output << "-ws";
    }
    if (config_.usePolicyOrderedGenes) {
        output << "-policy" << config_.guidedGeneProbability
               << "x" << config_.guidedRankCount;
    }
    if (config_.evolutionaryDecoder
        != EvolutionaryDecoder::IndexModulo) {
        output << "-decoder-"
               << evolutionaryDecoderName(config_.evolutionaryDecoder);
        if (config_.evolutionaryDecoder
            == EvolutionaryDecoder::MacroFeatureKey) {
            output << "-prior" << config_.macroPriorStrength
                   << "-explore" << config_.macroPureExplorationRate;
        } else if (config_.evolutionaryDecoder
                   == EvolutionaryDecoder::MacroRankKey) {
            output << "-ranks" << config_.macroPolicyCandidateRanks;
        }
    }
    if (config_.useStateConditionedPolicy) {
        output << "-closed-policy";
        if (config_.useBehavioralPolicyMutation) output << "-boundary-mutation";
        if (config_.statePolicyPrior
            == RhcaConfig::StatePolicyPrior::MultiTeacher) {
            output << "-multiteacher-prior";
        } else if (config_.statePolicyPrior
                   == RhcaConfig::StatePolicyPrior::ShrunkMultiTeacher) {
            output << "-multiteacher-shrunk-prior";
        }
        if (config_.cvarWeight > 0.0) {
            output << "-cvar" << config_.cvarFraction
                   << 'x' << config_.cvarWeight;
        }
        if (config_.usePersistentOpponentArchive) {
            output << "-persistent"
                   << config_.persistentOpponentArchiveSize;
        }
    }
    if (config_.useMacroPolicyGenes) {
        output << "-macro" << MacroPolicyCount
               << 'x' << config_.macroPolicyCandidateRanks;
        if (config_.useTeacherPolicyPrior) {
            output << "-teacher-prior";
        }
    }
    if (config_.macroValidationAnchors > 0) {
        output << "-anchors" << config_.macroValidationAnchors;
    }
    if (config_.fixedOpponentPortfolioSize > 0) {
        output << "-fixed-opponents"
               << config_.fixedOpponentPortfolioSize
               << 'x' << config_.fixedOpponentPortfolioWeight;
    }
    if (config_.useTacticalMinimaxValidation) {
        output << "-tactical" << config_.tacticalOpponentMoves
               << 'x' << config_.tacticalReplyMoves
               << 'w' << config_.tacticalValidationWeight;
    }
    if (config_.useFastReactiveOpponent) {
        output << "-fast-reactive";
    }
    if (config_.useFastEvolutionEvaluation) {
        output << "-multifidelity";
    }
    if (config_.parentTournamentSize > 0) {
        output << "-t" << config_.parentTournamentSize;
    }
    if (config_.randomImmigrants > 0) {
        output << "-i" << config_.randomImmigrants;
    }
    if (config_.rootActionEliteCount > 0) {
        output << "-diverse" << config_.rootActionEliteCount;
    }
    if (config_.useRootActionArchive) {
        output << "-action-archive";
    }
    if (config_.opponentArchiveSize > 0) {
        output << "-hof" << config_.opponentArchiveSize
               << "x" << config_.opponentArchiveSamples;
        if (config_.opponentArchiveMinimumEvaluations > 0
            || config_.opponentArchiveMinimumTimeMilliseconds > 0) {
            output << "-budget-gate"
                   << config_.opponentArchiveMinimumEvaluations
                   << 'x'
                   << config_.opponentArchiveMinimumTimeMilliseconds;
        }
    }
    if (config_.useAdaptiveHorizon) {
        output << "-eg" << config_.endgameGoalPieces
               << "h" << config_.endgameHorizonPlies
               << "-f" << config_.finishGoalPieces
               << "h" << config_.finishHorizonPlies;
        if (config_.adaptiveHorizonMinimumEvaluations > 0
            || config_.adaptiveHorizonMinimumTimeMilliseconds > 0) {
            output << "-budget-gate"
                   << config_.adaptiveHorizonMinimumEvaluations
                   << 'x'
                   << config_.adaptiveHorizonMinimumTimeMilliseconds;
        }
    }
    if (config_.finalValidationCandidates > 0) {
        if (config_.finalScreenCandidates > 0) {
            output << "-screen" << config_.finalScreenCandidates
                   << "x" << config_.finalScreenWeight;
            if (config_.usePreciseFinalScreenEvaluation) {
                output << "-precise";
            }
            if (config_.mixImmediateFinalScreenCandidates) {
                output << "-mixed";
            }
        }
        output << "-validate" << config_.finalValidationCandidates
               << "x" << config_.finalValidationWeight
               << "r" << config_.finalValidationReserveFraction;
        if (config_.useFinalValidationEnsemble) {
            output << "-ensemble";
        }
    }
    output << (config_.useTacticalSafetyGuard ? "-tactical-safety-on" : "-tactical-safety-off");
    if (config_.useImmediateWinClosure) {
        output << "-immediate-win-closure";
    }
    return output.str();
}

void RhcaAgent::reset() {
    previousBestGenome_.clear();
    previousBestOpponentGenome_.clear();
    previousBestPolicyWeights_.clear();
    previousBestOpponentPolicyWeights_.clear();
    persistentOpponentPolicies_.clear();
    lastRootRecommendations_.clear();
    lastDecisionTrace_.reset();
    gameHistory_.clear();
    lastObserved_.reset();
    lastGenerationCapture_.reset();
    lastExecutionMemoryCapture_.reset();
    lastSequenceCapture_.reset();
}

void RhcaAgent::observe(const GameState& state) {
    const PositionKey key = positionKey(state);
    if (lastObserved_ && *lastObserved_ == key) {
        return;
    }
    ++gameHistory_[key];
    lastObserved_ = key;
}

Move RhcaAgent::chooseMove(
    const GameState& state,
    const SearchBudget& budget,
    std::mt19937_64& random,
    SearchStats& stats
) {
    stats = {};
    const auto start = std::chrono::steady_clock::now();
    struct FullCallElapsed {
        SearchStats& stats;
        std::chrono::steady_clock::time_point start;
        ~FullCallElapsed() {
            stats.elapsed = std::chrono::steady_clock::now() - start;
        }
    } fullCallElapsed{stats, start};
    lastRootRecommendations_.clear();
    lastDecisionTrace_.reset();
    lastGenerationCapture_.reset();
    lastExecutionMemoryCapture_.reset();
    lastSequenceCapture_.reset();
    observe(state);
    const std::vector<Move> legalMoves = generator_.generate(state);
    stats.generatedNodes += legalMoves.size();
    if (legalMoves.empty()) {
        throw std::runtime_error("RhcaAgent has no legal move");
    }

    GameState winningProbe = state;
    for (const Move& move : legalMoves) {
        const Undo undo = Rules::apply(winningProbe, move);
        const bool wins = Rules::hasWon(
            winningProbe, state.turn(), evaluator_.board()
        );
        Rules::undo(winningProbe, undo);
        if (wins) {
            stats.maximumDepthReached = 1;
            stats.elapsed = std::chrono::steady_clock::now() - start;
            previousBestGenome_.clear();
            previousBestOpponentGenome_.clear();
            previousBestPolicyWeights_.clear();
            previousBestOpponentPolicyWeights_.clear();
            lastRootRecommendations_.push_back({move, WinScore});
            return move;
        }
    }

    // Keep canonical root indices for every decoder and capture. Safety only
    // constrains the executed action, never the evolutionary search population.
    std::vector<bool> unsafeRoot(legalMoves.size(), false);
    bool hasSafeRoot = true;
    const Player enemy = opponent(state.turn());
    if (config_.useTacticalSafetyGuard && evaluator_.goalOccupancy(state, enemy) == 9) {
        hasSafeRoot = false;
        GameState probe = state;
        for (std::size_t index = 0; index < legalMoves.size(); ++index) {
            const Undo rootUndo = Rules::apply(probe, legalMoves[index]);
            for (const Move& reply : generator_.generate(probe)) {
                const Undo replyUndo = Rules::apply(probe, reply);
                ++stats.tacticalSafetyChecks;
                const bool loses = rootWon(Rules::result(probe, evaluator_.board()), enemy);
                Rules::undo(probe, replyUndo);
                if (loses) {
                    unsafeRoot[index] = true;
                    break;
                }
            }
            Rules::undo(probe, rootUndo);
            hasSafeRoot = hasSafeRoot || !unsafeRoot[index];
        }
    }

    RhcaConfig effectiveConfig = config_;
    const bool enoughArchiveEvaluations = budget.maxEvaluations == 0
        || budget.maxEvaluations
            >= config_.opponentArchiveMinimumEvaluations;
    const bool enoughArchiveTime = budget.timeLimit.count() == 0
        || static_cast<std::size_t>(budget.timeLimit.count())
            >= config_.opponentArchiveMinimumTimeMilliseconds;
    if (!enoughArchiveEvaluations || !enoughArchiveTime) {
        effectiveConfig.opponentArchiveSize = 0;
        effectiveConfig.opponentArchiveSamples = 0;
    }
    const bool enoughEvaluationBudget = budget.maxEvaluations == 0
        || budget.maxEvaluations
            >= config_.adaptiveHorizonMinimumEvaluations;
    const bool enoughTimeBudget = budget.timeLimit.count() == 0
        || static_cast<std::size_t>(budget.timeLimit.count())
            >= config_.adaptiveHorizonMinimumTimeMilliseconds;
    if (config_.useAdaptiveHorizon
        && enoughEvaluationBudget
        && enoughTimeBudget) {
        const int maximumGoalPieces = std::max(
            evaluator_.goalOccupancy(state, state.turn()),
            evaluator_.goalOccupancy(state, opponent(state.turn()))
        );
        if (maximumGoalPieces >= config_.finishGoalPieces) {
            effectiveConfig.horizonPlies = config_.finishHorizonPlies;
            stats.usedFinishWidening = true;
        } else if (maximumGoalPieces >= config_.endgameGoalPieces) {
            effectiveConfig.horizonPlies = config_.endgameHorizonPlies;
            stats.usedEndgameExtension = true;
        }
    }

    const std::size_t rootGeneCount = effectiveConfig.useStateConditionedPolicy
        ? 1
        : (effectiveConfig.horizonPlies + 1) / 2;
    const std::size_t opponentGeneCount =
        effectiveConfig.useStateConditionedPolicy
            ? 1
            : effectiveConfig.horizonPlies / 2;
    const SearchBudget firstStageBudget = evolutionBudget(
        budget, effectiveConfig.finalValidationReserveFraction
    );
    CoevolutionContext context{
        generator_, evaluator_, policyGeometry_, effectiveConfig,
        firstStageBudget, gameHistory_,
        state.turn(),
        stats, start, {}, {}, {}, {}, {}, {}
    };

    std::vector<double> immediateScores(
        legalMoves.size(), std::numeric_limits<double>::lowest()
    );
    std::size_t bestImmediateIndex = 0;
    double bestImmediateScore = std::numeric_limits<double>::lowest();
    bool hasImmediateScore = false;
    if (config_.usePolicyFallback
        || config_.immediateRootScoreWeight > 0.0) {
        GameState immediateProbe = state;
        for (std::size_t index = 0; index < legalMoves.size(); ++index) {
            const Undo undo = Rules::apply(immediateProbe, legalMoves[index]);
            double score = 0.0;
            const bool evaluated = context.evaluate(
                immediateProbe, score, true
            );
            if (evaluated) {
                const auto historical = gameHistory_.find(
                    positionKey(immediateProbe)
                );
                if (historical != gameHistory_.end()) {
                    score -= config_.gameHistoryRepetitionPenalty
                        * static_cast<double>(historical->second);
                }
                immediateScores[index] = score;
            }
            Rules::undo(immediateProbe, undo);
            if (!evaluated) {
                break;
            }
            if (!hasImmediateScore || score > bestImmediateScore) {
                hasImmediateScore = true;
                bestImmediateScore = score;
                bestImmediateIndex = index;
            }
        }
    }

    const auto safeSelection = [&](std::size_t selected,
                                   std::optional<std::size_t> proposed) {
        if (!config_.useTacticalSafetyGuard) return selected;
        if (!unsafeRoot[selected] || !hasSafeRoot) return selected;
        ++stats.tacticalSafetyOverrides;
        if (proposed && !unsafeRoot[*proposed]) return *proposed;
        std::optional<std::size_t> best;
        for (std::size_t index = 0; index < legalMoves.size(); ++index) {
            if (!unsafeRoot[index]
                && (!best || immediateScores[index] > immediateScores[*best])) {
                best = index;
            }
        }
        // With no budgeted safe score, retain the first canonical safe action.
        return *best;
    };

    std::vector<Genome> roots;
    std::vector<Genome> opponents;
    std::vector<Genome> opponentArchive;
    std::unordered_map<std::size_t, Genome> rootActionArchive;
    roots.reserve(effectiveConfig.populationSize);
    opponents.reserve(effectiveConfig.populationSize);
    if (effectiveConfig.useStateConditionedPolicy
        && effectiveConfig.usePersistentOpponentArchive) {
        for (const std::vector<double>& policy : persistentOpponentPolicies_) {
            updateOpponentArchive(
                opponentArchive,
                storedPolicyGenome(policy),
                effectiveConfig.opponentArchiveSize
            );
        }
    }
    const bool hasRankWarmStart = config_.useWarmStart
        && !effectiveConfig.useStateConditionedPolicy
        && !previousBestGenome_.empty()
        && !previousBestOpponentGenome_.empty();
    const bool hasPolicyWarmStart = config_.useWarmStart
        && effectiveConfig.useStateConditionedPolicy
        && previousBestPolicyWeights_.size() == StatePolicyWeightCount
        && previousBestOpponentPolicyWeights_.size()
            == StatePolicyWeightCount;
    const bool hasWarmStart = hasRankWarmStart || hasPolicyWarmStart;
    for (std::size_t index = 0;
         index < effectiveConfig.populationSize; ++index) {
        Genome rootGenome;
        Genome opponentGenome;
        if (index == 0 && hasPolicyWarmStart) {
            rootGenome = randomGenome(
                rootGeneCount, effectiveConfig, random
            );
            opponentGenome = randomGenome(
                opponentGeneCount, effectiveConfig, random
            );
            rootGenome.policyWeights = previousBestPolicyWeights_;
            opponentGenome.policyWeights =
                previousBestOpponentPolicyWeights_;
        } else if (index == 0 && hasRankWarmStart) {
            warmStartGenome(
                rootGenome,
                previousBestGenome_,
                rootGeneCount,
                effectiveConfig,
                random
            );
            warmStartGenome(
                opponentGenome,
                previousBestOpponentGenome_,
                opponentGeneCount,
                effectiveConfig,
                random
            );
        } else {
            rootGenome = randomGenome(
                rootGeneCount, effectiveConfig, random
            );
            opponentGenome = randomGenome(
                opponentGeneCount, effectiveConfig, random
            );
        }
        if (effectiveConfig.useStateConditionedPolicy) {
            const std::size_t representedRank =
                index * legalMoves.size() / effectiveConfig.populationSize;
            rootGenome.genes.front() = representedRank;
        } else if (!(index == 0 && hasRankWarmStart)) {
            const std::size_t representedMove =
                index * legalMoves.size() / effectiveConfig.populationSize;
            rootGenome.genes.front() = encodeEvolutionaryMove(
                evaluator_.board(),
                state,
                legalMoves,
                representedMove,
                genePolicy(effectiveConfig)
            );
        }
        const std::size_t policySeedIndex = hasWarmStart ? 1 : 0;
        if (hasImmediateScore && index == policySeedIndex) {
            rootGenome.genes.front() = encodeEvolutionaryMove(
                evaluator_.board(),
                state,
                legalMoves,
                bestImmediateIndex,
                genePolicy(effectiveConfig)
            );
        }
        roots.push_back(std::move(rootGenome));
        opponents.push_back(std::move(opponentGenome));
    }

    const auto initialRootCapture = captureSequence_ ? snapshots(roots) : std::vector<RhcaGenomeSnapshot>{};
    const auto initialOpponentCapture = captureSequence_ ? snapshots(opponents) : std::vector<RhcaGenomeSnapshot>{};
    const bool initialComplete = evaluateAndSort(
        state, roots, opponents, opponentArchive, context, random
    );
    if (config_.useRootActionArchive) {
        updateRootActionArchive(
            state, legalMoves, roots, context, rootActionArchive
        );
        stats.archivedRootActions = rootActionArchive.size();
    }
    if (roots.front().samples == 0) {
        const std::size_t fallback = safeSelection(
            hasImmediateScore ? bestImmediateIndex : 0, std::nullopt
        );
        lastRootRecommendations_.push_back({
            legalMoves[fallback],
            immediateScores[fallback] != std::numeric_limits<double>::lowest()
                ? immediateScores[fallback] : 0.0,
        });
        stats.elapsed = std::chrono::steady_clock::now() - start;
        return legalMoves[fallback];
    }

    Genome champion = roots.front();
    Genome rivalChampion = opponents.front();
    updateOpponentArchive(
        opponentArchive,
        rivalChampion,
        effectiveConfig.opponentArchiveSize
    );
    if (initialComplete) {
        std::size_t stagnantGenerations = 0;
        for (std::size_t generation = 0;
             generation < config_.maximumGenerations
             && !context.budgetReached(); ++generation) {
            const std::size_t evaluationsBefore = stats.evaluatedStates;
            const std::size_t moveStatesBefore = context.moveCache.size();
            const bool captureThis = captureGeneration_ == generation + 1;
            if (captureThis) {
                lastGenerationCapture_ = RhcaGenerationCapture{
                    generation + 1, effectiveConfig.horizonPlies, legalMoves.size(),
                    snapshots(roots), snapshots(opponents), {}, {},
                    snapshots(opponentArchive), random, random, state,
                    evaluator_.board().duelLayout(),
                    std::make_shared<const RhcaConfig>(effectiveConfig), gameHistory_,
                    modelIdentity(effectiveConfig), modelIdentity(effectiveConfig, &evaluator_), {}
                };
            }
            std::vector<Genome> nextOpponents = nextGeneration(
                opponents, effectiveConfig, random, stats, 0,
                &context.policyWitnesses[static_cast<std::size_t>(opponent(state.turn()))]
            );
            std::vector<Genome> nextRoots = nextGeneration(
                roots, effectiveConfig, random, stats, legalMoves.size(),
                &context.policyWitnesses[static_cast<std::size_t>(state.turn())]
            );
            if (captureThis) {
                lastGenerationCapture_->children = snapshots(nextRoots);
                lastGenerationCapture_->opponentChildren = snapshots(nextOpponents);
                lastGenerationCapture_->randomAfter = random;
                lastGenerationCapture_->contextIdentity = captureIdentity(*lastGenerationCapture_);
            }
            if (!evaluateAndSort(
                    state,
                    nextRoots,
                    nextOpponents,
                    opponentArchive,
                    context,
                    random)) {
                break;
            }
            roots = std::move(nextRoots);
            opponents = std::move(nextOpponents);
            champion = roots.front();
            rivalChampion = opponents.front();
            updateOpponentArchive(
                opponentArchive,
                rivalChampion,
                effectiveConfig.opponentArchiveSize
            );
            if (config_.useRootActionArchive) {
                updateRootActionArchive(
                    state,
                    legalMoves,
                    roots,
                    context,
                    rootActionArchive
                );
                stats.archivedRootActions = rootActionArchive.size();
            }
            ++stats.generationsCompleted;
            // Genotype changes can decode to already-seen trajectories indefinitely.
            stagnantGenerations = stats.evaluatedStates == evaluationsBefore
                    && context.moveCache.size() == moveStatesBefore
                ? stagnantGenerations + 1 : 0;
            if (effectiveConfig.maximumStagnantGenerations != 0
                && stagnantGenerations >= effectiveConfig.maximumStagnantGenerations) {
                stats.stoppedForStagnation = true;
                break;
            }
        }
    }

    if (effectiveConfig.finalValidationCandidates > 0) {
        context.budget = budget;
        Genome validatedChampion = champion;
        double bestCombinedFitness = std::numeric_limits<double>::lowest();
        std::unordered_set<std::size_t> validatedRootMoves;
        std::size_t validatedCandidates = 0;
        std::vector<Genome> validationPool;
        if (config_.useRootActionArchive) {
            validationPool.reserve(rootActionArchive.size());
            for (const auto& [unused, candidate] : rootActionArchive) {
                static_cast<void>(unused);
                validationPool.push_back(candidate);
            }
            std::stable_sort(
                validationPool.begin(),
                validationPool.end(),
                [](const Genome& left, const Genome& right) {
                    return left.fitness > right.fitness;
                }
            );
        } else {
            validationPool = roots;
        }
        if (effectiveConfig.finalScreenCandidates > 0) {
            if (effectiveConfig.mixImmediateFinalScreenCandidates
                && hasImmediateScore) {
                std::vector<Genome> immediateOrder = validationPool;
                std::stable_sort(
                    immediateOrder.begin(),
                    immediateOrder.end(),
                    [&](const Genome& left, const Genome& right) {
                        const std::size_t leftMove = context.decode(
                            state, legalMoves, left.genes.front()
                        );
                        const std::size_t rightMove = context.decode(
                            state, legalMoves, right.genes.front()
                        );
                        return immediateScores[leftMove]
                            > immediateScores[rightMove];
                    }
                );
                std::vector<Genome> mixed;
                mixed.reserve(validationPool.size());
                std::unordered_set<std::size_t> mixedMoves;
                const auto appendDistinct = [&](const Genome& candidate) {
                    const std::size_t action = context.decode(
                        state, legalMoves, candidate.genes.front()
                    );
                    if (mixedMoves.insert(action).second) {
                        mixed.push_back(candidate);
                    }
                };
                for (std::size_t index = 0;
                     index < validationPool.size();
                     ++index) {
                    appendDistinct(validationPool[index]);
                    appendDistinct(immediateOrder[index]);
                }
                validationPool = std::move(mixed);
            }
            std::vector<Genome> screened;
            screened.reserve(effectiveConfig.finalScreenCandidates);
            std::unordered_set<std::size_t> screenedRootMoves;
            for (const Genome& candidate : validationPool) {
                if (candidate.samples == 0
                    || screened.size()
                        >= effectiveConfig.finalScreenCandidates
                    || context.budgetReached()) {
                    break;
                }
                const std::size_t rootMove = context.decode(
                    state, legalMoves, candidate.genes.front()
                );
                if (!screenedRootMoves.insert(rootMove).second) {
                    continue;
                }
                const PairResult screening = evaluatePair(
                    state,
                    candidate,
                    rivalChampion,
                    context,
                    true,
                    false,
                    effectiveConfig.usePreciseFinalScreenEvaluation
                );
                ++stats.finalScreenRollouts;
                if (!screening.complete) {
                    break;
                }
                Genome scored = candidate;
                scored.fitness =
                    (1.0 - effectiveConfig.finalScreenWeight)
                        * candidate.fitness
                    + effectiveConfig.finalScreenWeight
                        * screening.rootFitness;
                screened.push_back(std::move(scored));
            }
            if (!screened.empty()) {
                std::stable_sort(
                    screened.begin(),
                    screened.end(),
                    [](const Genome& left, const Genome& right) {
                        return left.fitness > right.fitness;
                    }
                );
                validationPool = std::move(screened);
            }
        }
        for (const Genome& candidate : validationPool) {
            if (candidate.samples == 0
                || validatedCandidates
                    >= effectiveConfig.finalValidationCandidates
                || context.budgetReached()) {
                break;
            }
            const std::size_t rootMove = context.decode(
                state, legalMoves, candidate.genes.front()
            );
            if (!validatedRootMoves.insert(rootMove).second) {
                continue;
            }
            const PairResult reactiveValidation = evaluatePair(
                state,
                candidate,
                rivalChampion,
                context,
                true,
                true,
                true
            );
            ++stats.finalValidationRollouts;
            if (!reactiveValidation.complete) {
                break;
            }
            std::vector<double> validationScores{
                reactiveValidation.rootFitness
            };
            if (effectiveConfig.useFinalValidationEnsemble) {
                const PairResult coevolvedValidation = evaluatePair(
                    state,
                    candidate,
                    rivalChampion,
                    context,
                    false,
                    false,
                    true
                );
                ++stats.finalValidationRollouts;
                if (!coevolvedValidation.complete) {
                    break;
                }
                validationScores.push_back(coevolvedValidation.rootFitness);
                const auto historicalRival = std::find_if(
                    opponentArchive.begin(),
                    opponentArchive.end(),
                    [&rivalChampion](const Genome& archived) {
                        return archived.genes != rivalChampion.genes;
                    }
                );
                if (historicalRival != opponentArchive.end()) {
                    const PairResult archiveValidation = evaluatePair(
                        state,
                        candidate,
                        *historicalRival,
                        context,
                        false,
                        false,
                        true
                    );
                    ++stats.finalValidationRollouts;
                    if (!archiveValidation.complete) {
                        break;
                    }
                    validationScores.push_back(archiveValidation.rootFitness);
                }
            }
            bool anchorsComplete = true;
            for (std::size_t anchor = 0;
                 anchor < effectiveConfig.macroValidationAnchors; ++anchor) {
                const Genome fixedOpponent = macroAnchorGenome(
                    anchor, opponentGeneCount
                );
                const PairResult anchorValidation = evaluatePair(
                    state,
                    candidate,
                    fixedOpponent,
                    context,
                    false,
                    false,
                    true
                );
                ++stats.finalValidationRollouts;
                if (!anchorValidation.complete) {
                    anchorsComplete = false;
                    break;
                }
                validationScores.push_back(anchorValidation.rootFitness);
            }
            if (!anchorsComplete) {
                break;
            }
            ++validatedCandidates;
            Genome validationSummary;
            for (const double score : validationScores) {
                validationSummary.addSample(score);
            }
            validationSummary.finishFitness(
                effectiveConfig.worstCaseWeight,
                effectiveConfig.cvarWeight,
                effectiveConfig.cvarFraction
            );
            double validationFitness = validationSummary.fitness;
            if (effectiveConfig.useTacticalMinimaxValidation) {
                const PairResult tactical = tacticalRootMoveScore(
                    state, legalMoves[rootMove], context
                );
                ++stats.tacticalValidationRollouts;
                if (!tactical.complete) {
                    break;
                }
                validationFitness =
                    (1.0 - effectiveConfig.tacticalValidationWeight)
                        * validationFitness
                    + effectiveConfig.tacticalValidationWeight
                        * tactical.rootFitness;
            }
            double combinedFitness =
                (1.0 - effectiveConfig.finalValidationWeight)
                    * candidate.fitness
                + effectiveConfig.finalValidationWeight
                    * validationFitness;
            if (effectiveConfig.immediateRootScoreWeight > 0.0
                && std::isfinite(immediateScores[rootMove])) {
                combinedFitness =
                    (1.0 - effectiveConfig.immediateRootScoreWeight)
                        * combinedFitness
                    + effectiveConfig.immediateRootScoreWeight
                        * immediateScores[rootMove];
            }
            if (combinedFitness > bestCombinedFitness) {
                bestCombinedFitness = combinedFitness;
                validatedChampion = candidate;
            }
        }
        if (validatedCandidates > 0) {
            champion = std::move(validatedChampion);
        }
    }

    previousBestGenome_ = champion.genes;
    previousBestOpponentGenome_ = rivalChampion.genes;
    if (effectiveConfig.useStateConditionedPolicy) {
        previousBestPolicyWeights_ = champion.policyWeights;
        previousBestOpponentPolicyWeights_ = rivalChampion.policyWeights;
        if (effectiveConfig.usePersistentOpponentArchive) {
            updatePersistentPolicyArchive(
                persistentOpponentPolicies_,
                rivalChampion.policyWeights,
                effectiveConfig.persistentOpponentArchiveSize,
                effectiveConfig.persistentPolicyMinimumDistance
            );
        }
    }
    std::size_t selected = decodeEvolutionaryGene(
        evaluator_.board(),
        state,
        legalMoves,
        champion.genes.front(),
        genePolicy(effectiveConfig)
    );
    const int rootGoalPieces = evaluator_.goalOccupancy(
        state, state.turn()
    );
    RhcaDecisionTrace trace;
    const std::size_t proposed = selected;
    trace.proposed = legalMoves[selected];
    trace.proposedFitness = champion.fitness;
    if (hasImmediateScore) {
        trace.immediateBest = legalMoves[bestImmediateIndex];
        trace.bestImmediateScore = bestImmediateScore;
        if (immediateScores[selected] != std::numeric_limits<double>::lowest()) {
            trace.proposedImmediateScore = immediateScores[selected];
        }
    }
    trace.fallbackRecommended = config_.usePolicyFallback
        && rootGoalPieces <= config_.policyFallbackGoalLimit
        && hasImmediateScore
        && immediateScores[selected] + config_.maximumImmediateSacrifice
            < bestImmediateScore;
    if (trace.fallbackRecommended && config_.executePolicyFallback) {
        selected = bestImmediateIndex;
        stats.usedPolicyFallback = true;
    }
    const std::size_t preSafety = selected;
    selected = safeSelection(selected, proposed);
    if (selected != preSafety) {
        trace.preSafetyMove = legalMoves[preSafety];
        trace.tacticalSafetyOverride = true;
        trace.tacticalSafetyRescuedProposal = selected == proposed;
        stats.usedPolicyFallback = false;
    }
    trace.fallbackApplied = stats.usedPolicyFallback;
    lastDecisionTrace_ = std::move(trace);

    if (captureExecutionMemory_) {
        RhcaExecutionMemoryCapture capture{
            state, lastDecisionTrace_->proposed, legalMoves[selected],
            stats.usedPolicyFallback, rootActionArchive.size(), snapshot(champion), std::nullopt
        };
        if (capture.proposedMove == capture.executedMove) {
            capture.executionCandidate = capture.champion;
        } else if (const auto found = rootActionArchive.find(selected);
                   found != rootActionArchive.end() && found->second.samples > 0) {
            capture.executionCandidate = snapshot(found->second);
        }
        if (capture.executionCandidate
            && context.decode(state, legalMoves, capture.executionCandidate->genes.front()) != selected) {
            throw std::logic_error("Execution-memory archive action mismatch");
        }
        // Passive capture only: neither inherited memory nor the selected move changes.
        lastExecutionMemoryCapture_ = std::move(capture);
    }

    if (captureSequence_) {
        lastSequenceCapture_ = RhcaSequenceCapture{
            state, evaluator_.board().duelLayout(), snapshot(champion), snapshot(rivalChampion),
            initialRootCapture, initialOpponentCapture, gameHistory_,
            std::make_shared<const RhcaConfig>(effectiveConfig), modelIdentity(effectiveConfig, &evaluator_)
        };
    }

    std::vector<std::pair<std::size_t, double>> rankedActions;
    if (!rootActionArchive.empty()) {
        rankedActions.reserve(rootActionArchive.size());
        for (const auto& [action, candidate] : rootActionArchive) {
            rankedActions.emplace_back(action, candidate.fitness);
        }
    } else {
        rankedActions.reserve(roots.size());
        std::unordered_map<std::size_t, double> bestByAction;
        for (const Genome& candidate : roots) {
            if (candidate.samples == 0) {
                continue;
            }
            const std::size_t action = context.decode(
                state, legalMoves, candidate.genes.front()
            );
            const auto existing = bestByAction.find(action);
            if (existing == bestByAction.end()
                || candidate.fitness > existing->second) {
                bestByAction.insert_or_assign(action, candidate.fitness);
            }
        }
        for (const auto& [action, fitness] : bestByAction) {
            rankedActions.emplace_back(action, fitness);
        }
    }
    std::stable_sort(
        rankedActions.begin(), rankedActions.end(),
        [](const auto& left, const auto& right) {
            return left.second > right.second;
        }
    );
    if (selected == proposed) {
        lastDecisionTrace_->executedFitness = champion.fitness;
    } else {
        const auto sampled = std::find_if(rankedActions.begin(), rankedActions.end(),
            [selected](const auto& action) { return action.first == selected; });
        if (sampled != rankedActions.end()) {
            lastDecisionTrace_->executedFitness = sampled->second;
        }
    }
    lastRootRecommendations_.push_back({
        legalMoves[selected], lastDecisionTrace_->executedFitness.value_or(
            std::numeric_limits<double>::lowest())
    });
    for (const auto& [action, fitness] : rankedActions) {
        if (action >= legalMoves.size()
            || legalMoves[action] == legalMoves[selected]) {
            continue;
        }
        lastRootRecommendations_.push_back({legalMoves[action], fitness});
    }
    stats.elapsed = std::chrono::steady_clock::now() - start;
    return legalMoves[selected];
}

const RhcaConfig& RhcaAgent::config() const {
    return config_;
}

const std::vector<RhcaRootRecommendation>&
RhcaAgent::lastRootRecommendations() const {
    return lastRootRecommendations_;
}

const std::optional<RhcaDecisionTrace>& RhcaAgent::lastDecisionTrace() const {
    return lastDecisionTrace_;
}

void RhcaAgent::requestGenerationCapture(std::optional<std::size_t> generation) {
    if (generation && (*generation == 0 || *generation > config_.maximumGenerations)) {
        throw std::invalid_argument("Capture generation must be in the search range");
    }
    captureGeneration_ = generation;
    lastGenerationCapture_.reset();
}

const std::optional<RhcaGenerationCapture>& RhcaAgent::lastGenerationCapture() const {
    return lastGenerationCapture_;
}

void RhcaAgent::requestExecutionMemoryCapture(bool enabled) {
    if (enabled && (!config_.useStateConditionedPolicy || !config_.useWarmStart
                    || config_.useMacroPolicyGenes)) {
        throw std::invalid_argument("Execution memory capture requires warm-start state policies");
    }
    captureExecutionMemory_ = enabled;
    lastExecutionMemoryCapture_.reset();
}

const std::optional<RhcaExecutionMemoryCapture>& RhcaAgent::lastExecutionMemoryCapture() const {
    return lastExecutionMemoryCapture_;
}

void RhcaAgent::requestSequenceCaptureForResearch(bool enabled) {
    if (enabled && (config_.useStateConditionedPolicy || config_.useMacroPolicyGenes
                    || (config_.usePolicyFallback && config_.executePolicyFallback))) {
        throw std::invalid_argument("Sequence capture requires plain genes without final fallback");
    }
    captureSequence_ = enabled;
    lastSequenceCapture_.reset();
}

const std::optional<RhcaSequenceCapture>& RhcaAgent::lastSequenceCaptureForResearch() const {
    return lastSequenceCapture_;
}

namespace {

bool validSequenceGenome(const RhcaGenomeSnapshot& genome, std::size_t count) {
    return genome.genes.size() == count && genome.weights.empty()
        && std::isfinite(genome.fitness);
}

void validateSequenceConfig(
    const RhcaConfig& config,
    const MoveGenerator& generator,
    const Evaluator& evaluator
) {
    if (config.useStateConditionedPolicy || config.useMacroPolicyGenes
        || config.useBehavioralPolicyMutation
        || config.horizonPlies < 4 || config.horizonPlies > 32
        || config.populationSize < 3 || config.populationSize > 256
        || config.eliteCount >= config.populationSize
        || config.randomImmigrants >= config.populationSize - config.eliteCount) {
        throw std::invalid_argument("Invalid or unbounded plain-sequence configuration");
    }
    // Reuse production configuration validation without observing or searching.
    (void)RhcaAgent(generator, evaluator, config);
}

void validateSequenceHistory(
    const GameState& state,
    const std::unordered_map<PositionKey, std::size_t, PositionKeyHash>& history,
    const BoardTopology& board
) {
    if ((state.turn() != Player::Red && state.turn() != Player::Green)
        || !history.contains(positionKey(state)) || history.at(positionKey(state)) == 0
        || (state.ruleVariant() != RuleVariant::Classic
            && state.ruleLayout() != board.duelLayout())
        || Rules::result(state, board) != GameResult::Ongoing) {
        throw std::invalid_argument("Sequence source requires an observed ongoing state");
    }
    for (const auto& [key, count] : history) {
        if (count == 0 || (key.turn != Player::Red && key.turn != Player::Green)
            || key.ruleVariant != state.ruleVariant()
            || key.ruleLayout != state.ruleLayout()) {
            throw std::invalid_argument("Invalid sequence source history");
        }
        (void)GameState(key.red, key.green, key.turn,
                        key.ruleVariant, key.ruleLayout, key.swapWinner);
    }
}

std::vector<Move> validateSequenceSource(
    const RhcaSequenceCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator
) {
    if (!capture.config) throw std::invalid_argument("Missing sequence configuration");
    const auto& config = *capture.config;
    validateSequenceConfig(config, generator, evaluator);
    const auto rootCount = (config.horizonPlies + 1) / 2;
    const auto rivalCount = config.horizonPlies / 2;
    if (!validSequenceGenome(capture.champion, rootCount) || capture.champion.samples == 0
        || !validSequenceGenome(capture.opponentChampion, rivalCount)
        || capture.opponentChampion.samples == 0
        || capture.initialRoots.size() != config.populationSize
        || capture.initialOpponents.size() != config.populationSize
        || !std::all_of(capture.initialRoots.begin(), capture.initialRoots.end(),
                        [&](const auto& g) { return validSequenceGenome(g, rootCount) && g.samples == 0; })
        || !std::all_of(capture.initialOpponents.begin(), capture.initialOpponents.end(),
                        [&](const auto& g) { return validSequenceGenome(g, rivalCount) && g.samples == 0; })
        || evaluator.board().duelLayout() != capture.layout
        || capture.evaluationIdentity != modelIdentity(config, &evaluator)) {
        throw std::invalid_argument("Invalid or mismatched sequence panel");
    }
    std::istringstream identity(capture.evaluationIdentity);
    (void)readRhcaModel(identity);
    validateSequenceHistory(capture.state, capture.history, evaluator.board());
    // MoveGenerator has no topology accessor. Single-piece probes also detect
    // mismatched home restrictions when the captured root's legal moves agree.
    const MoveGenerator expected(evaluator.board());
    for (const auto player : {Player::Red, Player::Green}) {
        for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
            const auto piece = bit(static_cast<Cell>(index));
            const GameState probe(player == Player::Red ? piece : Bitboard{},
                                  player == Player::Green ? piece : Bitboard{}, player);
            if (generator.generate(probe) != expected.generate(probe)) {
                throw std::invalid_argument("Sequence generator layout mismatch");
            }
        }
    }
    const auto legal = generator.generate(capture.state);
    if (legal.empty() || legal != expected.generate(capture.state)) {
        throw std::invalid_argument("Sequence panel has no consistent legal root moves");
    }
    return legal;
}

RhcaAssayCell evaluateSequenceCandidate(
    const RhcaSequenceCapture& capture,
    const RhcaGenomeSnapshot& candidate,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<RhcaGenomeSnapshot>& replies,
    bool policyReplies
) {
    const auto legal = validateSequenceSource(capture, generator, evaluator);
    const auto& config = *capture.config;
    if (!validSequenceGenome(candidate, (config.horizonPlies + 1) / 2)
        || candidate.samples != 0 || replies.empty() || replies.size() > 64
        || !std::all_of(replies.begin(), replies.end(), [&](const auto& reply) {
            if (!policyReplies) return validSequenceGenome(reply, config.horizonPlies / 2);
            return reply.genes.size() == 1 && std::isfinite(reply.fitness)
                && reply.weights.size() == StatePolicyWeightCount
                && std::all_of(reply.weights.begin(), reply.weights.end(),
                               [](double x) { return std::isfinite(x); });
        })) {
        throw std::invalid_argument("Invalid sequence candidate or reply bank");
    }
    const StatePolicyGeometry geometry(evaluator.board());
    auto root = restore(candidate);
    root.resetFitness();
    RhcaAssayCell output;
    output.genome = snapshot(root);
    const auto start = std::chrono::steady_clock::now();
    CoevolutionContext context{
        generator, evaluator, geometry, config, SearchBudget{1'000'000, {}}, capture.history,
        capture.state.turn(), output.stats, start, {}, {}, {}, {}, {}, {}
    };
    output.firstMove = legal[context.decode(capture.state, legal, root.genes.front())];
    for (const auto& reply : replies) {
        auto rival = restore(reply);
        rival.resetFitness();
        std::vector<Move> path;
        const auto evaluated = evaluatePair(capture.state, root, rival, context,
                                             false, false, false, &path, policyReplies);
        ++output.stats.coevolutionPairings;
        if (!evaluated.complete || !std::isfinite(evaluated.rootFitness)
            || path.empty() || path.front() != output.firstMove) {
            throw std::runtime_error("Incomplete sequence panel");
        }
        root.addSample(evaluated.rootFitness);
        output.replyScores.push_back(evaluated.rootFitness);
        output.trajectories.push_back(std::move(path));
    }
    root.finishFitness(config.worstCaseWeight, config.cvarWeight, config.cvarFraction);
    if (!std::isfinite(root.fitness)) throw std::runtime_error("Nonfinite sequence panel fitness");
    output.fitness = root.fitness;
    output.stats.elapsed = std::chrono::steady_clock::now() - start;
    return output;
}

} // namespace

RhcaAssayCell evaluateRhcaSequenceCandidatePanel(
    const RhcaSequenceCapture& capture,
    const RhcaGenomeSnapshot& candidate,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<StatePolicyWeights>& replies
) {
    if (replies.empty() || replies.size() > 64) {
        throw std::invalid_argument("Sequence panel requires 1-64 replies");
    }
    std::vector<RhcaGenomeSnapshot> bank;
    bank.reserve(replies.size());
    for (const auto& weights : replies) {
        bank.push_back({{0}, {weights.begin(), weights.end()}, 0.0, 0});
    }
    return evaluateSequenceCandidate(capture, candidate, generator, evaluator, bank, true);
}

RhcaAssayCell evaluateRhcaSequenceCandidateAgainstSequences(
    const RhcaSequenceCapture& capture,
    const RhcaGenomeSnapshot& candidate,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<RhcaGenomeSnapshot>& replies
) {
    return evaluateSequenceCandidate(capture, candidate, generator, evaluator, replies, false);
}

RhcaAssayCell evaluateRhcaSequencePanel(
    const RhcaSequenceCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<StatePolicyWeights>& replies
) {
    auto candidate = restore(capture.champion);
    candidate.resetFitness();
    return evaluateRhcaSequenceCandidatePanel(capture, snapshot(candidate), generator, evaluator, replies);
}

std::optional<RhcaCarryoverCapture> RhcaAgent::captureCarryoverForResearch(
    const GameState& state
) const {
    const auto key = positionKey(state);
    if (!lastObserved_ || *lastObserved_ != key || !gameHistory_.contains(key)
        || Rules::result(state, evaluator_.board()) != GameResult::Ongoing) {
        throw std::invalid_argument("Carryover capture requires the observed ongoing state");
    }
    if (previousBestPolicyWeights_.empty() && previousBestOpponentPolicyWeights_.empty()) {
        return std::nullopt;
    }
    if (!config_.useStateConditionedPolicy || !config_.useWarmStart
        || config_.useMacroPolicyGenes
        || previousBestPolicyWeights_.size() != StatePolicyWeightCount
        || previousBestOpponentPolicyWeights_.size() != StatePolicyWeightCount
        || previousBestGenome_.size() != 1 || previousBestOpponentGenome_.size() != 1) {
        throw std::invalid_argument("Carryover capture requires complete policy memory");
    }
    return RhcaCarryoverCapture{
        state, evaluator_.board().duelLayout(),
        {previousBestGenome_, previousBestPolicyWeights_, 0.0, 0},
        {previousBestOpponentGenome_, previousBestOpponentPolicyWeights_, 0.0, 0},
        persistentOpponentPolicies_, gameHistory_, lastObserved_,
        std::make_shared<const RhcaConfig>(config_), modelIdentity(config_, &evaluator_),
        lastExecutionMemoryCapture_
    };
}

RhcaCarryoverResult evaluateRhcaCarryover(
    const RhcaCarryoverCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const RhcaCarryoverOptions& options
) {
    if (!capture.config) throw std::invalid_argument("Missing carryover configuration");
    const auto& config = *capture.config;
    const auto validWeights = [&](const std::vector<double>& weights) {
        return weights.size() == StatePolicyWeightCount
            && std::all_of(weights.begin(), weights.end(), [&](double x) {
                return std::isfinite(x) && std::abs(x) <= config.policyWeightLimit;
            });
    };
    if (!config.useStateConditionedPolicy || !config.useWarmStart
        || config.useMacroPolicyGenes || config.useAdaptiveHorizon
        || config.horizonPlies < 4 || config.horizonPlies > 32
        || !std::isfinite(config.policyWeightLimit) || config.policyWeightLimit <= 0
        || !validWeights(capture.rootMemory.weights)
        || !validWeights(capture.opponentMemory.weights)
        || capture.rootMemory.genes.size() != 1 || capture.opponentMemory.genes.size() != 1
        || !std::all_of(capture.persistentOpponentPolicies.begin(),
                        capture.persistentOpponentPolicies.end(), validWeights)
        || evaluator.board().duelLayout() != capture.layout
        || capture.evaluationIdentity != modelIdentity(config, &evaluator)
        || options.anchorCount == 0 || options.anchorCount > 16
        || (options.freshCount == 0 && options.comparisonPolicies.empty())
        || options.freshCount > 16 || options.comparisonPolicies.size() > 16
        || !std::all_of(options.comparisonPolicies.begin(), options.comparisonPolicies.end(),
                        [&](const auto& policy) {
                            return policy.genes.size() == 1 && validWeights(policy.weights);
                        })
        || options.replyCount == 0 || options.replyCount > 64
        || options.freshSeed == options.replySeed
        || !capture.lastObserved || *capture.lastObserved != positionKey(capture.state)
        || !capture.history.contains(positionKey(capture.state))
        || capture.history.at(positionKey(capture.state)) == 0
        || Rules::result(capture.state, evaluator.board()) != GameResult::Ongoing) {
        throw std::invalid_argument("Invalid or mismatched carryover panel");
    }
    const auto legal = generator.generate(capture.state);
    if (legal.empty()) throw std::invalid_argument("Carryover state has no legal move");
    std::mt19937_64 freshRandom(options.freshSeed), replyRandom(options.replySeed);
    std::vector<Genome> policies{restore(capture.rootMemory)}, replies;
    policies.front().resetFitness();
    for (const auto& comparison : options.comparisonPolicies) {
        policies.push_back(restore(comparison));
        policies.back().resetFitness();
    }
    for (std::size_t i = 0; i < options.freshCount; ++i) {
        policies.push_back(randomGenome(1, config, freshRandom));
    }
    for (std::size_t i = 0; i < options.replyCount; ++i) {
        replies.push_back(randomGenome(1, config, replyRandom));
    }
    RhcaCarryoverResult result;
    result.policies = snapshots(policies);
    result.replies = snapshots(replies);
    const StatePolicyGeometry geometry(evaluator.board());
    const auto anchors = std::min(options.anchorCount, legal.size());
    for (std::size_t index = 0; index < anchors; ++index) {
        RhcaCarryoverAnchor anchor;
        anchor.legalIndex = index * legal.size() / anchors;
        for (const auto& policy : policies) {
            Genome candidate = policy;
            candidate.genes.front() = encodeEvolutionaryMove(
                evaluator.board(), capture.state, legal, anchor.legalIndex,
                genePolicy(config)
            );
            candidate.resetFitness();
            RhcaAssayCell cell;
            cell.genome = snapshot(candidate);
            cell.firstMove = legal[anchor.legalIndex];
            const auto start = std::chrono::steady_clock::now();
            CoevolutionContext context{
                generator, evaluator, geometry, config, SearchBudget{1'000'000, {}},
                capture.history, capture.state.turn(), cell.stats, start,
                {}, {}, {}, {}, {}, {}
            };
            for (const auto& reply : replies) {
                std::vector<Move> path;
                const auto evaluated = evaluatePair(
                    capture.state, candidate, reply, context,
                    false, false, false, &path
                );
                ++cell.stats.coevolutionPairings;
                if (!evaluated.complete || !std::isfinite(evaluated.rootFitness)
                    || path.empty() || path.front() != cell.firstMove) {
                    throw std::runtime_error("Incomplete or mismatched carryover rollout");
                }
                candidate.addSample(evaluated.rootFitness);
                cell.replyScores.push_back(evaluated.rootFitness);
                cell.trajectories.push_back(std::move(path));
            }
            candidate.finishFitness(config.worstCaseWeight, config.cvarWeight, config.cvarFraction);
            cell.fitness = candidate.fitness;
            cell.stats.elapsed = std::chrono::steady_clock::now() - start;
            anchor.cells.push_back(std::move(cell));
        }
        result.anchors.push_back(std::move(anchor));
    }
    return result;
}

std::vector<RhcaSequenceBirth> replayRhcaSequenceBirths(const RhcaGenerationCapture& capture) {
    if (!capture.config) throw std::invalid_argument("Missing sequence generation configuration");
    const auto& config = *capture.config;
    const BoardTopology board(capture.layout);
    const MoveGenerator generator(board);
    std::istringstream identity(capture.evaluationIdentity);
    const auto model = readRhcaModel(identity);
    const Evaluator evaluator = model.phaseEvaluation
        ? Evaluator(board, generator, *model.phaseEvaluation)
        : Evaluator(board, generator, model.evaluation);
    validateSequenceConfig(config, generator, evaluator);
    validateSequenceHistory(capture.state, capture.history, board);
    if (config.rootSelectionOnly || config.resampleOffspring
        || config.rootActionEliteCount != 0 || config.useRootActionArchive
        || config.opponentArchiveSize != 0 || config.opponentArchiveSamples != 0
        || config.usePersistentOpponentArchive || config.persistentOpponentArchiveSize != 0
        || !capture.opponentArchive.empty() || config.useAdaptiveHorizon || config.useWarmStart
        || (config.usePolicyFallback && config.executePolicyFallback)
        || capture.generation == 0 || capture.generation > config.maximumGenerations
        || capture.horizon != config.horizonPlies || capture.legalMoves == 0
        || capture.legalMoves != generator.generate(capture.state).size()
        || capture.searchIdentity != modelIdentity(config)
        || capture.searchIdentity != modelIdentity(model.search)
        || capture.evaluationIdentity != modelIdentity(config, &evaluator)) {
        throw std::invalid_argument("Unsupported or mismatched sequence generation capture");
    }
    const auto validPopulation = [&](const auto& population, std::size_t count, bool evaluated) {
        return population.size() == config.populationSize
            && std::all_of(population.begin(), population.end(), [&](const auto& genome) {
                return validSequenceGenome(genome, count)
                    && (evaluated
                        ? genome.samples > 0 && genome.fitness != std::numeric_limits<double>::lowest()
                        : genome.samples == 0 && genome.fitness == std::numeric_limits<double>::lowest());
            })
            && (!evaluated || std::is_sorted(population.begin(), population.end(),
                                            [](const auto& a, const auto& b) { return a.fitness > b.fitness; }));
    };
    const auto rootCount = (config.horizonPlies + 1) / 2;
    const auto rivalCount = config.horizonPlies / 2;
    if (!validPopulation(capture.parents, rootCount, true)
        || !validPopulation(capture.opponentParents, rivalCount, true)
        || !validPopulation(capture.children, rootCount, false)
        || !validPopulation(capture.opponentChildren, rivalCount, false)
        || capture.contextIdentity.empty() || capture.contextIdentity != captureIdentity(capture)) {
        throw std::invalid_argument("Malformed or altered sequence generation capture");
    }
    auto random = capture.randomBefore;
    SearchStats stats;
    const auto opponents = nextGeneration(restoreAll(capture.opponentParents), config, random, stats);
    std::vector<RhcaSequenceBirth> births;
    births.reserve(config.populationSize - config.eliteCount - config.randomImmigrants);
    const auto roots = nextGeneration(restoreAll(capture.parents), config, random, stats,
                                     capture.legalMoves, nullptr, &births);
    if (random != capture.randomAfter || snapshots(opponents) != capture.opponentChildren
        || snapshots(roots) != capture.children) {
        throw std::invalid_argument("Sequence breeding replay does not match the capture");
    }
    return births;
}

bool verifyRhcaGenerationCapture(const RhcaGenerationCapture& capture) {
    if (!capture.config) return false;
    const auto& config = *capture.config;
    if (capture.searchIdentity != modelIdentity(config)
        || capture.contextIdentity.empty()
        || capture.contextIdentity != captureIdentity(capture)) return false;
    const auto valid = [](const auto& population) {
        return std::all_of(population.begin(), population.end(), [](const auto& genome) {
            return genome.genes.size() == 1 && genome.weights.size() == StatePolicyWeightCount
                && std::isfinite(genome.fitness)
                && std::all_of(genome.weights.begin(), genome.weights.end(),
                               [](double weight) { return std::isfinite(weight); });
        });
    };
    if (!config.useStateConditionedPolicy || config.useMacroPolicyGenes
        || config.useBehavioralPolicyMutation || config.resampleOffspring
        || config.populationSize == 0 || config.eliteCount == 0
        || config.eliteCount >= config.populationSize
        || config.randomImmigrants >= config.populationSize - config.eliteCount
        || capture.generation == 0 || capture.generation > config.maximumGenerations
        || capture.horizon != config.horizonPlies || capture.legalMoves == 0
        || capture.parents.size() != config.populationSize
        || capture.opponentParents.size() != config.populationSize
        || capture.children.size() != config.populationSize
        || capture.opponentChildren.size() != config.populationSize
        || !valid(capture.parents) || !valid(capture.opponentParents)
        || !valid(capture.children) || !valid(capture.opponentChildren)) {
        return false;
    }
    auto random = capture.randomBefore;
    SearchStats stats;
    const auto opponents = nextGeneration(
        restoreAll(capture.opponentParents), config, random, stats
    );
    const auto roots = nextGeneration(
        restoreAll(capture.parents), config, random, stats, capture.legalMoves
    );
    return random == capture.randomAfter
        && snapshots(roots) == capture.children
        && snapshots(opponents) == capture.opponentChildren;
}

double rhcaDiagnosticFitness(const std::vector<double>& scores, const RhcaConfig& config) {
    if (scores.empty() || !std::all_of(scores.begin(), scores.end(),
                                     [](double value) { return std::isfinite(value); })
        || !std::isfinite(config.worstCaseWeight) || !std::isfinite(config.cvarWeight)
        || !std::isfinite(config.cvarFraction) || config.worstCaseWeight < 0
        || config.cvarWeight < 0 || config.worstCaseWeight + config.cvarWeight > 1
        || config.cvarFraction <= 0 || config.cvarFraction > 1) {
        throw std::invalid_argument("Invalid diagnostic fitness samples or risk weights");
    }
    Genome genome;
    for (const double score : scores) genome.addSample(score);
    genome.finishFitness(config.worstCaseWeight, config.cvarWeight, config.cvarFraction);
    if (!std::isfinite(genome.fitness)) {
        throw std::invalid_argument("Diagnostic fitness overflow");
    }
    return genome.fitness;
}

RhcaAssayResult evaluateRhcaComponentAssay(
    const RhcaGenerationCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const RhcaAssayOptions& options
) {
    if (!verifyRhcaGenerationCapture(capture)
        || capture.config->rootSelectionOnly
        || capture.config->rootActionMutationRate != -1.0
        || evaluator.board().duelLayout() != capture.layout
        || capture.evaluationIdentity != modelIdentity(*capture.config, &evaluator)
        || options.replyCount == 0 || options.replyCount > 64
        || options.cellBudget.timeLimit.count() != 0
        || options.cellBudget.maxEvaluations == 0
        || options.freshSeed == options.replySeed) {
        throw std::invalid_argument("Invalid, unsupported or mismatched component assay");
    }
    const auto& config = *capture.config;
    const auto& state = capture.state;
    const auto legal = generator.generate(state);
    if (legal.size() != capture.legalMoves || legal.empty()
        || Rules::result(state, evaluator.board()) != GameResult::Ongoing
        || !capture.history.contains(positionKey(state))) {
        throw std::invalid_argument("Captured root state is inconsistent");
    }
    std::mt19937_64 freshRandom(options.freshSeed), replyRandom(options.replySeed);
    const StatePolicyGeometry geometry(evaluator.board());
    RhcaAssayResult result;
    std::vector<Genome> replies;
    for (std::size_t index = 0; index < options.replyCount; ++index) {
        replies.push_back(randomGenome(1, config, replyRandom));
    }
    result.replies = snapshots(replies);
    const std::size_t immigrantStart = config.populationSize - config.randomImmigrants;
    for (std::size_t slot = 0; slot < capture.children.size(); ++slot) {
        const Genome inherited = restore(capture.children[slot]);
        const bool ordinary = slot >= config.eliteCount && slot < immigrantStart;
        // This stream is separate from both the real search and held-out replies.
        const Genome fresh = ordinary ? randomGenome(1, config, freshRandom) : inherited;
        RhcaAssaySlot row;
        row.slot = slot;
        row.ordinary = ordinary;
        for (std::size_t cell = 0; cell < row.cells.size(); ++cell) {
            Genome candidate = inherited;
            if (ordinary && (cell & 1)) candidate.genes = fresh.genes;
            if (ordinary && (cell & 2)) candidate.policyWeights = fresh.policyWeights;
            candidate.resetFitness();
            auto& output = row.cells[cell];
            output.genome = snapshot(candidate);
            const auto start = std::chrono::steady_clock::now();
            CoevolutionContext context{
                generator, evaluator, geometry, config, options.cellBudget,
                capture.history, state.turn(), output.stats, start, {}, {}, {}, {}, {}, {}
            };
            output.firstMove = legal[context.decode(state, legal, candidate.genes.front())];
            for (const auto& reply : replies) {
                std::vector<Move> trajectory;
                const PairResult evaluated = evaluatePair(
                    state, candidate, reply, context, false, false, false, &trajectory
                );
                ++output.stats.coevolutionPairings;
                if (!evaluated.complete || !std::isfinite(evaluated.rootFitness)) {
                    throw std::runtime_error("Incomplete component panel; no comparisons are valid");
                }
                if (trajectory.empty() || trajectory.front() != output.firstMove) {
                    throw std::logic_error("Assay first-action identity failed");
                }
                candidate.addSample(evaluated.rootFitness);
                output.replyScores.push_back(evaluated.rootFitness);
                output.trajectories.push_back(std::move(trajectory));
            }
            candidate.finishFitness(config.worstCaseWeight, config.cvarWeight, config.cvarFraction);
            output.fitness = candidate.fitness;
            output.stats.elapsed = std::chrono::steady_clock::now() - start;
        }
        if (row.cells[0].firstMove != row.cells[2].firstMove
            || row.cells[1].firstMove != row.cells[3].firstMove) {
            throw std::logic_error("Continuation replacement changed the first action");
        }
        result.slots.push_back(std::move(row));
    }
    // Ranks are descriptive held-out ranks, not the production diverse-elite rule.
    for (std::size_t cell = 0; cell < 4; ++cell) {
        std::vector<std::size_t> order(result.slots.size());
        std::iota(order.begin(), order.end(), std::size_t{});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return result.slots[a].cells[cell].fitness > result.slots[b].cells[cell].fitness;
        });
        for (std::size_t rank = 0; rank < order.size(); ++rank) {
            result.slots[order[rank]].cells[cell].heldoutRank = rank + 1;
        }
    }
    // Audit an unused opponent gene with a separate empty cache and no RNG draws.
    Genome alteredReply = replies.front();
    alteredReply.genes.front() ^= std::numeric_limits<std::uint64_t>::max();
    SearchStats auditStats;
    const auto auditStart = std::chrono::steady_clock::now();
    CoevolutionContext auditContext{
        generator, evaluator, geometry, config, options.cellBudget,
        capture.history, state.turn(), auditStats, auditStart, {}, {}, {}, {}, {}, {}
    };
    std::vector<Move> auditPath;
    const auto audit = evaluatePair(
        state, restore(result.slots.front().cells[0].genome), alteredReply,
        auditContext, false, false, false, &auditPath
    );
    const auto& original = result.slots.front().cells[0];
    if (!audit.complete || audit.rootFitness != original.replyScores.front()
        || auditPath != original.trajectories.front()) {
        throw std::logic_error("Unused opponent gene changed the diagnostic rollout");
    }
    result.unusedOpponentGeneVerified = true;
    return result;
}

} // namespace diamond_star
