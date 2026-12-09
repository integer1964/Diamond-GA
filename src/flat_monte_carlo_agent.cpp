#include "diamond_star/flat_monte_carlo_agent.hpp"

#include "diamond_star/rules.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace diamond_star {
namespace {

constexpr std::size_t ProfileCount = 3;
using GoalDistances = std::array<
    std::array<int, BoardTopology::CellCount>, 2
>;

enum class RolloutProfile : std::size_t {
    Race,
    GoalFirst,
    Structure,
};

struct PolicyWeights {
    double progress{};
    double goalEntry{};
    double goalExit{};
    double homeExit{};
    double jumpLength{};
    double destinationSupport{};
};

struct RootCandidate {
    Move move;
    PositionKey key;
    double orderingScore{};
    std::array<double, ProfileCount> sums{};
    std::array<std::size_t, ProfileCount> counts{};
};

struct ScoredMove {
    Move move;
    double score{};
};

struct RolloutResult {
    double value{};
    std::size_t plies{};
};

struct RolloutContext {
    const MoveGenerator& generator;
    const Evaluator& evaluator;
    const FlatMonteCarloConfig& config;
    const SearchBudget& budget;
    const GoalDistances& goalDistances;
    Player rootPlayer;
    SearchStats& stats;
    std::chrono::steady_clock::time_point start;

    bool timeReached() {
        if (budget.timeLimit.count() != 0
            && std::chrono::steady_clock::now() - start >= budget.timeLimit) {
            stats.budgetExhausted = true;
            return true;
        }
        return false;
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
};

std::size_t playerIndex(Player player) {
    return player == Player::Red ? 0U : 1U;
}

GoalDistances makeGoalDistances(const BoardTopology& board) {
    GoalDistances distances{};
    for (const Player player : {Player::Red, Player::Green}) {
        const Bitboard goal = board.goal(player);
        for (std::size_t fromIndex = 0;
             fromIndex < BoardTopology::CellCount; ++fromIndex) {
            int best = std::numeric_limits<int>::max();
            const Cell from = static_cast<Cell>(fromIndex);
            for (std::size_t toIndex = 0;
                 toIndex < BoardTopology::CellCount; ++toIndex) {
                const Cell to = static_cast<Cell>(toIndex);
                if (contains(goal, to)) {
                    best = std::min(best, board.distance(from, to));
                }
            }
            distances[playerIndex(player)][fromIndex] = best;
        }
    }
    return distances;
}

PolicyWeights weightsFor(RolloutProfile profile) {
    switch (profile) {
    case RolloutProfile::Race:
        return {34.0, 80.0, -150.0, 18.0, 3.0, 1.0};
    case RolloutProfile::GoalFirst:
        return {20.0, 180.0, -260.0, 12.0, 1.5, 0.5};
    case RolloutProfile::Structure:
        return {19.0, 90.0, -180.0, 22.0, 2.0, 7.0};
    }
    throw std::logic_error("Unknown rollout profile");
}

double policyScore(
    const GameState& state,
    const Move& move,
    const Evaluator& evaluator,
    const GoalDistances& distances,
    const PolicyWeights& weights
) {
    const BoardTopology& board = evaluator.board();
    const Player mover = state.turn();
    const Bitboard goal = board.goal(mover);
    const Bitboard home = board.home(mover);
    const std::size_t index = playerIndex(mover);
    const int progress = distances[index][move.from]
        - distances[index][move.to];

    int support = 0;
    for (const Cell neighbor : board.neighbors(move.to)) {
        if (state.isOccupied(neighbor) && neighbor != move.from) {
            ++support;
        }
    }

    double score = weights.progress * static_cast<double>(progress)
        + weights.destinationSupport * static_cast<double>(support);
    if (!contains(goal, move.from) && contains(goal, move.to)) {
        score += weights.goalEntry;
    }
    if (contains(goal, move.from) && !contains(goal, move.to)) {
        score += weights.goalExit;
    }
    if (contains(home, move.from) && !contains(home, move.to)) {
        score += weights.homeExit;
    }
    if (move.type == MoveType::Jump) {
        score += weights.jumpLength * static_cast<double>(move.path.size());
    }
    return score;
}

Move selectPolicyMove(
    const GameState& state,
    const std::vector<Move>& moves,
    RolloutProfile profile,
    const Evaluator& evaluator,
    const GoalDistances& distances,
    double explorationProbability,
    std::mt19937_64& random
) {
    const PolicyWeights weights = weightsFor(profile);
    std::vector<ScoredMove> scored;
    scored.reserve(moves.size());
    for (const Move& move : moves) {
        scored.push_back({
            move,
            policyScore(state, move, evaluator, distances, weights),
        });
    }
    std::stable_sort(
        scored.begin(), scored.end(),
        [](const ScoredMove& left, const ScoredMove& right) {
            return left.score > right.score;
        }
    );

    const std::size_t breadth = std::min<std::size_t>(4, scored.size());
    std::bernoulli_distribution explore(explorationProbability);
    if (breadth > 1 && explore(random)) {
        std::uniform_int_distribution<std::size_t> pick(0, breadth - 1);
        return scored[pick(random)].move;
    }

    std::vector<double> rankWeights;
    rankWeights.reserve(breadth);
    for (std::size_t rank = 0; rank < breadth; ++rank) {
        rankWeights.push_back(std::pow(0.28, static_cast<double>(rank)));
    }
    std::discrete_distribution<std::size_t> pick(
        rankWeights.begin(), rankWeights.end()
    );
    return scored[pick(random)].move;
}

std::uint64_t mixSeed(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

RolloutResult rollout(
    GameState state,
    RolloutProfile opponentProfile,
    std::uint64_t seed,
    RolloutContext& context
) {
    std::mt19937_64 random(seed);
    std::unordered_set<PositionKey, PositionKeyHash> path;
    path.insert(positionKey(state));
    bool repeated = false;
    std::size_t plies = 0;

    for (; plies < context.config.rolloutDepth; ++plies) {
        if (Rules::result(state, context.evaluator.board())
            != GameResult::Ongoing) {
            break;
        }
        const std::vector<Move> moves = context.generator.generate(state);
        context.stats.generatedNodes += moves.size();
        if (moves.empty()) {
            break;
        }

        const RolloutProfile profile = state.turn() == context.rootPlayer
            ? RolloutProfile::Race
            : opponentProfile;
        const Move selected = selectPolicyMove(
            state,
            moves,
            profile,
            context.evaluator,
            context.goalDistances,
            context.config.rolloutExplorationProbability,
            random
        );
        Rules::apply(state, selected);
        const PositionKey key = positionKey(state);
        if (context.config.usePathRepetitionValue && path.contains(key)) {
            repeated = true;
            ++context.stats.repetitionHits;
            ++plies;
            break;
        }
        path.insert(key);
    }

    ++context.stats.evaluatedStates;
    ++context.stats.rolloutSimulations;
    context.stats.rolloutPlies += plies;
    context.stats.maximumDepthReached = std::max(
        context.stats.maximumDepthReached, plies + 1
    );
    return {
        repeated
            ? context.config.repetitionValue
            : context.evaluator.evaluate(state, context.rootPlayer),
        plies,
    };
}

double robustScore(
    const RootCandidate& candidate,
    const FlatMonteCarloConfig& config
) {
    double total = 0.0;
    std::size_t totalCount = 0;
    double worst = std::numeric_limits<double>::infinity();
    std::size_t representedProfiles = 0;
    for (std::size_t profile = 0; profile < ProfileCount; ++profile) {
        if (candidate.counts[profile] == 0) {
            continue;
        }
        const double mean = candidate.sums[profile]
            / static_cast<double>(candidate.counts[profile]);
        total += candidate.sums[profile];
        totalCount += candidate.counts[profile];
        worst = std::min(worst, mean);
        ++representedProfiles;
    }
    if (totalCount == 0) {
        return candidate.orderingScore;
    }

    const double mean = total / static_cast<double>(totalCount);
    const double coverage = static_cast<double>(representedProfiles)
        / static_cast<double>(ProfileCount);
    const double sampled = (1.0 - config.worstProfileWeight) * mean
        + config.worstProfileWeight * worst;
    return coverage * sampled + (1.0 - coverage) * candidate.orderingScore;
}

bool winsFor(GameResult result, Player player) {
    return (result == GameResult::RedWin && player == Player::Red)
        || (result == GameResult::GreenWin && player == Player::Green);
}

double normalizedValue(double value, const FlatMonteCarloConfig& config) {
    return std::tanh(value / config.rolloutUtilityScale);
}

std::optional<RolloutResult> adaptiveRollout(
    GameState state,
    RolloutProfile opponentProfile,
    std::uint64_t seed,
    RolloutContext& context,
    FlatMonteCarloAdaptiveSearch& trace
) {
    std::mt19937_64 random(seed);
    std::unordered_set<PositionKey, PositionKeyHash> path;
    path.insert(positionKey(state));
    bool repeated = false;
    std::size_t plies = 0;
    const auto recordPlies = [&] {
        context.stats.rolloutPlies += plies;
        context.stats.maximumDepthReached = std::max(
            context.stats.maximumDepthReached, plies + 1
        );
    };
    const auto interrupt = [&]() -> std::optional<RolloutResult> {
        recordPlies();
        ++trace.interruptedRollouts;
        return std::nullopt;
    };

    while (plies < context.config.rolloutDepth) {
        if (context.budgetReached()) return interrupt();
        if (Rules::result(state, context.evaluator.board())
            != GameResult::Ongoing) break;
        const auto moves = context.generator.generate(state);
        context.stats.generatedNodes += moves.size();
        if (context.budgetReached()) return interrupt();
        if (moves.empty()) break;

        // A classic move can add at most one goal occupant; a terminal swap
        // requires nine arrivals. Ongoing states with any other occupancy
        // cannot win in one, so avoid an all-moves scan on ordinary plies.
        std::optional<Move> selected;
        const Player mover = state.turn();
        if (context.evaluator.goalOccupancy(state, mover) == 9) {
            for (const auto& move : moves) {
                if (context.budgetReached()) return interrupt();
                const auto undo = Rules::apply(state, move);
                const auto result = Rules::result(state, context.evaluator.board());
                Rules::undo(state, undo);
                ++trace.immediateWinChecks;
                if (winsFor(result, mover)) {
                    selected = move;
                    ++trace.immediateWinOverrides;
                    break;
                }
            }
        }
        if (!selected) {
            selected = selectPolicyMove(
                state, moves,
                mover == context.rootPlayer ? RolloutProfile::Race : opponentProfile,
                context.evaluator, context.goalDistances,
                context.config.rolloutExplorationProbability, random
            );
        }
        if (context.budgetReached()) return interrupt();
        Rules::apply(state, *selected);
        ++plies;
        if (Rules::result(state, context.evaluator.board())
            != GameResult::Ongoing) break;
        const auto key = positionKey(state);
        if (context.config.usePathRepetitionValue && path.contains(key)) {
            repeated = true;
            ++context.stats.repetitionHits;
            break;
        }
        path.insert(key);
    }

    if (context.budgetReached()) return interrupt();
    // Each completed sample costs one budget unit, including terminal/repetition
    // samples. There is at most one actual leaf evaluator call per unit.
    ++context.stats.evaluatedStates;
    ++context.stats.rolloutSimulations;
    const auto result = Rules::result(state, context.evaluator.board());
    double value;
    if (result != GameResult::Ongoing) {
        value = winsFor(result, context.rootPlayer) ? 1.0 : -1.0;
    } else {
        value = normalizedValue(
            repeated ? context.config.repetitionValue
                     : context.evaluator.evaluate(state, context.rootPlayer),
            context.config
        );
    }
    // A single generator/evaluator call is non-preemptible. Discard a sample
    // finishing after the deadline, but keep its evaluation charged.
    if (context.timeReached()) return interrupt();
    recordPlies();
    return RolloutResult{value, plies};
}

Move chooseAdaptiveMove(
    const GameState& state,
    std::vector<RootCandidate>& candidates,
    RolloutContext& context,
    const std::unordered_map<PositionKey, std::size_t, PositionKeyHash>& history,
    std::mt19937_64& random,
    FlatMonteCarloAdaptiveSearch& trace
) {
    const auto& config = context.config;
    auto& stats = context.stats;
    std::vector<std::size_t> active;
    std::vector<double> adjustments;
    const double jitterWidth = normalizedValue(config.rootScoreJitter, config);
    std::uniform_real_distribution<double> jitter(-jitterWidth, jitterWidth);
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        active.push_back(index);
        double adjustment = jitter(random);
        const auto historical = history.find(candidates[index].key);
        if (config.useGameHistoryPenalty && historical != history.end()) {
            adjustment -= normalizedValue(config.gameHistoryPenalty, config)
                * static_cast<double>(historical->second);
            ++stats.repetitionHits;
        }
        adjustments.push_back(adjustment);
    }
    const auto score = [&](std::size_t index) {
        const auto& candidate = candidates[index];
        return (candidate.counts[0] == 0
                ? normalizedValue(candidate.orderingScore, config)
                : robustScore(candidate, config)) + adjustments[index];
    };
    const auto remaining = [&] {
        const auto rollouts = config.maximumRollouts - stats.rolloutSimulations;
        if (context.budget.maxEvaluations == 0) return rollouts;
        return std::min(rollouts, context.budget.maxEvaluations - stats.evaluatedStates);
    };
    const auto sweepFits = [&] {
        if (context.budgetReached()) return false;
        // Division avoids overflow when callers specify very large limits.
        if (remaining() / ProfileCount >= active.size()) return true;
        if (context.budget.maxEvaluations != 0
            && (context.budget.maxEvaluations - stats.evaluatedStates)
                / ProfileCount < active.size()) {
            stats.budgetExhausted = true;
        }
        return false;
    };

    std::size_t committedRollouts = 0;
    bool stop = false;
    while (!stop && sweepFits()) {
        std::size_t stages = 0;
        for (auto count = active.size(); count > 1; count = count / 2 + count % 2) {
            ++stages;
        }
        stages = std::max<std::size_t>(1, stages);
        // Time-budget sequential halving: share the remaining wall time across
        // remaining stages, advancing only at balanced sweep boundaries. This
        // prevents maximumRollouts from dictating an unaffordable first stage.
        auto stageDeadline = std::chrono::steady_clock::time_point::max();
        if (context.budget.timeLimit.count() != 0) {
            const auto now = std::chrono::steady_clock::now();
            const auto left = context.start + context.budget.timeLimit - now;
            stageDeadline = now + left
                / static_cast<std::chrono::steady_clock::duration::rep>(stages);
        }
        // Repartition the remaining budget among remaining halving stages.
        // Every stage gives each active root an equal number of full batches.
        const auto sweeps = std::max<std::size_t>(
            1, remaining() / ProfileCount / active.size() / stages
        );
        for (std::size_t sweep = 0; sweep < sweeps; ++sweep) {
            if (!sweepFits()) { stop = true; break; }
            std::array<std::uint64_t, ProfileCount> seeds{};
            for (std::size_t profile = 0; profile < ProfileCount; ++profile) {
                seeds[profile] = mixSeed(
                    random() ^ (trace.completedSweeps * 0xD1B54A32D192ED03ULL)
                        ^ (profile * 0x94D049BB133111EBULL)
                );
            }
            std::vector<std::array<double, ProfileCount>> pending(active.size());
            for (std::size_t root = 0; root < active.size() && !stop; ++root) {
                for (std::size_t profile = 0; profile < ProfileCount; ++profile) {
                    if (context.budgetReached()) { stop = true; break; }
                    auto rolloutState = state;
                    Rules::apply(rolloutState, candidates[active[root]].move);
                    const auto result = adaptiveRollout(
                        rolloutState, static_cast<RolloutProfile>(profile),
                        seeds[profile], context, trace
                    );
                    if (!result) { stop = true; break; }
                    pending[root][profile] = result->value;
                }
            }
            if (stop || context.timeReached()) { stop = true; break; }
            // Commit the WHOLE sweep: neither partial profile coverage nor
            // candidate order at a time cutoff can alter the retained means.
            for (std::size_t root = 0; root < active.size(); ++root) {
                auto& candidate = candidates[active[root]];
                for (std::size_t profile = 0; profile < ProfileCount; ++profile) {
                    candidate.sums[profile] += pending[root][profile];
                    ++candidate.counts[profile];
                }
            }
            committedRollouts += active.size() * ProfileCount;
            ++trace.completedSweeps;
            if (context.budget.timeLimit.count() != 0
                && std::chrono::steady_clock::now() >= stageDeadline) break;
        }
        if (stop || active.size() == 1) break;
        std::stable_sort(active.begin(), active.end(), [&](auto left, auto right) {
            if (score(left) != score(right)) return score(left) > score(right);
            return left < right;
        });
        active.resize(active.size() / 2 + active.size() % 2);
        ++trace.halvingRounds;
        if (active.size() == 1) break;
    }

    context.timeReached(); // The last balanced sweep may end on the deadline.
    stats.usedPolicyFallback = trace.completedSweeps == 0;
    trace.discardedRollouts = stats.rolloutSimulations - committedRollouts;
    std::vector<bool> retained(candidates.size(), false);
    double bestScore = -std::numeric_limits<double>::infinity();
    std::vector<std::size_t> best;
    for (const auto index : active) {
        retained[index] = true;
        const double value = score(index);
        if (best.empty() || value > bestScore) {
            bestScore = value;
            best.assign(1, index);
        } else if (std::abs(value - bestScore) < 1e-9) {
            best.push_back(index);
        }
    }
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        const auto& candidate = candidates[index];
        std::array<double, ProfileCount> means{};
        for (std::size_t profile = 0; profile < ProfileCount; ++profile) {
            if (candidate.counts[profile] != 0) {
                means[profile] = candidate.sums[profile]
                    / static_cast<double>(candidate.counts[profile]);
            }
        }
        trace.roots.push_back({
            candidate.move, means, candidate.counts[0], score(index), retained[index]
        });
    }
    std::uniform_int_distribution<std::size_t> pick(0, best.size() - 1);
    return candidates[best[pick(random)]].move;
}

} // namespace

FlatMonteCarloAgent::FlatMonteCarloAgent(
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    FlatMonteCarloConfig config
)
    : generator_(generator), evaluator_(evaluator), config_(config) {
    if (config_.rolloutDepth == 0
        || (!config_.useAdaptiveSampling && config_.rootCandidateLimit == 0)
        || config_.maximumRollouts == 0) {
        throw std::invalid_argument(
            "Flat Monte Carlo depth, candidate limit, and rollout limit must "
            "be positive"
        );
    }
    if (config_.useAdaptiveSampling
        && (!std::isfinite(config_.rolloutUtilityScale)
            || config_.rolloutUtilityScale <= 0.0)) {
        throw std::invalid_argument(
            "Adaptive Flat Monte Carlo utility scale must be finite and positive"
        );
    }
    if (!std::isfinite(config_.worstProfileWeight)
        || config_.worstProfileWeight < 0.0
        || config_.worstProfileWeight > 1.0) {
        throw std::invalid_argument(
            "Flat Monte Carlo worst-profile weight must be in [0, 1]"
        );
    }
    if (!std::isfinite(config_.rolloutExplorationProbability)
        || config_.rolloutExplorationProbability < 0.0
        || config_.rolloutExplorationProbability > 1.0) {
        throw std::invalid_argument(
            "Flat Monte Carlo exploration probability must be in [0, 1]"
        );
    }
    if (!std::isfinite(config_.repetitionValue)) {
        throw std::invalid_argument(
            "Flat Monte Carlo repetition value must be finite"
        );
    }
    if (!std::isfinite(config_.gameHistoryPenalty)
        || config_.gameHistoryPenalty < 0.0
        || !std::isfinite(config_.rootScoreJitter)
        || config_.rootScoreJitter < 0.0) {
        throw std::invalid_argument(
            "Flat Monte Carlo penalties and jitter must be finite and "
            "nonnegative"
        );
    }
}

std::string FlatMonteCarloAgent::name() const {
    std::ostringstream output;
    output << "flatmc-d" << config_.rolloutDepth
           << "-k" << config_.rootCandidateLimit
           << "-n" << config_.maximumRollouts
           << "-w" << config_.worstProfileWeight;
    if (config_.usePathRepetitionValue) {
        output << "-draw";
    }
    if (config_.useGameHistoryPenalty) {
        output << "-gh";
    }
    output << "-j" << config_.rootScoreJitter;
    if (config_.useAdaptiveSampling) {
        output << "-adaptive-sh3-scale" << config_.rolloutUtilityScale
               << "-gh-tanh" << config_.gameHistoryPenalty
               << "-rep-tanh" << config_.repetitionValue << "-j-tanh";
    }
    return output.str();
}

void FlatMonteCarloAgent::reset() {
    gameHistory_.clear();
    lastObserved_.reset();
    lastAdaptiveSearch_ = {};
}

void FlatMonteCarloAgent::observe(const GameState& state) {
    const PositionKey key = positionKey(state);
    if (lastObserved_ && *lastObserved_ == key) {
        return;
    }
    ++gameHistory_[key];
    lastObserved_ = key;
}

Move FlatMonteCarloAgent::chooseMove(
    const GameState& state,
    const SearchBudget& budget,
    std::mt19937_64& random,
    SearchStats& stats
) {
    stats = {};
    lastAdaptiveSearch_ = {};
    const auto start = std::chrono::steady_clock::now();
    observe(state);
    const std::vector<Move> legalMoves = generator_.generate(state);
    stats.generatedNodes += legalMoves.size();
    if (legalMoves.empty()) {
        throw std::runtime_error("FlatMonteCarloAgent has no legal move");
    }

    const GoalDistances distances = makeGoalDistances(evaluator_.board());
    const PolicyWeights rootOrdering = weightsFor(RolloutProfile::Race);
    std::vector<RootCandidate> candidates;
    candidates.reserve(legalMoves.size());
    GameState working = state;
    for (const Move& move : legalMoves) {
        const Undo undo = Rules::apply(working, move);
        const PositionKey key = positionKey(working);
        const GameResult result = Rules::result(working, evaluator_.board());
        Rules::undo(working, undo);
        if ((result == GameResult::RedWin && state.turn() == Player::Red)
            || (result == GameResult::GreenWin
                && state.turn() == Player::Green)) {
            stats.elapsed = std::chrono::steady_clock::now() - start;
            return move;
        }
        candidates.push_back({
            move,
            key,
            policyScore(
                state, move, evaluator_, distances, rootOrdering
            ),
            {},
            {},
        });
    }
    std::stable_sort(
        candidates.begin(), candidates.end(),
        [](const RootCandidate& left, const RootCandidate& right) {
            return left.orderingScore > right.orderingScore;
        }
    );
    if (config_.rootCandidateLimit != 0
        && candidates.size() > config_.rootCandidateLimit) {
        candidates.resize(config_.rootCandidateLimit);
    }

    RolloutContext context{
        generator_, evaluator_, config_, budget, distances, state.turn(),
        stats, start
    };
    if (config_.useAdaptiveSampling) {
        const Move selected = chooseAdaptiveMove(
            state, candidates, context, gameHistory_, random, lastAdaptiveSearch_
        );
        stats.elapsed = std::chrono::steady_clock::now() - start;
        return selected;
    }
    std::uint64_t round = 0;
    bool stop = false;
    while (!stop && stats.rolloutSimulations < config_.maximumRollouts) {
        bool completedAny = false;
        for (std::size_t profileIndex = 0;
             profileIndex < ProfileCount && !stop; ++profileIndex) {
            const auto profile = static_cast<RolloutProfile>(profileIndex);
            const std::uint64_t commonSeed = mixSeed(
                random() ^ (round * 0xD1B54A32D192ED03ULL)
                    ^ (profileIndex * 0x94D049BB133111EBULL)
            );
            for (std::size_t candidateIndex = 0;
                 candidateIndex < candidates.size(); ++candidateIndex) {
                if (context.budgetReached()) {
                    stop = true;
                    break;
                }
                if (stats.rolloutSimulations >= config_.maximumRollouts) {
                    stop = true;
                    break;
                }
                GameState rolloutState = state;
                Rules::apply(rolloutState, candidates[candidateIndex].move);
                const RolloutResult result = rollout(
                    rolloutState,
                    profile,
                    commonSeed,
                    context
                );
                candidates[candidateIndex].sums[profileIndex] += result.value;
                ++candidates[candidateIndex].counts[profileIndex];
                completedAny = true;
            }
        }
        ++round;
        if (!completedAny) {
            break;
        }
    }

    double bestScore = -std::numeric_limits<double>::infinity();
    std::vector<std::size_t> bestIndices;
    std::uniform_real_distribution<double> jitter(
        -config_.rootScoreJitter, config_.rootScoreJitter
    );
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        double score = robustScore(candidates[index], config_);
        const auto historical = gameHistory_.find(candidates[index].key);
        if (config_.useGameHistoryPenalty
            && historical != gameHistory_.end()) {
            score -= config_.gameHistoryPenalty
                * static_cast<double>(historical->second);
            ++stats.repetitionHits;
        }
        score += jitter(random);
        if (bestIndices.empty() || score > bestScore) {
            bestScore = score;
            bestIndices.assign(1, index);
        } else if (std::abs(score - bestScore) < 1e-9) {
            bestIndices.push_back(index);
        }
    }

    std::uniform_int_distribution<std::size_t> pick(
        0, bestIndices.size() - 1
    );
    const Move selected = candidates[bestIndices[pick(random)]].move;
    stats.elapsed = std::chrono::steady_clock::now() - start;
    return selected;
}

const FlatMonteCarloConfig& FlatMonteCarloAgent::config() const {
    return config_;
}

const FlatMonteCarloAdaptiveSearch& FlatMonteCarloAgent::lastAdaptiveSearch() const {
    return lastAdaptiveSearch_;
}

} // namespace diamond_star
