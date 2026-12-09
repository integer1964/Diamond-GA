#include "diamond_star/strategic_rhca_agent.hpp"
#include "diamond_star/rules.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace diamond_star {
namespace {

constexpr double Win = 1'000'000.0;
constexpr std::size_t Ranks = 3;
constexpr std::size_t RacePolicyCount = 3;
constexpr std::size_t CacheLimit = 4096;
using Clock = std::chrono::steady_clock;
using History = std::unordered_map<PositionKey, std::size_t, PositionKeyHash>;

struct RacePolicyWeights {
    double progress, goalEntry, goalExit, homeExit, jumpLength, destinationSupport;
};

// Exact FlatMC weightsFor/policyScore arithmetic: Race, GoalFirst, Structure.
constexpr std::array<RacePolicyWeights, RacePolicyCount> RaceWeights{{
    {34.0, 80.0, -150.0, 18.0, 3.0, 1.0},
    {20.0, 180.0, -260.0, 12.0, 1.5, 0.5},
    {19.0, 90.0, -180.0, 22.0, 2.0, 7.0},
}};

std::vector<std::array<double, RacePolicyCount>> racePolicyScores(
    const BoardTopology& board, const StatePolicyGeometry& geometry,
    const GameState& state, const std::vector<Move>& moves) {
    const auto mover = state.turn();
    const auto goal = board.goal(mover), home = board.home(mover);
    const auto& distances = geometry.goalDistances[mover == Player::Red ? 0 : 1];
    std::vector<std::array<double, RacePolicyCount>> scores(moves.size());
    for (std::size_t i = 0; i < moves.size(); ++i) {
        const auto& move = moves[i];
        const int progress = distances[move.from] - distances[move.to];
        int support = 0;
        for (const auto neighbor : board.neighbors(move.to)) {
            if (state.isOccupied(neighbor) && neighbor != move.from) ++support;
        }
        const bool goalEntry = !contains(goal, move.from) && contains(goal, move.to);
        const bool goalExit = contains(goal, move.from) && !contains(goal, move.to);
        const bool homeExit = contains(home, move.from) && !contains(home, move.to);
        for (std::size_t profile = 0; profile < RacePolicyCount; ++profile) {
            const auto& weights = RaceWeights[profile];
            double score = weights.progress * static_cast<double>(progress)
                + weights.destinationSupport * static_cast<double>(support);
            if (goalEntry) score += weights.goalEntry;
            if (goalExit) score += weights.goalExit;
            if (homeExit) score += weights.homeExit;
            if (move.type == MoveType::Jump)
                score += weights.jumpLength * static_cast<double>(move.path.size());
            scores[i][profile] = score;
        }
    }
    return scores;
}

struct Genome {
    std::size_t root{};
    std::vector<std::uint16_t> genes;
    double fitness{-std::numeric_limits<double>::infinity()};
};

struct Node {
    std::vector<Move> moves;
    std::array<std::vector<std::size_t>, MacroPolicyCount> ranks;
    std::optional<std::size_t> win;
};

struct Utilities {
    double own;
    double enemy;
};

Utilities zeroSum(double value) { return {value, -value}; }

struct Context {
    const MoveGenerator& generator;
    const Evaluator& evaluator;
    const StatePolicyGeometry& geometry;
    const History& history;
    const SearchBudget& budget;
    SearchStats& stats;
    Clock::time_point start;
    Player player;
    bool useRacePolicies;
    const ArrivalObjective* arrivalObjective;
    const WinProbabilityObjective* winProbabilityObjective;
    std::unordered_map<PositionKey, Node, PositionKeyHash> nodes;
    std::unordered_map<PositionKey, Utilities, PositionKeyHash> values;

    bool hasIndependentUtilities() const {
        return arrivalObjective || winProbabilityObjective;
    }

    bool timedOut() {
        const bool expired = budget.timeLimit.count() > 0
            && Clock::now() - start >= budget.timeLimit;
        stats.budgetExhausted |= expired;
        return expired;
    }

    bool exhausted() {
        const bool depleted = budget.maxEvaluations > 0
            && stats.evaluatedStates >= budget.maxEvaluations;
        stats.budgetExhausted |= depleted;
        return depleted || timedOut();
    }

    std::size_t visits(const GameState& state) const {
        const auto found = history.find(positionKey(state));
        return found == history.end() ? 0 : found->second;
    }

    std::optional<Utilities> evaluate(const GameState& state) {
        if (timedOut()) return std::nullopt;
        const auto key = positionKey(state);
        if (const auto found = values.find(key); found != values.end()) {
            ++stats.transpositionHits;
            return found->second;
        }
        if (exhausted()) return std::nullopt;
        ++stats.evaluatedStates;
        const auto value = [&]() {
            if (arrivalObjective)
                return Utilities{arrivalObjective->evaluate(evaluator.board(), state, player),
                                 arrivalObjective->evaluate(evaluator.board(), state, opponent(player))};
            if (winProbabilityObjective) {
                const auto scores = winProbabilityObjective->evaluateBoth(evaluator.board(), generator, state);
                return player == Player::Red ? Utilities{scores[0], scores[1]} : Utilities{scores[1], scores[0]};
            }
            return zeroSum(evaluator.evaluate(state, player));
        }();
        if (values.size() < CacheLimit) values.emplace(key, value);
        return value;
    }

    Node& node(const GameState& state) {
        const auto key = positionKey(state);
        if (auto found = nodes.find(key); found != nodes.end()) {
            ++stats.transpositionHits;
            return found->second;
        }
        // Decision-local, bounded caches retain complete turn/rule/winner keys.
        if (nodes.size() >= CacheLimit) nodes.clear();
        Node next;
        next.moves = generator.generate(state);
        stats.generatedNodes += next.moves.size();
        if (evaluator.goalOccupancy(state, state.turn()) >= 9) {
            for (std::size_t i = 0; i < next.moves.size(); ++i) {
                auto child = state;
                Rules::apply(child, next.moves[i]);
                if (Rules::hasWon(child, state.turn(), evaluator.board())) {
                    next.win = i;
                    break;
                }
            }
        }
        const auto raceScores = useRacePolicies
            ? racePolicyScores(evaluator.board(), geometry, state, next.moves)
            : std::vector<std::array<double, RacePolicyCount>>{};
        const auto features = useRacePolicies ? std::vector<StatePolicyFeatures>{}
            : statePolicyMoveFeatureSet(evaluator.board(), geometry, state, next.moves);
        const auto blend = useRacePolicies ? PhaseBlend{}
            : evaluator.phaseRouter().blend(state, state.turn());
        std::vector<std::array<double, MacroPolicyCount>> macroScores;
        macroScores.reserve(features.size());
        for (const auto& feature : features)
            macroScores.push_back(macroPolicyMoveScores(feature, blend));
        const auto macroCount = useRacePolicies ? RacePolicyCount : MacroPolicyCount;
        for (std::size_t macro = 0; macro < macroCount; ++macro) {
            auto& order = next.ranks[macro];
            order.resize(next.moves.size());
            std::iota(order.begin(), order.end(), 0);
            std::vector<double> scores(next.moves.size());
            for (std::size_t i = 0; i < scores.size(); ++i)
                scores[i] = useRacePolicies ? raceScores[i][macro]
                    : macroScores[i][macro];
            const auto count = std::min(Ranks, order.size());
            std::partial_sort(order.begin(), order.begin() + count, order.end(),
                [&](std::size_t a, std::size_t b) {
                    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                });
            order.resize(count);
        }
        return nodes.emplace(key, std::move(next)).first->second;
    }

    std::optional<Utilities> rollout(const GameState& root, const Move& first,
                                    const Genome& own, const Genome& enemy,
                                    std::size_t horizon) {
        if (exhausted()) return std::nullopt;
        ++stats.coevolutionPairings;
        ++stats.rolloutSimulations;
        auto state = root;
        std::vector<PositionKey> path{positionKey(root)};
        double penalty = 0;
        for (std::size_t ply = 0; ply < horizon; ++ply) {
            if (timedOut()) return std::nullopt;
            if (Rules::result(state, evaluator.board()) != GameResult::Ongoing) break;
            Move move = first;
            if (ply != 0) {
                auto& entry = node(state);
                if (entry.moves.empty()) break;
                const auto& genes = state.turn() == player ? own.genes : enemy.genes;
                const auto index = state.turn() == player ? (ply - 2) / 2 : (ply - 1) / 2;
                const auto gene = genes[index % genes.size()];
                const auto& ranked = entry.ranks[gene / Ranks];
                move = entry.moves[entry.win.value_or(ranked[gene % Ranks % ranked.size()])];
                ++stats.statePolicyDecisions;
            }
            Rules::apply(state, move);
            ++stats.rolloutPlies;
            stats.maximumDepthReached = std::max(stats.maximumDepthReached, ply + 1);
            // Terminal scoring precedes repetition and never plays through a swap win.
            if (Rules::result(state, evaluator.board()) != GameResult::Ongoing) {
                if (arrivalObjective)
                    return Utilities{arrivalObjective->terminal(evaluator.board(), state, player),
                        arrivalObjective->terminal(evaluator.board(), state, opponent(player))};
                if (winProbabilityObjective)
                    return Utilities{winProbabilityObjective->terminal(evaluator.board(), state, player),
                        winProbabilityObjective->terminal(evaluator.board(), state, opponent(player))};
                return zeroSum(Rules::hasWon(state, player, evaluator.board())
                    ? Win + static_cast<double>(horizon - ply)
                    : -Win - static_cast<double>(horizon - ply));
            }
            // Absolute objectives have no history cost or repetition stopping rule.
            if (hasIndependentUtilities()) continue;
            penalty += 20.0 * static_cast<double>(visits(state));
            const auto key = positionKey(state);
            if (std::find(path.begin(), path.end(), key) != path.end()) {
                ++stats.repetitionHits;
                penalty += 5.0;
                break;
            }
            path.push_back(key);
        }
        const auto value = evaluate(state);
        if (!value || hasIndependentUtilities()) return value;
        // Negate the final legacy score, including penalties, in the original order.
        return zeroSum(value->own - penalty);
    }
};

double robust(const std::vector<double>& values, double risk) {
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    return (1.0 - risk) * mean + risk * *std::min_element(values.begin(), values.end());
}

template<class Stats>
void publishSafety(Stats& stats, std::size_t checks, std::size_t overrides) {
    if constexpr (requires { stats.tacticalSafetyChecks; }) stats.tacticalSafetyChecks = checks;
    if constexpr (requires { stats.tacticalSafetyOverrides; }) stats.tacticalSafetyOverrides = overrides;
}

} // namespace

StrategicRhcaAgent::StrategicRhcaAgent(const MoveGenerator& generator,
                                     const Evaluator& evaluator, StrategicRhcaConfig config)
    : generator_(generator), evaluator_(evaluator), geometry_(evaluator.board()), config_(config) {
    if (config_.useRacePolicies && config_.useFinishAnchors)
        throw std::invalid_argument("Finish anchors require the eight-macro family, not race policies");
    if (config_.arrivalObjective && config_.winProbabilityObjective)
        throw std::invalid_argument("Arrival and win probability objectives are mutually exclusive");
    if (config_.arrivalObjective) config_.arrivalObjective->validate();
    if (config_.winProbabilityObjective) config_.winProbabilityObjective->validate();
    config_.horizonPlies = std::clamp<std::size_t>(config_.horizonPlies, 2, 64);
    config_.populationSize = std::clamp<std::size_t>(config_.populationSize, 2, 128);
    config_.eliteCount = std::clamp<std::size_t>(config_.eliteCount, 1, config_.populationSize - 1);
    config_.maximumGenerations = std::clamp<std::size_t>(config_.maximumGenerations, 1, 256);
    config_.rootCandidateLimit = std::clamp<std::size_t>(config_.rootCandidateLimit, 1, 128);
    config_.opponentSamples = std::clamp<std::size_t>(config_.opponentSamples, 1, 16);
    config_.mutationRate = std::isfinite(config_.mutationRate)
        ? std::clamp(config_.mutationRate, 0.0, 1.0) : 0.25;
    config_.riskWeight = std::isfinite(config_.riskWeight)
        ? std::clamp(config_.riskWeight, 0.0, 1.0) : 0.3;
}

std::string StrategicRhcaAgent::name() const {
    if (config_.arrivalObjective) {
        std::array<char, 64> alpha{};
        const auto formatted = std::to_chars(alpha.data(), alpha.data() + alpha.size(),
            config_.arrivalObjective->alpha);
        const std::string family = config_.useRacePolicies ? "-Race"
            : (config_.useFinishAnchors ? "-Finish" : "");
        return "ArrivalRHCA" + family + "-alpha" + std::string(alpha.data(), formatted.ptr)
            + "-h" + std::to_string(config_.horizonPlies);
    }
    if (config_.winProbabilityObjective) {
        const std::string family = config_.useRacePolicies ? "-Race"
            : (config_.useFinishAnchors ? "-Finish" : "");
        return "WinProbabilityRHCA" + family + "-" + config_.winProbabilityObjective->model.profile
            + "-h" + std::to_string(config_.horizonPlies);
    }
    if (config_.useFinishAnchors)
        return "StrategicRHCA-Finish-h" + std::to_string(config_.horizonPlies);
    return config_.useRacePolicies
        ? "StrategicRHCA-Race-h" + std::to_string(config_.horizonPlies) : "StrategicRHCA";
}
const StrategicRhcaConfig& StrategicRhcaAgent::config() const { return config_; }
const std::vector<StrategicRhcaRootRecommendation>&
StrategicRhcaAgent::lastRootRecommendations() const { return recommendations_; }
std::size_t StrategicRhcaAgent::tacticalSafetyChecks() const { return tacticalChecks_; }
std::size_t StrategicRhcaAgent::tacticalSafetyOverrides() const { return tacticalOverrides_; }

void StrategicRhcaAgent::reset() {
    history_.clear();
    lastObserved_.reset();
    afterPreviousMove_.reset();
    ownWarm_.clear();
    opponentWarm_.clear();
    recommendations_.clear();
    tacticalChecks_ = tacticalOverrides_ = 0;
}

void StrategicRhcaAgent::observe(const GameState& state) {
    const auto key = positionKey(state);
    if (!lastObserved_ || *lastObserved_ != key) ++history_[key];
    lastObserved_ = key;
}

Move StrategicRhcaAgent::chooseMove(const GameState& state, const SearchBudget& budget,
                                   std::mt19937_64& random, SearchStats& stats) {
    stats = {};
    recommendations_.clear();
    tacticalChecks_ = tacticalOverrides_ = 0;
    const auto start = Clock::now();
    if (config_.arrivalObjective)
        (void)config_.arrivalObjective->terminal(evaluator_.board(), state, state.turn());
    if (config_.winProbabilityObjective)
        config_.winProbabilityObjective->validateState(state, state.turn());
    if (Rules::result(state, evaluator_.board()) != GameResult::Ongoing)
        throw std::invalid_argument("StrategicRhcaAgent cannot play a terminal position");
    if (state.ruleVariant() != RuleVariant::Classic
        && state.ruleLayout() != evaluator_.board().duelLayout())
        throw std::invalid_argument("StrategicRhcaAgent board layout mismatch");
    observe(state);
    Context context{generator_, evaluator_, geometry_, history_, budget, stats, start,
                    state.turn(), config_.useRacePolicies,
                    config_.arrivalObjective ? &*config_.arrivalObjective : nullptr,
                    config_.winProbabilityObjective ? &*config_.winProbabilityObjective : nullptr, {}, {}};
    auto legal = generator_.generate(state);
    stats.generatedNodes += legal.size();
    if (legal.empty()) throw std::runtime_error("StrategicRhcaAgent has no legal move");
    const auto finish = [&](const Move& move) {
        stats.evolutionaryRootRecommendations = recommendations_.size();
        stats.elapsed = Clock::now() - start;
        context.exhausted();
        publishSafety(stats, tacticalChecks_, tacticalOverrides_);
        afterPreviousMove_ = state;
        Rules::apply(*afterPreviousMove_, move);
        return move;
    };

    std::vector<GameState> children;
    children.reserve(legal.size());
    for (const auto& move : legal) {
        auto child = state;
        Rules::apply(child, move);
        if (Rules::hasWon(child, state.turn(), evaluator_.board())) {
            recommendations_.push_back({move, config_.arrivalObjective ? 10.0
                : (config_.winProbabilityObjective ? 1000.0 : Win)});
            ownWarm_.clear();
            opponentWarm_.clear();
            stats.maximumDepthReached = 1;
            return finish(move);
        }
        children.push_back(child);
    }

    std::vector<bool> unsafe(legal.size());
    if (!context.hasIndependentUtilities()
        && evaluator_.goalOccupancy(state, opponent(state.turn())) >= 9) {
        // The exact safety gate is mandatory even for a one-evaluation budget.
        for (std::size_t i = 0; i < legal.size(); ++i) {
            const auto replies = generator_.generate(children[i]);
            stats.generatedNodes += replies.size();
            for (const auto& reply : replies) {
                ++tacticalChecks_;
                auto probe = children[i];
                Rules::apply(probe, reply);
                if (Rules::hasWon(probe, opponent(state.turn()), evaluator_.board())) {
                    unsafe[i] = true;
                    break;
                }
            }
        }
    }
    const bool hasSafe = std::find(unsafe.begin(), unsafe.end(), false) != unsafe.end();
    std::vector<std::size_t> allowed;
    for (std::size_t i = 0; i < legal.size(); ++i) {
        if (!hasSafe || !unsafe[i]) allowed.push_back(i);
        else ++tacticalOverrides_;
    }
    const auto macroCount = config_.useRacePolicies ? RacePolicyCount : MacroPolicyCount;
    const auto raceScores = config_.useRacePolicies
        ? racePolicyScores(evaluator_.board(), geometry_, state, legal)
        : std::vector<std::array<double, RacePolicyCount>>{};
    const auto features = config_.useRacePolicies ? std::vector<StatePolicyFeatures>{}
        : statePolicyMoveFeatureSet(evaluator_.board(), geometry_, state, legal);
    const auto blend = config_.useRacePolicies ? PhaseBlend{}
        : evaluator_.phaseRouter().blend(state, state.turn());
    std::vector<std::array<double, MacroPolicyCount>> macroScores;
    macroScores.reserve(features.size());
    for (const auto& feature : features)
        macroScores.push_back(macroPolicyMoveScores(feature, blend));
    const auto policyScore = [&](std::size_t index, std::size_t macro) {
        return config_.useRacePolicies ? raceScores[index][macro]
            : macroScores[index][macro];
    };
    std::stable_sort(allowed.begin(), allowed.end(), [&](std::size_t a, std::size_t b) {
        return policyScore(a, 0) > policyScore(b, 0);
    });
    std::vector<double> immediate(legal.size(), -std::numeric_limits<double>::infinity());
    std::size_t fallback = allowed.front();
    // Score every root when affordable; an incomplete scan is explicitly a fallback.
    for (const auto i : allowed) {
        const auto score = context.evaluate(children[i]);
        if (!score) break;
        immediate[i] = context.hasIndependentUtilities() ? score->own
            : score->own - 20.0 * context.visits(children[i]) - (unsafe[i] ? Win : 0.0);
        if (immediate[i] > immediate[fallback]) fallback = i;
    }
    if (!config_.useRacePolicies) {
        std::stable_sort(allowed.begin(), allowed.end(), [&](std::size_t a, std::size_t b) {
            return immediate[a] > immediate[b];
        });
    }
    std::vector<std::size_t> pool;
    const auto limit = std::min(config_.rootCandidateLimit, allowed.size());
    const auto add = [&](std::size_t index) {
        if (pool.size() < limit && std::find(pool.begin(), pool.end(), index) == pool.end())
            pool.push_back(index);
    };
    // Race-first roots reserve room for both other profile champions.
    const auto topCount = config_.useRacePolicies
        ? (limit > RacePolicyCount ? limit - RacePolicyCount + 1 : 1)
        : (limit > MacroPolicyCount ? limit - MacroPolicyCount : (limit + 1) / 2);
    for (std::size_t i = 0; i < topCount; ++i) add(allowed[i]);
    for (std::size_t macro = 0; macro < macroCount; ++macro) {
        const auto best = *std::max_element(allowed.begin(), allowed.end(), [&](auto a, auto b) {
            return policyScore(a, macro) < policyScore(b, macro);
        });
        add(best);
    }
    for (const auto index : allowed) add(index);
    if (context.exhausted()) {
        stats.usedPolicyFallback = true;
        if (std::isfinite(immediate[fallback])) recommendations_.push_back({legal[fallback], immediate[fallback]});
        ownWarm_.clear();
        opponentWarm_.clear();
        return finish(legal[fallback]);
    }

    bool warm = false;
    if (afterPreviousMove_ && afterPreviousMove_->turn() == opponent(state.turn())
        && afterPreviousMove_->ruleVariant() == state.ruleVariant()
        && afterPreviousMove_->ruleLayout() == state.ruleLayout()) {
        const auto replies = generator_.generate(*afterPreviousMove_);
        stats.generatedNodes += replies.size();
        for (const auto& reply : replies) {
            auto next = *afterPreviousMove_;
            Rules::apply(next, reply);
            if (next == state) { warm = true; break; }
        }
    }
    const std::size_t length = (config_.horizonPlies + 1) / 2;
    const auto sampleGene = [&]() {
        // Policy-local exploration, never random raw endpoint hashing.
        const auto macro = random() % macroCount;
        const auto rank = random() % 4 == 0 ? 1 + random() % (Ranks - 1) : 0;
        return static_cast<std::uint16_t>(macro * Ranks + rank);
    };
    const auto sample = [&]() {
        Genome result;
        result.root = random() % pool.size();
        result.genes.resize(length);
        for (auto& gene : result.genes) gene = sampleGene();
        return result;
    };
    const auto shifted = [&](const std::vector<std::uint16_t>& old) {
        auto result = sample();
        for (std::size_t i = 0; i + 1 < old.size() && i < length; ++i)
            result.genes[i] = old[i + 1];
        return result;
    };
    std::vector<Genome> population;
    // Keep one representative of every candidate, even if populationSize is smaller.
    const auto populationSize = std::max(config_.populationSize, pool.size());
    for (std::size_t i = 0; i < populationSize; ++i) {
        auto genome = sample();
        genome.root = i % pool.size();
        if (i < pool.size()) std::fill(genome.genes.begin(), genome.genes.end(), 0);
        population.push_back(std::move(genome));
    }
    if (warm && !ownWarm_.empty()) {
        auto carried = shifted(ownWarm_);
        carried.root = 0;
        population.push_back(std::move(carried));
    }
    std::vector<Genome> enemies;
    for (std::size_t i = 0; i < std::max<std::size_t>(3, config_.opponentSamples); ++i)
        enemies.push_back(sample());
    if (warm && !opponentWarm_.empty()) enemies.front() = shifted(opponentWarm_);
    std::vector<Genome> archive;
    Genome champion;
    bool evaluatedPlan = false;

    const auto breed = [&](const std::vector<Genome>& parents, std::size_t count, bool roots) {
        std::vector<Genome> result;
        const auto elites = std::min(config_.eliteCount,
            std::min(std::max<std::size_t>(1, count / 3), parents.size()));
        for (std::size_t i = 0; i < elites; ++i) result.push_back(parents[i]);
        const auto tournament = [&]() -> const Genome& {
            const auto a = random() % parents.size(), b = random() % parents.size();
            return parents[a].fitness >= parents[b].fitness ? parents[a] : parents[b];
        };
        while (result.size() < count) {
            // One fresh immigrant per population; the ablation resamples all non-elites.
            if (!config_.useGeneticVariation || result.size() + 1 == count) {
                result.push_back(sample());
                ++stats.priorSampledOffspring;
                continue;
            }
            const auto& a = tournament();
            const auto& b = tournament();
            auto child = a;
            child.fitness = -std::numeric_limits<double>::infinity();
            const auto split = random() % length;
            for (std::size_t i = split; i < length; ++i) child.genes[i] = b.genes[i];
            if (random() & 1) child.root = b.root;
            for (auto& gene : child.genes) {
                if (std::generate_canonical<double, 53>(random) < config_.mutationRate) {
                    gene = sampleGene();
                }
            }
            if (roots) {
                ++stats.rootGeneticOffspring;
                ++stats.rootActionMutationTrials;
                if (std::generate_canonical<double, 53>(random) < config_.mutationRate) {
                    const auto old = child.root;
                    child.root = random() % pool.size();
                    stats.rootActionMutationEvents += old != child.root;
                }
            }
            ++stats.geneticOffspring;
            result.push_back(std::move(child));
        }
        return result;
    };

    for (std::size_t generation = 0; generation < config_.maximumGenerations; ++generation) {
        if (context.exhausted()) break;
        // Archived root champions also face the new common panel; stale scores never compete.
        std::vector<Genome> candidates = population;
        candidates.insert(candidates.end(), archive.begin(), archive.end());
        std::vector<Genome> panel = enemies;
        const std::array<std::size_t, RacePolicyCount> anchors = config_.useRacePolicies
            ? std::array<std::size_t, RacePolicyCount>{0, 1, 2}
            : (config_.useFinishAnchors ? std::array<std::size_t, RacePolicyCount>{0, 2, 6}
                                      : std::array<std::size_t, RacePolicyCount>{0, 4, 0});
        const auto anchorCount = config_.useRacePolicies || config_.useFinishAnchors ? RacePolicyCount : 2;
        for (std::size_t i = 0; i < anchorCount; ++i) {
            Genome anchor;
            anchor.genes.assign(length, static_cast<std::uint16_t>(anchors[i] * Ranks));
            panel.push_back(std::move(anchor));
        }
        std::vector<std::vector<double>> enemyScores(enemies.size());
        std::vector<Genome> completed;
        bool complete = true;
        for (auto candidate : candidates) {
            std::vector<double> scores;
            for (std::size_t j = 0; j < panel.size(); ++j) {
                const auto score = context.rollout(state, legal[pool[candidate.root]],
                    candidate, panel[j], config_.horizonPlies);
                if (!score) { complete = false; break; }
                scores.push_back(score->own);
                if (j < enemies.size()) enemyScores[j].push_back(score->enemy);
                else ++stats.reactiveRollouts;
                ++stats.finalScreenRollouts;
            }
            if (!complete) break;
            candidate.fitness = robust(scores, config_.riskWeight);
            ++stats.genomesEvaluated;
            completed.push_back(std::move(candidate));
        }
        // A first partial generation can still compare its fully paired candidates.
        // Later partial generations cannot displace a completed common-panel archive.
        if ((complete || !evaluatedPlan) && !completed.empty()) {
            std::stable_sort(completed.begin(), completed.end(), [](const auto& a, const auto& b) {
                return a.fitness > b.fitness;
            });
            champion = completed.front();
            evaluatedPlan = true;
            archive.clear();
            recommendations_.clear();
            for (const auto& candidate : completed) {
                if (std::none_of(archive.begin(), archive.end(), [&](const auto& old) {
                    return old.root == candidate.root;
                })) {
                    archive.push_back(candidate);
                    recommendations_.push_back({legal[pool[candidate.root]], candidate.fitness});
                }
            }
            stats.archivedRootActions = archive.size();
            ownWarm_ = champion.genes;
        }
        if (!complete) break;
        ++stats.generationsCompleted;
        for (std::size_t j = 0; j < enemies.size(); ++j) {
            enemies[j].fitness = robust(enemyScores[j], config_.riskWeight);
            ++stats.genomesEvaluated;
        }
        std::stable_sort(enemies.begin(), enemies.end(), [](const auto& a, const auto& b) {
            return a.fitness > b.fitness;
        });
        opponentWarm_ = enemies.front().genes;
        if (generation + 1 == config_.maximumGenerations || context.exhausted()) break;
        population = breed(completed, populationSize, true);
        enemies = breed(enemies, enemies.size(), false);
    }
    if (evaluatedPlan) return finish(legal[pool[champion.root]]);
    stats.usedPolicyFallback = true;
    ownWarm_.clear();
    opponentWarm_.clear();
    recommendations_.push_back({legal[fallback], immediate[fallback]});
    return finish(legal[fallback]);
}

} // namespace diamond_star
