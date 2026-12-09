#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/arrival_objective.hpp"
#include "diamond_star/evaluator.hpp"
#include "diamond_star/evolutionary_policy.hpp"
#include "diamond_star/position_key.hpp"
#include "diamond_star/win_probability_objective.hpp"

#include <optional>
#include <unordered_map>
#include <vector>

namespace diamond_star {

// Static development defaults, not a trained or calibrated model.
struct StrategicRhcaConfig {
    std::size_t horizonPlies{12};
    std::size_t populationSize{16};
    std::size_t eliteCount{3};
    std::size_t maximumGenerations{32};
    std::size_t rootCandidateLimit{20};
    std::size_t opponentSamples{3};
    double mutationRate{0.25};
    double riskWeight{0.3};
    bool useGeneticVariation{true};
    bool useRacePolicies{false};
    // Eight-macro family only; incompatible with useRacePolicies.
    bool useFinishAnchors{false};
    // Opt-in classic absolute arrivals; horizon bounds and riskWeight unchanged.
    std::optional<ArrivalObjective> arrivalObjective{};
    // Mutually exclusive with arrivalObjective; riskWeight remains configurable.
    std::optional<WinProbabilityObjective> winProbabilityObjective{};
};

struct StrategicRhcaRootRecommendation {
    Move move;
    double fitness{};
};

class StrategicRhcaAgent final : public Agent {
public:
    StrategicRhcaAgent(const MoveGenerator& generator, const Evaluator& evaluator,
                       StrategicRhcaConfig config = {});
    std::string name() const override;
    void reset() override;
    void observe(const GameState& state) override;
    Move chooseMove(const GameState& state, const SearchBudget& budget,
                    std::mt19937_64& random, SearchStats& stats) override;
    const StrategicRhcaConfig& config() const;
    const std::vector<StrategicRhcaRootRecommendation>& lastRootRecommendations() const;
    std::size_t tacticalSafetyChecks() const;
    std::size_t tacticalSafetyOverrides() const;

private:
    const MoveGenerator& generator_;
    const Evaluator& evaluator_;
    StatePolicyGeometry geometry_;
    StrategicRhcaConfig config_;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> history_;
    std::optional<PositionKey> lastObserved_;
    std::optional<GameState> afterPreviousMove_;
    std::vector<std::uint16_t> ownWarm_, opponentWarm_;
    std::vector<StrategicRhcaRootRecommendation> recommendations_;
    std::size_t tacticalChecks_{}, tacticalOverrides_{};
};

} // namespace diamond_star
