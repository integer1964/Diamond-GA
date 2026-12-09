#pragma once

#include "diamond_star/move.hpp"
#include "diamond_star/state.hpp"

#include <chrono>
#include <cstddef>
#include <random>
#include <string>

namespace diamond_star {

inline constexpr double DefaultRootScoreJitter = 0.15;

struct SearchBudget {
    std::size_t maxEvaluations{};
    std::chrono::milliseconds timeLimit{};
};

struct SearchStats {
    std::size_t evaluatedStates{};
    std::size_t fastEvaluatedStates{};
    std::size_t generatedNodes{};
    std::size_t transpositionHits{};
    std::size_t repetitionHits{};
    std::size_t maximumDepthReached{};
    std::size_t genomesEvaluated{};
    std::size_t coevolutionPairings{};
    std::size_t reactiveRollouts{};
    std::size_t opponentArchiveRollouts{};
    std::size_t fixedOpponentRollouts{};
    std::size_t finalScreenRollouts{};
    std::size_t finalValidationRollouts{};
    std::size_t tacticalValidationRollouts{};
    std::size_t archivedRootActions{};
    std::size_t statePolicyDecisions{};
    std::size_t generationsCompleted{};
    std::size_t geneticOffspring{};
    std::size_t priorSampledOffspring{};
    std::size_t behavioralMutationAttempts{};
    std::size_t behavioralMutationChanges{};
    std::size_t mctsSimulations{};
    std::size_t alphaBetaCutoffs{};
    std::size_t rolloutSimulations{};
    std::size_t rolloutPlies{};
    std::size_t evolutionaryRootRecommendations{};
    std::size_t hybridVerifierCalls{};
    std::size_t hybridProposalAgreements{};
    bool budgetExhausted{};
    bool usedEndgameExtension{};
    bool usedFinishWidening{};
    bool usedPolicyFallback{};
    bool stoppedForStagnation{};
    std::chrono::nanoseconds elapsed{};
    std::size_t rootGeneticOffspring{};
    std::size_t rootSelectionOffspring{};
    std::size_t rootActionMutationTrials{};
    std::size_t rootActionMutationEvents{};
    // Exact enemy-reply result checks, separate from value evaluations.
    std::size_t tacticalSafetyChecks{};
    std::size_t tacticalSafetyOverrides{};
};

class Agent {
public:
    virtual ~Agent() = default;
    virtual std::string name() const = 0;

    virtual void reset() {}
    virtual void observe(const GameState&) {}

    virtual Move chooseMove(
        const GameState& state,
        const SearchBudget& budget,
        std::mt19937_64& random,
        SearchStats& stats
    ) = 0;
};

} // namespace diamond_star
