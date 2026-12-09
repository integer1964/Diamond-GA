#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/evaluator.hpp"
#include "diamond_star/evolutionary_policy.hpp"
#include "diamond_star/move_generator.hpp"
#include "diamond_star/position_key.hpp"
#include "diamond_star/rhca_diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace diamond_star {

struct RhcaRootRecommendation {
    Move move;
    double fitness{};
};

struct RhcaDecisionTrace {
    Move proposed;
    std::optional<Move> immediateBest;
    std::optional<double> proposedImmediateScore;
    std::optional<double> bestImmediateScore;
    double proposedFitness{};
    bool fallbackRecommended{};
    bool fallbackApplied{};
    std::optional<Move> preSafetyMove;
    bool tacticalSafetyOverride{};
    bool tacticalSafetyRescuedProposal{};
    // The guard changes execution only; inherited champion memory is retained.
    // For traced decisions, missing fitness is lowest() in lastRootRecommendations().
    std::optional<double> executedFitness;
};

struct RhcaConfig {
    std::size_t horizonPlies{8};
    std::size_t populationSize{16};
    std::size_t eliteCount{2};
    std::size_t opponentSubpopulationSize{4};
    std::size_t maximumGenerations{16};
    double crossoverRate{0.8};
    double mutationRate{0.3};
    double worstCaseWeight{0.25};
    bool alwaysIncludeRivalChampion{true};
    std::size_t reactiveOpponentSampleSize{8};
    double reactiveOpponentWeight{2.0};
    bool usePolicyFallback{true};
    double maximumImmediateSacrifice{1.5};
    int policyFallbackGoalLimit{7};
    double pathRepetitionPenalty{5.0};
    double gameHistoryRepetitionPenalty{20.0};
    bool useWarmStart{true};
    bool usePolicyOrderedGenes{false};
    double guidedGeneProbability{0.0};
    std::size_t guidedRankCount{6};
    bool useFastReactiveOpponent{false};
    bool useFastEvolutionEvaluation{false};
    std::size_t parentTournamentSize{0};
    std::size_t randomImmigrants{0};
    std::size_t rootActionEliteCount{0};
    bool useRootActionArchive{false};
    std::size_t opponentArchiveSize{0};
    std::size_t opponentArchiveSamples{0};
    std::size_t opponentArchiveMinimumEvaluations{0};
    std::size_t opponentArchiveMinimumTimeMilliseconds{0};
    bool useAdaptiveHorizon{false};
    int endgameGoalPieces{7};
    std::size_t endgameHorizonPlies{12};
    int finishGoalPieces{9};
    std::size_t finishHorizonPlies{16};
    std::size_t adaptiveHorizonMinimumEvaluations{0};
    std::size_t adaptiveHorizonMinimumTimeMilliseconds{0};
    double finalValidationReserveFraction{0.0};
    std::size_t finalScreenCandidates{0};
    double finalScreenWeight{0.75};
    bool usePreciseFinalScreenEvaluation{false};
    bool mixImmediateFinalScreenCandidates{false};
    std::size_t finalValidationCandidates{0};
    double finalValidationWeight{0.5};
    bool useFinalValidationEnsemble{false};
    bool useStateConditionedPolicy{false};
    enum class StatePolicyPrior : std::uint8_t {
        Default,
        MultiTeacher,
        ShrunkMultiTeacher,
    };
    StatePolicyPrior statePolicyPrior{StatePolicyPrior::Default};
    std::optional<StatePolicyWeights> policyPriorWeights{};
    double policyInitialNoise{0.2};
    double policyMutationStddev{0.12};
    double policyWeightLimit{200.0};
    double cvarWeight{0.0};
    double cvarFraction{0.25};
    bool usePersistentOpponentArchive{false};
    std::size_t persistentOpponentArchiveSize{0};
    double persistentPolicyMinimumDistance{0.08};
    bool useMacroPolicyGenes{false};
    std::size_t macroPolicyCandidateRanks{3};
    bool useTacticalMinimaxValidation{false};
    std::size_t tacticalOpponentMoves{4};
    std::size_t tacticalReplyMoves{6};
    double tacticalValidationWeight{0.65};
    std::size_t macroValidationAnchors{0};
    bool useTeacherPolicyPrior{false};
    std::size_t fixedOpponentPortfolioSize{0};
    double fixedOpponentPortfolioWeight{1.0};
    double immediateRootScoreWeight{0.0};
    EvolutionaryDecoder evolutionaryDecoder{
        EvolutionaryDecoder::IndexModulo
    };
    double macroPriorStrength{0.65};
    double macroPureExplorationRate{0.25};
    bool resampleOffspring{false};
    std::size_t maximumStagnantGenerations{0};
    // Disable only the final replacement, preserving root scoring and seeding.
    bool executePolicyFallback{true};
    bool useBehavioralPolicyMutation{false};
    // -1 keeps the legacy rate; overrides affect only ordinary root offspring.
    double rootActionMutationRate{-1.0};
    bool rootSelectionOnly{false};
    // Research-only: close simulated trajectories at either actor's first win.
    bool useImmediateWinClosure{false};
    // Current-policy default; legacy models never specified this intervention.
    bool useTacticalSafetyGuard{true};
};

StatePolicyWeights resolvedStatePolicyWeights(const RhcaConfig& config);

class RhcaAgent final : public Agent {
public:
    RhcaAgent(
        const MoveGenerator& generator,
        const Evaluator& evaluator,
        RhcaConfig config = {}
    );

    std::string name() const override;
    void reset() override;
    void observe(const GameState& state) override;

    Move chooseMove(
        const GameState& state,
        const SearchBudget& budget,
        std::mt19937_64& random,
        SearchStats& stats
    ) override;

    const RhcaConfig& config() const;
    const std::vector<RhcaRootRecommendation>&
        lastRootRecommendations() const;
    const std::optional<RhcaDecisionTrace>& lastDecisionTrace() const;
    void requestGenerationCapture(std::optional<std::size_t> generation);
    const std::optional<RhcaGenerationCapture>& lastGenerationCapture() const;
    void requestExecutionMemoryCapture(bool enabled);
    const std::optional<RhcaExecutionMemoryCapture>& lastExecutionMemoryCapture() const;
    void requestSequenceCaptureForResearch(bool enabled);
    const std::optional<RhcaSequenceCapture>& lastSequenceCaptureForResearch() const;
    std::optional<RhcaCarryoverCapture> captureCarryoverForResearch(
        const GameState& state
    ) const;

private:
    const MoveGenerator& generator_;
    const Evaluator& evaluator_;
    StatePolicyGeometry policyGeometry_;
    RhcaConfig config_;
    std::vector<std::uint64_t> previousBestGenome_;
    std::vector<std::uint64_t> previousBestOpponentGenome_;
    std::vector<double> previousBestPolicyWeights_;
    std::vector<double> previousBestOpponentPolicyWeights_;
    std::vector<std::vector<double>> persistentOpponentPolicies_;
    std::vector<RhcaRootRecommendation> lastRootRecommendations_;
    std::optional<RhcaDecisionTrace> lastDecisionTrace_;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> gameHistory_;
    std::optional<PositionKey> lastObserved_;
    std::optional<std::size_t> captureGeneration_;
    std::optional<RhcaGenerationCapture> lastGenerationCapture_;
    bool captureExecutionMemory_{};
    std::optional<RhcaExecutionMemoryCapture> lastExecutionMemoryCapture_;
    bool captureSequence_{};
    std::optional<RhcaSequenceCapture> lastSequenceCapture_;
};

} // namespace diamond_star
