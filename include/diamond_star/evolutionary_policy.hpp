#pragma once

#include "diamond_star/board.hpp"
#include "diamond_star/move.hpp"
#include "diamond_star/phase.hpp"
#include "diamond_star/state.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace diamond_star {

enum class EvolutionaryDecoder : std::uint8_t {
    IndexModulo,
    PolicyRank,
    StableMoveKey,
    FeatureBiasedMoveKey,
    HierarchicalMoveKey,
    MacroFeatureKey,
    MacroRankKey,
    StableTransitionKey = 7,
};

struct EvolutionaryGenePolicy {
    bool orderMovesByPolicy{};
    double guidedGeneProbability{};
    std::size_t guidedRankCount{6};
    EvolutionaryDecoder decoder{EvolutionaryDecoder::IndexModulo};
    double macroPriorStrength{0.65};
    double macroPureExplorationRate{0.25};
    std::size_t macroCandidateRanks{3};
};

inline constexpr std::size_t StatePolicyFeatureCount = 12;
inline constexpr std::size_t StatePolicyPhaseCount = 3;
inline constexpr std::size_t StatePolicyWeightCount =
    StatePolicyFeatureCount * StatePolicyPhaseCount;
inline constexpr std::size_t MacroPolicyCount = 8;

using StatePolicyFeatures = std::array<double, StatePolicyFeatureCount>;
using StatePolicyWeights = std::array<double, StatePolicyWeightCount>;

struct StatePolicyGeometry {
    explicit StatePolicyGeometry(const BoardTopology& board);

    std::array<std::array<int, BoardTopology::CellCount>, 2> goalDistances{};
    std::array<std::array<int, BoardTopology::CellCount>, 2> goalDepths{};
};

// Features are normalized local consequences of a legal move. They are kept
// independent of the evaluator so a population can score many moves cheaply.
StatePolicyFeatures statePolicyMoveFeatures(
    const BoardTopology& board,
    const GameState& state,
    const Move& move
);

std::vector<StatePolicyFeatures> statePolicyMoveFeatureSet(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves
);

std::vector<StatePolicyFeatures> statePolicyMoveFeatureSet(
    const BoardTopology& board,
    const StatePolicyGeometry& geometry,
    const GameState& state,
    const std::vector<Move>& moves
);

StatePolicyWeights defaultStatePolicyWeights();
StatePolicyWeights teacherStatePolicyWeights();
StatePolicyWeights multiTeacherStatePolicyWeights();
StatePolicyWeights shrunkMultiTeacherStatePolicyWeights();

double statePolicyMoveScore(
    const StatePolicyFeatures& features,
    std::span<const double, StatePolicyWeightCount> weights,
    PhaseBlend blend
);

std::size_t statePolicyActionIndex(
    std::span<const StatePolicyFeatures> features,
    std::span<const double> weights,
    PhaseBlend blend
);

// Returns false without changing weights when no proposed bounded step succeeds.
bool mutatePolicyAcrossActionBoundary(
    std::span<double> weights,
    std::span<const StatePolicyFeatures> features,
    PhaseBlend blend,
    const StatePolicyWeights& prior,
    double maximumDistance,
    double weightLimit,
    std::mt19937_64& random
);

double macroPolicyMoveScore(
    const StatePolicyFeatures& features,
    std::size_t macro,
    PhaseBlend blend
);

double macroPolicyMoveScore(
    const StatePolicyFeatures& features,
    std::size_t macro,
    PhaseBlend blend,
    const StatePolicyWeights& baseWeights
);

// Default-weight scores for all macros, sharing one balanced-score evaluation.
std::array<double, MacroPolicyCount> macroPolicyMoveScores(
    const StatePolicyFeatures& features,
    PhaseBlend blend
);

std::size_t decodeMacroFeatureKeyGene(
    const std::vector<Move>& moves,
    const std::vector<StatePolicyFeatures>& features,
    PhaseBlend blend,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
);

std::size_t decodeMacroRankKeyGene(
    const std::vector<Move>& moves,
    const std::vector<StatePolicyFeatures>& features,
    PhaseBlend blend,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
);

double evolutionaryMovePriority(
    const BoardTopology& board,
    const GameState& state,
    const Move& move
);

std::uint64_t evolutionaryMoveKey(const Move& move);

// Collision-free for board-cell endpoints; route and move type are ignored.
std::uint64_t evolutionaryTransitionKey(const Move& move);

std::vector<std::size_t> evolutionaryMoveOrder(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves
);

const char* evolutionaryDecoderName(EvolutionaryDecoder decoder);

std::size_t decodeEvolutionaryGene(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves,
    std::uint64_t gene,
    const EvolutionaryGenePolicy& policy
);

std::uint64_t encodeEvolutionaryMove(
    const BoardTopology& board,
    const GameState& state,
    const std::vector<Move>& moves,
    std::size_t moveIndex,
    const EvolutionaryGenePolicy& policy
);

std::uint64_t randomEvolutionaryGene(
    const EvolutionaryGenePolicy& policy,
    std::mt19937_64& random
);

} // namespace diamond_star
