#pragma once

#include "diamond_star/agent.hpp"
#include "diamond_star/evolutionary_policy.hpp"
#include "diamond_star/position_key.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace diamond_star {

class Evaluator;
class MoveGenerator;
struct RhcaConfig;

struct RhcaGenomeSnapshot {
    std::vector<std::uint64_t> genes;
    std::vector<double> weights;
    double fitness{};
    std::size_t samples{};
    bool operator==(const RhcaGenomeSnapshot&) const = default;
};

struct RhcaGenerationCapture {
    std::size_t generation{};
    std::size_t horizon{};
    std::size_t legalMoves{};
    std::vector<RhcaGenomeSnapshot> parents;
    std::vector<RhcaGenomeSnapshot> opponentParents;
    std::vector<RhcaGenomeSnapshot> children;
    std::vector<RhcaGenomeSnapshot> opponentChildren;
    std::vector<RhcaGenomeSnapshot> opponentArchive;
    std::mt19937_64 randomBefore;
    std::mt19937_64 randomAfter;
    GameState state;
    DuelLayout layout{DuelLayout::Offset};
    std::shared_ptr<const RhcaConfig> config;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> history;
    std::string searchIdentity;
    std::string evaluationIdentity;
    std::string contextIdentity;
};

struct RhcaSequenceBirth {
    std::size_t slot{};
    std::size_t firstParent{};
    std::size_t secondParent{};
    std::vector<bool> fromSecond;
    std::vector<bool> mutated;
    std::vector<std::uint64_t> preMutationGenes;
};

// Only ordinary root children, in slot order: elites <= slot < immigrants.
// Replays opponent breeding first and checks both populations and the final RNG.
// Requires a sealed plain-sequence capture, H4-32, population <= 256, and no
// resampling, selection-only, diverse elites, warm start, fallback or archives.
// Invalid, unsupported or non-reproducible captures throw invalid_argument.
std::vector<RhcaSequenceBirth> replayRhcaSequenceBirths(
    const RhcaGenerationCapture& capture
);

struct RhcaAssayOptions {
    std::size_t replyCount{8};
    std::uint64_t freshSeed{};
    std::uint64_t replySeed{};
    SearchBudget cellBudget{1'000'000, {}};
};

struct RhcaAssayCell {
    RhcaGenomeSnapshot genome;
    Move firstMove;
    double fitness{};
    std::vector<double> replyScores;
    std::vector<std::vector<Move>> trajectories;
    SearchStats stats;
    std::size_t heldoutRank{};
};

struct RhcaAssaySlot {
    std::size_t slot{};
    bool ordinary{};
    // HH, FH, HF, FF: first-action origin followed by continuation origin.
    std::array<RhcaAssayCell, 4> cells;
};

struct RhcaAssayResult {
    std::vector<RhcaGenomeSnapshot> replies;
    std::vector<RhcaAssaySlot> slots;
    bool unusedOpponentGeneVerified{};
};

struct RhcaExecutionMemoryCapture {
    GameState state;
    Move proposedMove;
    Move executedMove;
    bool fallbackApplied{};
    std::size_t archiveSize{};
    RhcaGenomeSnapshot champion;
    std::optional<RhcaGenomeSnapshot> executionCandidate;
};

struct RhcaSequenceCapture {
    GameState state;
    DuelLayout layout{DuelLayout::Offset};
    RhcaGenomeSnapshot champion;
    RhcaGenomeSnapshot opponentChampion;
    std::vector<RhcaGenomeSnapshot> initialRoots;
    std::vector<RhcaGenomeSnapshot> initialOpponents;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> history;
    std::shared_ptr<const RhcaConfig> config;
    std::string evaluationIdentity;
};

RhcaAssayCell evaluateRhcaSequencePanel(
    const RhcaSequenceCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<StatePolicyWeights>& replies
);

// The real source champions remain evaluated. Overrides have ceil(H/2) genes
// (four at H8), no weights, finite fitness and zero samples. All training fitness
// is reset locally; output.genome is the unevaluated candidate, while fitness,
// replyScores, trajectories and stats describe the complete held-out panel.
// H4-32, population <= 256, 1-64 replies, and a fixed 1,000,000 evaluation cap.
// Invalid input throws invalid_argument; incomplete panels throw runtime_error.
RhcaAssayCell evaluateRhcaSequenceCandidatePanel(
    const RhcaSequenceCapture& capture,
    const RhcaGenomeSnapshot& candidate,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<StatePolicyWeights>& replies
);

// Replies have floor(H/2) genes and no weights. Finite training fitness and
// sample counts are accepted but discarded. Both sides use sequence decoding;
// the policy-bank overload above forces a state policy only for the opponent.
RhcaAssayCell evaluateRhcaSequenceCandidateAgainstSequences(
    const RhcaSequenceCapture& capture,
    const RhcaGenomeSnapshot& candidate,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const std::vector<RhcaGenomeSnapshot>& replies
);

struct RhcaCarryoverCapture {
    GameState state;
    DuelLayout layout{DuelLayout::Offset};
    RhcaGenomeSnapshot rootMemory;
    RhcaGenomeSnapshot opponentMemory;
    std::vector<std::vector<double>> persistentOpponentPolicies;
    std::unordered_map<PositionKey, std::size_t, PositionKeyHash> history;
    std::optional<PositionKey> lastObserved;
    std::shared_ptr<const RhcaConfig> config;
    std::string evaluationIdentity;
    std::optional<RhcaExecutionMemoryCapture> executionMemory;
};

struct RhcaCarryoverOptions {
    std::size_t anchorCount{4};
    std::size_t freshCount{4};
    std::size_t replyCount{8};
    std::uint64_t freshSeed{};
    std::uint64_t replySeed{};
    std::vector<RhcaGenomeSnapshot> comparisonPolicies;
};

struct RhcaCarryoverAnchor {
    std::size_t legalIndex{};
    // Carried, explicit comparisons, then independently drawn fresh policies.
    std::vector<RhcaAssayCell> cells;
};

struct RhcaCarryoverResult {
    std::vector<RhcaGenomeSnapshot> policies;
    std::vector<RhcaGenomeSnapshot> replies;
    std::vector<RhcaCarryoverAnchor> anchors;
};

RhcaCarryoverResult evaluateRhcaCarryover(
    const RhcaCarryoverCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const RhcaCarryoverOptions& options
);

double rhcaDiagnosticFitness(const std::vector<double>& scores, const RhcaConfig& config);

// No partially evaluated panel is returned. Uses the captured state and history.
RhcaAssayResult evaluateRhcaComponentAssay(
    const RhcaGenerationCapture& capture,
    const MoveGenerator& generator,
    const Evaluator& evaluator,
    const RhcaAssayOptions& options
);

// Replays the original next-generation calls, including opponent RNG consumption.
bool verifyRhcaGenerationCapture(
    const RhcaGenerationCapture& capture
);

} // namespace diamond_star
