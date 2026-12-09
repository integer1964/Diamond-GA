#pragma once

#include "diamond_star/rhca_agent.hpp"

#include <iosfwd>

namespace diamond_star {

struct RhcaModelDefinition {
    RhcaConfig search{};
    EvaluationWeights evaluation{};
    std::optional<PhaseEvaluationWeights> phaseEvaluation;
};

// A model snapshot starts a new game; live history and populations are not saved.
// New snapshots are V8 and store the tactical guard explicitly. V1..V7 reads
// retain current guarded compatibility, not the policy of a historical engine.
void writeRhcaModel(std::ostream& output, const RhcaModelDefinition& model);
RhcaModelDefinition readRhcaModel(std::istream& input);

} // namespace diamond_star
