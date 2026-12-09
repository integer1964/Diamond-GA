#include "diamond_star/rhca_model_io.hpp"

#include "diamond_star/evaluation_config.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace diamond_star {
namespace {

template <typename Config, typename Visitor>
void visitSearchFields(Config& config, Visitor visit, unsigned version) {
#define FIELD(name) visit(#name, config.name)
    FIELD(horizonPlies);
    FIELD(populationSize);
    FIELD(eliteCount);
    FIELD(opponentSubpopulationSize);
    FIELD(maximumGenerations);
    FIELD(crossoverRate);
    FIELD(mutationRate);
    FIELD(worstCaseWeight);
    FIELD(alwaysIncludeRivalChampion);
    FIELD(reactiveOpponentSampleSize);
    FIELD(reactiveOpponentWeight);
    FIELD(usePolicyFallback);
    FIELD(maximumImmediateSacrifice);
    FIELD(policyFallbackGoalLimit);
    FIELD(pathRepetitionPenalty);
    FIELD(gameHistoryRepetitionPenalty);
    FIELD(useWarmStart);
    FIELD(usePolicyOrderedGenes);
    FIELD(guidedGeneProbability);
    FIELD(guidedRankCount);
    FIELD(useFastReactiveOpponent);
    FIELD(useFastEvolutionEvaluation);
    FIELD(parentTournamentSize);
    FIELD(randomImmigrants);
    FIELD(rootActionEliteCount);
    FIELD(useRootActionArchive);
    FIELD(opponentArchiveSize);
    FIELD(opponentArchiveSamples);
    FIELD(opponentArchiveMinimumEvaluations);
    FIELD(opponentArchiveMinimumTimeMilliseconds);
    FIELD(useAdaptiveHorizon);
    FIELD(endgameGoalPieces);
    FIELD(endgameHorizonPlies);
    FIELD(finishGoalPieces);
    FIELD(finishHorizonPlies);
    FIELD(adaptiveHorizonMinimumEvaluations);
    FIELD(adaptiveHorizonMinimumTimeMilliseconds);
    FIELD(finalValidationReserveFraction);
    FIELD(finalScreenCandidates);
    FIELD(finalScreenWeight);
    FIELD(usePreciseFinalScreenEvaluation);
    FIELD(mixImmediateFinalScreenCandidates);
    FIELD(finalValidationCandidates);
    FIELD(finalValidationWeight);
    FIELD(useFinalValidationEnsemble);
    FIELD(useStateConditionedPolicy);
    FIELD(statePolicyPrior);
    FIELD(policyInitialNoise);
    FIELD(policyMutationStddev);
    FIELD(policyWeightLimit);
    FIELD(cvarWeight);
    FIELD(cvarFraction);
    FIELD(usePersistentOpponentArchive);
    FIELD(persistentOpponentArchiveSize);
    FIELD(persistentPolicyMinimumDistance);
    FIELD(useMacroPolicyGenes);
    FIELD(macroPolicyCandidateRanks);
    FIELD(useTacticalMinimaxValidation);
    FIELD(tacticalOpponentMoves);
    FIELD(tacticalReplyMoves);
    FIELD(tacticalValidationWeight);
    FIELD(macroValidationAnchors);
    FIELD(useTeacherPolicyPrior);
    FIELD(fixedOpponentPortfolioSize);
    FIELD(fixedOpponentPortfolioWeight);
    FIELD(immediateRootScoreWeight);
    FIELD(evolutionaryDecoder);
    FIELD(macroPriorStrength);
    FIELD(macroPureExplorationRate);
    FIELD(resampleOffspring);
    if (version >= 2) {
        FIELD(maximumStagnantGenerations);
    }
    if (version >= 3) {
        FIELD(executePolicyFallback);
    }
    if (version >= 4) {
        FIELD(useBehavioralPolicyMutation);
    }
    if (version >= 5) {
        FIELD(rootActionMutationRate);
        FIELD(rootSelectionOnly);
    }
    if (version >= 7) {
        FIELD(useImmediateWinClosure);
    }
    if (version >= 8) {
        FIELD(useTacticalSafetyGuard);
    }
#undef FIELD
}

template <typename Config, typename Visitor>
void visitRouterFields(Config& config, Visitor visit) {
#define FIELD(name) visit(#name, config.name)
    FIELD(openingMaximumProgress);
    FIELD(endgameMinimumProgress);
    FIELD(openingBlendStart);
    FIELD(openingBlendEnd);
    FIELD(endgameBlendStart);
    FIELD(endgameBlendEnd);
#undef FIELD
}

void expect(std::istream& input, const std::string& wanted) {
    std::string found;
    if (!(input >> found) || found != wanted) {
        throw std::invalid_argument("RHCA model expected field: " + wanted);
    }
}

template <typename Value>
void readValue(std::istream& input, Value& value) {
    if constexpr (std::is_enum_v<Value> || std::is_same_v<Value, bool>) {
        unsigned number{};
        readValue(input, number);
        if constexpr (std::is_same_v<Value, bool>) {
            if (number > 1) {
                throw std::invalid_argument("RHCA model Boolean must be 0 or 1");
            }
        } else if constexpr (std::is_same_v<Value, EvolutionaryDecoder>) {
            if (number > static_cast<unsigned>(EvolutionaryDecoder::StableTransitionKey)) {
                throw std::invalid_argument("RHCA model has an unknown decoder");
            }
        } else if (number > static_cast<unsigned>(
                       RhcaConfig::StatePolicyPrior::ShrunkMultiTeacher)) {
            throw std::invalid_argument("RHCA model has an unknown policy prior");
        }
        value = static_cast<Value>(number);
    } else {
        std::string token;
        if (!(input >> token)) {
            throw std::invalid_argument("Truncated RHCA model value");
        }
        const auto [end, error] = std::from_chars(
            token.data(), token.data() + token.size(), value
        );
        if (error != std::errc{} || end != token.data() + token.size()) {
            throw std::invalid_argument("Invalid RHCA model number: " + token);
        }
        if constexpr (std::is_floating_point_v<Value>) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("RHCA model values must be finite");
            }
        }
    }
}

EvaluationWeights readEvaluation(std::istream& input, const char* field) {
    expect(input, field);
    std::string specification;
    if (!(input >> specification)) {
        throw std::invalid_argument("Missing RHCA evaluation weights");
    }
    return evaluationWeightsFromLinearSpec(specification);
}

} // namespace

void writeRhcaModel(std::ostream& output, const RhcaModelDefinition& model) {
    output.imbue(std::locale::classic());
    output << std::noboolalpha << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );
    // Both guard states must be explicit in new model and capture identities.
    constexpr unsigned version = 8;
    output << "DIAMOND_RHCA_MODEL_V8\n";
    const auto writeField = [&](const char* key, const auto& value) {
        output << key << ' ';
        if constexpr (std::is_enum_v<std::decay_t<decltype(value)>>) {
            output << static_cast<unsigned>(value);
        } else {
            output << value;
        }
        output << '\n';
    };
    visitSearchFields(model.search, writeField, version);
    output << "policyWeights "
           << (model.search.useStateConditionedPolicy ? StatePolicyWeightCount : 0);
    if (model.search.useStateConditionedPolicy) {
        for (double weight : resolvedStatePolicyWeights(model.search)) {
            output << ' ' << weight;
        }
    }
    output << "\nevaluation " << fullEvaluationSpec(model.evaluation)
           << "\nphaseEvaluation " << model.phaseEvaluation.has_value() << '\n';
    if (model.phaseEvaluation) {
        output << "opening " << fullEvaluationSpec(model.phaseEvaluation->opening)
               << "\nmiddlegame " << fullEvaluationSpec(model.phaseEvaluation->middlegame)
               << "\nendgame " << fullEvaluationSpec(model.phaseEvaluation->endgame)
               << '\n';
        visitRouterFields(model.phaseEvaluation->router, writeField);
    }
    output << "END_RHCA_MODEL\n";
    if (!output) {
        throw std::runtime_error("Could not write RHCA model");
    }
}

RhcaModelDefinition readRhcaModel(std::istream& input) {
    std::string header;
    if (!(input >> header) || (header != "DIAMOND_RHCA_MODEL_V1"
                              && header != "DIAMOND_RHCA_MODEL_V2"
                              && header != "DIAMOND_RHCA_MODEL_V3"
                              && header != "DIAMOND_RHCA_MODEL_V4"
                              && header != "DIAMOND_RHCA_MODEL_V5"
                              && header != "DIAMOND_RHCA_MODEL_V6"
                              && header != "DIAMOND_RHCA_MODEL_V7"
                              && header != "DIAMOND_RHCA_MODEL_V8")) {
        throw std::invalid_argument("Unknown RHCA model version");
    }
    const unsigned version = static_cast<unsigned>(header.back() - '0');
    RhcaModelDefinition model;
    if (version < 8) {
        // V1..V7 left the guard unspecified. True preserves CURRENT engine
        // compatibility, NOT historical policy reproduction from these bytes.
        model.search.useTacticalSafetyGuard = true;
    }
    const auto readField = [&](const char* key, auto& value) {
        expect(input, key);
        readValue(input, value);
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, EvolutionaryDecoder>) {
            if (version < 6 && value == EvolutionaryDecoder::StableTransitionKey) {
                throw std::invalid_argument("Transition-key decoder requires RHCA model V6");
            }
        }
    };
    visitSearchFields(model.search, readField, version);
    expect(input, "policyWeights");
    std::size_t count{};
    readValue(input, count);
    const std::size_t expected = model.search.useStateConditionedPolicy
        ? StatePolicyWeightCount : 0;
    if (count != expected) {
        throw std::invalid_argument("RHCA model policy weight count mismatch");
    }
    if (count != 0) {
        model.search.policyPriorWeights.emplace();
        for (double& weight : *model.search.policyPriorWeights) {
            readValue(input, weight);
        }
    }
    model.evaluation = readEvaluation(input, "evaluation");
    expect(input, "phaseEvaluation");
    bool phases{};
    readValue(input, phases);
    if (phases) {
        model.phaseEvaluation.emplace();
        model.phaseEvaluation->opening = readEvaluation(input, "opening");
        model.phaseEvaluation->middlegame = readEvaluation(input, "middlegame");
        model.phaseEvaluation->endgame = readEvaluation(input, "endgame");
        visitRouterFields(model.phaseEvaluation->router, readField);
    }
    expect(input, "END_RHCA_MODEL");
    std::string extra;
    if (input >> extra) {
        throw std::invalid_argument("Unexpected trailing RHCA model data");
    }
    return model;
}

} // namespace diamond_star
