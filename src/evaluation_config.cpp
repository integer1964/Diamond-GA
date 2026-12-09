#include "diamond_star/evaluation_config.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace diamond_star {
namespace {

constexpr std::string_view LinearPrefix = "linear:";
constexpr std::string_view FullPrefix = "linear-full:";

std::vector<double> parseValues(std::string_view text) {
    std::vector<double> values;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t comma = text.find(',', begin);
        const std::size_t end = comma == std::string_view::npos
            ? text.size()
            : comma;
        const std::string token{text.substr(begin, end - begin)};
        if (token.empty()) {
            throw std::invalid_argument(
                "Linear evaluation contains an empty weight"
            );
        }

        std::size_t used = 0;
        double value = 0.0;
        try {
            value = std::stod(token, &used);
        } catch (const std::exception&) {
            throw std::invalid_argument(
                "Linear evaluation contains an invalid number: " + token
            );
        }
        if (used != token.size() || !std::isfinite(value) || value < 0.0) {
            throw std::invalid_argument(
                "Linear evaluation weights must be finite and nonnegative"
            );
        }
        values.push_back(value);
        if (comma == std::string_view::npos) {
            break;
        }
        begin = comma + 1;
    }
    return values;
}

} // namespace

std::array<double, LinearEvaluationWeightCount> linearEvaluationWeights(
    const EvaluationWeights& weights
) {
    return {
        weights.assignmentDistance,
        weights.bottleneckDistance,
        weights.isolationDistance,
        weights.goalPieces,
        weights.homePieces,
        weights.mobility,
        weights.jumpMobility,
        weights.blockedGoalCells,
    };
}

std::array<double, FullEvaluationWeightCount> fullEvaluationWeights(
    const EvaluationWeights& weights
) {
    return {
        weights.assignmentDistance,
        weights.bottleneckDistance,
        weights.isolationDistance,
        weights.goalPieces,
        weights.deepGoalScore,
        weights.goalOrderViolations,
        weights.goalEntryDestinations,
        weights.homePieces,
        weights.mobility,
        weights.jumpMobility,
        weights.blockedGoalCells,
    };
}

EvaluationWeights evaluationWeightsFromLinearSpec(std::string_view spec) {
    const bool full = spec.starts_with(FullPrefix);
    const bool linear = spec.starts_with(LinearPrefix);
    if (!full && !linear) {
        throw std::invalid_argument(
            "A custom evaluation must start with linear: or linear-full:"
        );
    }
    const std::string_view prefix = full ? FullPrefix : LinearPrefix;
    const std::vector<double> values = parseValues(spec.substr(prefix.size()));
    const std::size_t expected = full
        ? FullEvaluationWeightCount + 1
        : LinearEvaluationWeightCount;
    if (values.size() != expected) {
        if (full) {
            throw std::invalid_argument(
                "A full linear evaluation needs exactly 12 values: "
                "assignment, bottleneck, isolation, goal, deep-goal, "
                "goal-order, goal-entry, home, mobility, jump, blocked, "
                "phase-gate"
            );
        }
        throw std::invalid_argument(
            "Linear evaluation needs exactly 8 weights: assignment, "
            "bottleneck, isolation, goal, home, mobility, jump, blocked"
        );
    }

    EvaluationWeights weights;
    if (full) {
        if (values.back() != 0.0 && values.back() != 1.0) {
            throw std::invalid_argument(
                "The full evaluation phase-gate value must be 0 or 1"
            );
        }
        weights.assignmentDistance = values[0];
        weights.bottleneckDistance = values[1];
        weights.isolationDistance = values[2];
        weights.goalPieces = values[3];
        weights.deepGoalScore = values[4];
        weights.goalOrderViolations = values[5];
        weights.goalEntryDestinations = values[6];
        weights.homePieces = values[7];
        weights.mobility = values[8];
        weights.jumpMobility = values[9];
        weights.blockedGoalCells = values[10];
        weights.phaseGateLateGameFeatures = values[11] == 1.0;
        return weights;
    }
    weights.assignmentDistance = values[0];
    weights.bottleneckDistance = values[1];
    weights.isolationDistance = values[2];
    weights.goalPieces = values[3];
    weights.homePieces = values[4];
    weights.mobility = values[5];
    weights.jumpMobility = values[6];
    weights.blockedGoalCells = values[7];
    weights.deepGoalScore = 0.0;
    weights.goalOrderViolations = 0.0;
    weights.goalEntryDestinations = 0.0;
    weights.phaseGateLateGameFeatures = true;
    return weights;
}

std::string linearEvaluationSpec(const EvaluationWeights& weights) {
    const auto values = linearEvaluationWeights(weights);
    std::ostringstream output;
    output << LinearPrefix << std::setprecision(17);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << values[index];
    }
    return output.str();
}

std::string fullEvaluationSpec(const EvaluationWeights& weights) {
    const auto values = fullEvaluationWeights(weights);
    std::ostringstream output;
    output << FullPrefix << std::setprecision(17);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            output << ',';
        }
        output << values[index];
    }
    output << ',' << static_cast<int>(weights.phaseGateLateGameFeatures);
    return output.str();
}

} // namespace diamond_star
