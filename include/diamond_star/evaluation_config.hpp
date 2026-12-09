#pragma once

#include "diamond_star/evaluator.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace diamond_star {

inline constexpr std::size_t LinearEvaluationWeightCount = 8;
inline constexpr std::size_t FullEvaluationWeightCount = 11;

std::array<double, LinearEvaluationWeightCount> linearEvaluationWeights(
    const EvaluationWeights& weights
);

std::array<double, FullEvaluationWeightCount> fullEvaluationWeights(
    const EvaluationWeights& weights
);

EvaluationWeights evaluationWeightsFromLinearSpec(std::string_view spec);

std::string linearEvaluationSpec(const EvaluationWeights& weights);
std::string fullEvaluationSpec(const EvaluationWeights& weights);

} // namespace diamond_star
