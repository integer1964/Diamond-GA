#include "diamond_star/arrival_objective.hpp"

#include "diamond_star/board.hpp"
#include "diamond_star/completion_evaluator.hpp"
#include "diamond_star/rules.hpp"
#include "diamond_star/state.hpp"

#include <cmath>
#include <stdexcept>

namespace diamond_star {

void ArrivalObjective::validate() const {
    if (!std::isfinite(alpha) || alpha < 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Arrival alpha must be finite and in [0, 1)");
}

double ArrivalObjective::terminal(const BoardTopology& board, const GameState& state,
                                  Player player) const {
    validate();
    if (state.ruleVariant() != RuleVariant::Classic)
        throw std::invalid_argument("Arrival objective supports classic73duel only");
    if (player != Player::Red && player != Player::Green)
        throw std::invalid_argument("Invalid arrival objective player");
    if (populationCount(state.pieces(Player::Red)) != 10
        || populationCount(state.pieces(Player::Green)) != 10)
        throw std::invalid_argument("Arrival objective requires ten pieces per side");
    return static_cast<double>(populationCount(state.pieces(player) & board.goal(player)));
}

double ArrivalObjective::evaluate(const BoardTopology& board, const GameState& state,
                                  Player player) const {
    const double goals = terminal(board, state, player);
    if (alpha == 0.0 || Rules::result(state, board) != GameResult::Ongoing) return goals;
    const auto features = CompletionEvaluationModel{}.features(board, state, player);
    return goals + alpha / (1.0 + features[0] / 10.0 + features[1] / 5.0 + features[7]);
}

} // namespace diamond_star
