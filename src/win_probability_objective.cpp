#include "diamond_star/win_probability_objective.hpp"

#include "diamond_star/rules.hpp"

#include <stdexcept>

namespace diamond_star {
namespace {

double terminalUtility(GameResult result, Player player) {
    if (result == GameResult::Ongoing)
        throw std::invalid_argument("Win probability terminal utility requires a finished game");
    return (result == GameResult::RedWin && player == Player::Red)
        || (result == GameResult::GreenWin && player == Player::Green) ? 1000.0 : 0.0;
}

} // namespace

void WinProbabilityObjective::validate() const {
    model.validate();
}

void WinProbabilityObjective::validateState(const GameState& state, Player player) const {
    validate();
    if (state.ruleVariant() != RuleVariant::Classic)
        throw std::invalid_argument("Win probability objective supports classic73duel only");
    if (player != Player::Red && player != Player::Green)
        throw std::invalid_argument("Invalid win probability objective player");
    if (populationCount(state.pieces(Player::Red)) != 10
        || populationCount(state.pieces(Player::Green)) != 10)
        throw std::invalid_argument("Win probability objective requires ten pieces per side");
}

double WinProbabilityObjective::terminal(const BoardTopology& board, const GameState& state,
                                         Player player) const {
    validateState(state, player);
    return terminalUtility(Rules::result(state, board), player);
}

double WinProbabilityObjective::evaluate(const BoardTopology& board, const MoveGenerator& generator,
                                         const GameState& state, Player player) const {
    if (player != Player::Red && player != Player::Green)
        throw std::invalid_argument("Invalid win probability objective player");
    return evaluateBoth(board, generator, state)[player == Player::Red ? 0 : 1];
}

std::array<double, 2> WinProbabilityObjective::evaluateBoth(
    const BoardTopology& board, const MoveGenerator& generator, const GameState& state) const {
    validateState(state, Player::Red);
    const auto result = Rules::result(state, board);
    if (result != GameResult::Ongoing)
        return {terminalUtility(result, Player::Red), terminalUtility(result, Player::Green)};
    const auto probabilities = model.probabilities(board, generator, state);
    return {1000.0 * probabilities[0], 1000.0 * probabilities[1]};
}

} // namespace diamond_star
