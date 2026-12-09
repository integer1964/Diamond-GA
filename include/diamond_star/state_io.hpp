#pragma once

#include "diamond_star/state.hpp"

#include <string>
#include <string_view>

namespace diamond_star {

std::string stateSpec(const GameState& state);
GameState stateFromSpec(std::string_view spec);
std::string stateSpec(const GameState& state, DuelLayout layout);
GameState stateFromSpec(std::string_view spec, DuelLayout expectedLayout);

} // namespace diamond_star
