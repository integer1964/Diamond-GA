#pragma once

#include "diamond_star/types.hpp"

#include <vector>

namespace diamond_star {

enum class MoveType : std::uint8_t {
    Step,
    Jump,
    GoalSwap,
};

struct Move {
    Cell from;
    Cell to;
    MoveType type;
    std::vector<Cell> path;

    bool operator==(const Move&) const = default;
};

} // namespace diamond_star
