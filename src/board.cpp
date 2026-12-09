#include "diamond_star/board.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <queue>
#include <stdexcept>
#include <string_view>

namespace diamond_star {
namespace {

constexpr std::array<std::string_view, BoardTopology::RowCount> Layout{{
    ",,,,,,,,,.",
    ",,,,,,,,.,.",
    ",,,,,,,.,.,.",
    ".,.,.,.,.,.,.,.,.,.",
    ",.,.,.,.,.,.,.,.,.",
    ",,.,.,.,.,.,.,.,.",
    ",,,.,.,.,.,.,.,.",
    ",,.,.,.,.,.,.,.,.",
    ",.,.,.,.,.,.,.,.,.",
    ".,.,.,.,.,.,.,.,.,.",
    ",,,,,,,.,.,.",
    ",,,,,,,,.,.",
    ",,,,,,,,,.",
}};

constexpr std::array<Coord, 6> Directions{{
    {0, -2}, {0, 2},
    {-1, -1}, {-1, 1},
    {1, -1}, {1, 1},
}};

} // namespace

std::string_view duelLayoutName(DuelLayout layout) {
    switch (layout) {
    case DuelLayout::Offset: return "offset";
    case DuelLayout::Opposite: return "opposite";
    }
    throw std::invalid_argument("Unknown duel layout");
}

DuelLayout duelLayoutFromName(std::string_view name) {
    if (name == "offset") return DuelLayout::Offset;
    if (name == "opposite") return DuelLayout::Opposite;
    throw std::invalid_argument("Layout must be offset or opposite");
}

BoardTopology::BoardTopology(DuelLayout layout) : duelLayout_(layout) {
    (void)duelLayoutName(layout);
    for (auto& row : cellByCoord_) {
        row.fill(-1);
    }

    std::size_t nextIndex = 0;
    for (int row = 0; row < RowCount; ++row) {
        const std::string_view line = Layout[row];
        for (int col = 0; col < static_cast<int>(line.size()); ++col) {
            if (line[col] != '.') {
                continue;
            }
            if (nextIndex >= CellCount) {
                throw std::logic_error("Board layout contains too many cells");
            }

            const Cell cell = static_cast<Cell>(nextIndex);
            coordinates_[nextIndex] = {row, col};
            cellByCoord_[row][col] = cell;
            boardMask_ |= bit(cell);
            ++nextIndex;
        }
    }
    if (nextIndex != CellCount) {
        throw std::logic_error("Board layout does not contain 73 cells");
    }

    for (std::size_t fromIndex = 0; fromIndex < CellCount; ++fromIndex) {
        const Cell from = static_cast<Cell>(fromIndex);
        const Coord source = coordinates_[fromIndex];
        for (const Coord direction : Directions) {
            const auto to = cellAt({
                source.row + direction.row,
                source.col + direction.col,
            });
            if (!to || from >= *to) {
                continue;
            }
            neighbors_[from].push_back(*to);
            neighbors_[*to].push_back(from);
            ++edgeCount_;
        }
    }

    for (auto& list : neighbors_) {
        std::sort(list.begin(), list.end());
    }

    for (std::size_t fromIndex = 0; fromIndex < CellCount; ++fromIndex) {
        const Coord source = coordinates_[fromIndex];
        for (const Coord direction : Directions) {
            const auto over = cellAt({
                source.row + direction.row,
                source.col + direction.col,
            });
            const auto to = cellAt({
                source.row + 2 * direction.row,
                source.col + 2 * direction.col,
            });
            if (!over || !to) {
                continue;
            }
            jumps_[fromIndex].push_back({*over, *to});
            ++jumpArcCount_;
        }
        std::sort(
            jumps_[fromIndex].begin(),
            jumps_[fromIndex].end(),
            [](const JumpArc& left, const JumpArc& right) {
                return left.over == right.over
                    ? left.to < right.to
                    : left.over < right.over;
            }
        );
    }

    for (auto& row : distances_) {
        row.fill(-1);
    }
    for (std::size_t sourceIndex = 0; sourceIndex < CellCount; ++sourceIndex) {
        const Cell source = static_cast<Cell>(sourceIndex);
        std::queue<Cell> queue;
        distances_[sourceIndex][sourceIndex] = 0;
        queue.push(source);
        while (!queue.empty()) {
            const Cell current = queue.front();
            queue.pop();
            for (const Cell next : neighbors_[current]) {
                if (distances_[sourceIndex][next] >= 0) {
                    continue;
                }
                distances_[sourceIndex][next] =
                    distances_[sourceIndex][current] + 1;
                queue.push(next);
            }
        }
    }

    const auto addCamp = [this](
        Bitboard& camp,
        std::initializer_list<Coord> coordinates
    ) {
        for (const Coord coordinate : coordinates) {
            const auto cell = cellAt(coordinate);
            if (!cell) {
                throw std::logic_error("A camp contains an invalid cell");
            }
            camp |= bit(*cell);
        }
    };

    // This is the original three-player setup with the lower-right player
    // removed. Red starts at the top; Green starts at the lower-left.
    addCamp(redHome_, {
        {0, 9},
        {1, 8}, {1, 10},
        {2, 7}, {2, 9}, {2, 11},
        {3, 6}, {3, 8}, {3, 10}, {3, 12},
    });
    addCamp(redGoal_, {
        {9, 6}, {9, 8}, {9, 10}, {9, 12},
        {10, 7}, {10, 9}, {10, 11},
        {11, 8}, {11, 10},
        {12, 9},
    });
    addCamp(greenHome_, {
        {6, 3},
        {7, 2}, {7, 4},
        {8, 1}, {8, 3}, {8, 5},
        {9, 0}, {9, 2}, {9, 4}, {9, 6},
    });
    addCamp(greenGoal_, {
        {3, 12}, {3, 14}, {3, 16}, {3, 18},
        {4, 13}, {4, 15}, {4, 17},
        {5, 14}, {5, 16},
        {6, 15},
    });
    addCamp(unusedCamp_, {
        {6, 15},
        {7, 14}, {7, 16},
        {8, 13}, {8, 15}, {8, 17},
        {9, 12}, {9, 14}, {9, 16}, {9, 18},
    });

    if (layout == DuelLayout::Opposite) {
        greenHome_ = redGoal_;
        greenGoal_ = redHome_;
    }

    if (populationCount(redHome_) != 10
        || populationCount(greenHome_) != 10
        || populationCount(redGoal_) != 10
        || populationCount(greenGoal_) != 10
        || any(redHome_ & greenHome_)) {
        throw std::logic_error("The selected camps are inconsistent");
    }
}

DuelLayout BoardTopology::duelLayout() const {
    return duelLayout_;
}

Coord BoardTopology::coord(Cell cell) const {
    if (cell >= CellCount) {
        throw std::out_of_range("Cell index is outside the board");
    }
    return coordinates_[cell];
}

std::optional<Cell> BoardTopology::cellAt(Coord coordinate) const {
    if (coordinate.row < 0 || coordinate.row >= RowCount
        || coordinate.col < 0 || coordinate.col >= ColumnCount) {
        return std::nullopt;
    }
    const int value = cellByCoord_[coordinate.row][coordinate.col];
    return value < 0
        ? std::nullopt
        : std::optional<Cell>{static_cast<Cell>(value)};
}

const std::vector<Cell>& BoardTopology::neighbors(Cell cell) const {
    if (cell >= CellCount) {
        throw std::out_of_range("Cell index is outside the board");
    }
    return neighbors_[cell];
}

const std::vector<JumpArc>& BoardTopology::jumps(Cell cell) const {
    if (cell >= CellCount) {
        throw std::out_of_range("Cell index is outside the board");
    }
    return jumps_[cell];
}

Bitboard BoardTopology::home(Player player) const {
    return player == Player::Red ? redHome_ : greenHome_;
}

Bitboard BoardTopology::goal(Player player) const {
    return player == Player::Red ? redGoal_ : greenGoal_;
}

Bitboard BoardTopology::unusedCamp() const {
    return unusedCamp_;
}

Bitboard BoardTopology::boardMask() const {
    return boardMask_;
}

int BoardTopology::distance(Cell from, Cell to) const {
    if (from >= CellCount || to >= CellCount) {
        throw std::out_of_range("Cell index is outside the board");
    }
    return distances_[from][to];
}

std::size_t BoardTopology::edgeCount() const {
    return edgeCount_;
}

std::size_t BoardTopology::jumpArcCount() const {
    return jumpArcCount_;
}

} // namespace diamond_star
