#pragma once

#include "diamond_star/types.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace diamond_star {

enum class DuelLayout { Offset, Opposite };

std::string_view duelLayoutName(DuelLayout layout);
DuelLayout duelLayoutFromName(std::string_view name);

struct JumpArc {
    Cell over;
    Cell to;

    bool operator==(const JumpArc&) const = default;
};

class BoardTopology {
public:
    static constexpr std::size_t CellCount = 73;
    static constexpr int RowCount = 13;
    static constexpr int ColumnCount = 19;

    explicit BoardTopology(DuelLayout layout = DuelLayout::Offset);

    DuelLayout duelLayout() const;

    Coord coord(Cell cell) const;
    std::optional<Cell> cellAt(Coord coord) const;
    const std::vector<Cell>& neighbors(Cell cell) const;
    const std::vector<JumpArc>& jumps(Cell cell) const;

    Bitboard home(Player player) const;
    Bitboard goal(Player player) const;
    Bitboard unusedCamp() const;
    Bitboard boardMask() const;

    int distance(Cell from, Cell to) const;
    std::size_t edgeCount() const;
    std::size_t jumpArcCount() const;

private:
    DuelLayout duelLayout_;
    std::array<Coord, CellCount> coordinates_{};
    std::array<std::array<int, ColumnCount>, RowCount> cellByCoord_{};
    std::array<std::vector<Cell>, CellCount> neighbors_{};
    std::array<std::vector<JumpArc>, CellCount> jumps_{};
    std::array<std::array<int, CellCount>, CellCount> distances_{};

    Bitboard redHome_{};
    Bitboard greenHome_{};
    Bitboard redGoal_{};
    Bitboard greenGoal_{};
    Bitboard unusedCamp_{};
    Bitboard boardMask_{};
    std::size_t edgeCount_{};
    std::size_t jumpArcCount_{};
};

} // namespace diamond_star
