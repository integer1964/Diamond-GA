#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace diamond_star {

using Cell = std::uint8_t;

enum class Player : std::uint8_t {
    Red,
    Green,
};

enum class RuleVariant : std::uint8_t { Classic, TerminalSwap };

std::string_view ruleVariantName(RuleVariant variant);
RuleVariant ruleVariantFromName(std::string_view name);

struct Coord {
    int row;
    int col;

    bool operator==(const Coord&) const = default;
};

struct Bitboard {
    std::uint64_t low{};
    std::uint64_t high{};

    bool operator==(const Bitboard&) const = default;
};

constexpr Bitboard operator|(Bitboard left, Bitboard right) {
    return {left.low | right.low, left.high | right.high};
}

constexpr Bitboard operator&(Bitboard left, Bitboard right) {
    return {left.low & right.low, left.high & right.high};
}

constexpr Bitboard operator^(Bitboard left, Bitboard right) {
    return {left.low ^ right.low, left.high ^ right.high};
}

constexpr Bitboard operator~(Bitboard value) {
    return {~value.low, ~value.high};
}

constexpr Bitboard& operator|=(Bitboard& left, Bitboard right) {
    left.low |= right.low;
    left.high |= right.high;
    return left;
}

constexpr Bitboard& operator&=(Bitboard& left, Bitboard right) {
    left.low &= right.low;
    left.high &= right.high;
    return left;
}

constexpr Bitboard& operator^=(Bitboard& left, Bitboard right) {
    left.low ^= right.low;
    left.high ^= right.high;
    return left;
}

constexpr Player opponent(Player player) {
    return player == Player::Red ? Player::Green : Player::Red;
}

constexpr Bitboard bit(Cell cell) {
    return cell < 64
        ? Bitboard{std::uint64_t{1} << cell, 0}
        : Bitboard{0, std::uint64_t{1} << (cell - 64)};
}

constexpr bool contains(Bitboard board, Cell cell) {
    return cell < 64
        ? (board.low & (std::uint64_t{1} << cell)) != 0
        : (board.high & (std::uint64_t{1} << (cell - 64))) != 0;
}

constexpr bool any(Bitboard board) {
    return board.low != 0 || board.high != 0;
}

inline int populationCount(Bitboard board) {
    return std::popcount(board.low) + std::popcount(board.high);
}

} // namespace diamond_star
