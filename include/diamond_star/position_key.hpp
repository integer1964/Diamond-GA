#pragma once

#include "diamond_star/state.hpp"

#include <cstddef>
#include <cstdint>

namespace diamond_star {

struct PositionKey {
    Bitboard red;
    Bitboard green;
    Player turn;
    RuleVariant ruleVariant{RuleVariant::Classic};
    DuelLayout ruleLayout{DuelLayout::Offset};
    std::optional<Player> swapWinner{};

    bool operator==(const PositionKey&) const = default;
};

inline PositionKey positionKey(const GameState& state) {
    return {
        state.pieces(Player::Red),
        state.pieces(Player::Green),
        state.turn(),
        state.ruleVariant(),
        state.ruleLayout(),
        state.terminalSwapWinner(),
    };
}

struct PositionKeyHash {
    std::size_t operator()(const PositionKey& key) const noexcept {
        const auto mix = [](std::uint64_t value) {
            value ^= value >> 30;
            value *= 0xBF58476D1CE4E5B9ULL;
            value ^= value >> 27;
            value *= 0x94D049BB133111EBULL;
            value ^= value >> 31;
            return value;
        };

        std::uint64_t hash = mix(key.red.low);
        hash ^= mix(key.red.high + 0x9E3779B97F4A7C15ULL);
        hash ^= mix(key.green.low + 0xD1B54A32D192ED03ULL);
        hash ^= mix(key.green.high + 0x94D049BB133111EBULL);
        hash ^= key.turn == Player::Red
            ? 0xA24BAED4963EE407ULL
            : 0x9FB21C651E98DF25ULL;
        if (key.ruleVariant != RuleVariant::Classic) {
            hash ^= mix(0x535741505f563100ULL + static_cast<unsigned>(key.ruleLayout));
        }
        if (key.swapWinner) {
            hash ^= mix(0x535741505f57494eULL + static_cast<unsigned>(*key.swapWinner));
        }
        return static_cast<std::size_t>(hash);
    }
};

} // namespace diamond_star
