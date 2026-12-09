#pragma once

#include "diamond_star/board.hpp"

namespace diamond_star {

class GameState {
public:
    GameState() = default;
    GameState(Bitboard red, Bitboard green, Player turn,
              RuleVariant variant = RuleVariant::Classic,
              DuelLayout ruleLayout = DuelLayout::Offset,
              std::optional<Player> swapWinner = std::nullopt);

    static GameState initial(const BoardTopology& board,
                             RuleVariant variant = RuleVariant::Classic);

    Player turn() const;
    RuleVariant ruleVariant() const;
    DuelLayout ruleLayout() const;
    std::optional<Player> terminalSwapWinner() const;
    GameState withTurn(Player player) const;
    Bitboard pieces(Player player) const;
    Bitboard occupied() const;
    bool hasPiece(Player player, Cell cell) const;
    bool isOccupied(Cell cell) const;

    bool operator==(const GameState&) const = default;

private:
    Bitboard red_{};
    Bitboard green_{};
    Player turn_{Player::Red};
    RuleVariant ruleVariant_{RuleVariant::Classic};
    DuelLayout ruleLayout_{DuelLayout::Offset};
    std::optional<Player> swapWinner_{};

    friend class Rules;
};

} // namespace diamond_star
