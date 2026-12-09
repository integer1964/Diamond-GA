#include "diamond_star/state.hpp"

#include <stdexcept>

namespace diamond_star {
namespace {

constexpr Bitboard ValidMask{
    ~std::uint64_t{0},
    (std::uint64_t{1} << (BoardTopology::CellCount - 64)) - 1,
};

void validateCell(Cell cell) {
    if (cell >= BoardTopology::CellCount) {
        throw std::out_of_range("Cell index is outside the board");
    }
}

const BoardTopology& ruleBoard(DuelLayout layout) {
    static const BoardTopology offset(DuelLayout::Offset);
    static const BoardTopology opposite(DuelLayout::Opposite);
    return layout == DuelLayout::Offset ? offset : opposite;
}

} // namespace

std::string_view ruleVariantName(RuleVariant variant) {
    switch (variant) {
    case RuleVariant::Classic: return "classic";
    case RuleVariant::TerminalSwap: return "terminal-swap-v1";
    }
    throw std::invalid_argument("Unknown rule variant");
}

RuleVariant ruleVariantFromName(std::string_view name) {
    if (name == "classic") return RuleVariant::Classic;
    if (name == "terminal-swap-v1") return RuleVariant::TerminalSwap;
    throw std::invalid_argument("Unknown rule variant");
}

GameState::GameState(Bitboard red, Bitboard green, Player turn,
                     RuleVariant variant, DuelLayout ruleLayout,
                     std::optional<Player> swapWinner)
    : red_(red), green_(green), turn_(turn), ruleVariant_(variant),
      ruleLayout_(variant == RuleVariant::Classic ? DuelLayout::Offset : ruleLayout),
      swapWinner_(swapWinner) {
    (void)ruleVariantName(variant);
    if ((turn != Player::Red && turn != Player::Green)
        || (ruleLayout != DuelLayout::Offset && ruleLayout != DuelLayout::Opposite)) {
        throw std::invalid_argument("Invalid turn or rule layout");
    }
    if (any(red_ & green_)) {
        throw std::invalid_argument("Red and green pieces overlap");
    }
    if (any((red_ | green_) & ~ValidMask)) {
        throw std::invalid_argument("A piece is outside the 73-cell board");
    }
    if (swapWinner_) {
        if (variant != RuleVariant::TerminalSwap
            || (*swapWinner_ != Player::Red && *swapWinner_ != Player::Green)
            || turn != opponent(*swapWinner_)) {
            throw std::invalid_argument("Invalid terminal swap winner");
        }
        const auto& board = ruleBoard(ruleLayout_);
        if (populationCount(red_) != 10 || populationCount(green_) != 10
            || pieces(*swapWinner_) != board.goal(*swapWinner_)) {
            throw std::invalid_argument("Swap winner must have completed its goal");
        }
    } else if (variant == RuleVariant::TerminalSwap) {
        const auto& board = ruleBoard(ruleLayout_);
        if (pieces(Player::Red) == board.goal(Player::Red)
            && pieces(Player::Green) == board.goal(Player::Green)) {
            throw std::invalid_argument("Simultaneous completion needs an explicit swap winner");
        }
    }
}

GameState GameState::initial(const BoardTopology& board, RuleVariant variant) {
    return {board.home(Player::Red), board.home(Player::Green), Player::Red,
            variant, board.duelLayout()};
}

Player GameState::turn() const {
    return turn_;
}

RuleVariant GameState::ruleVariant() const { return ruleVariant_; }
DuelLayout GameState::ruleLayout() const { return ruleLayout_; }
std::optional<Player> GameState::terminalSwapWinner() const { return swapWinner_; }

GameState GameState::withTurn(Player player) const {
    if (player != Player::Red && player != Player::Green) {
        throw std::invalid_argument("Invalid turn");
    }
    if (swapWinner_ && player != turn_) {
        throw std::invalid_argument("Cannot change the turn after a terminal swap");
    }
    GameState copy = *this;
    copy.turn_ = player;
    return copy;
}

Bitboard GameState::pieces(Player player) const {
    return player == Player::Red ? red_ : green_;
}

Bitboard GameState::occupied() const {
    return red_ | green_;
}

bool GameState::hasPiece(Player player, Cell cell) const {
    validateCell(cell);
    return contains(pieces(player), cell);
}

bool GameState::isOccupied(Cell cell) const {
    validateCell(cell);
    return contains(occupied(), cell);
}

} // namespace diamond_star
