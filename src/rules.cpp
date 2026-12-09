#include "diamond_star/rules.hpp"

#include <stdexcept>
#include <algorithm>
#include <array>

namespace diamond_star {
namespace {

const BoardTopology& ruleBoard(DuelLayout layout) {
    static const BoardTopology offset(DuelLayout::Offset);
    static const BoardTopology opposite(DuelLayout::Opposite);
    return layout == DuelLayout::Offset ? offset : opposite;
}

void validateSwap(const GameState& state, const Move& move) {
    if (state.ruleVariant() != RuleVariant::TerminalSwap) {
        throw std::invalid_argument("Terminal swap is disabled");
    }
    const auto& board = ruleBoard(state.ruleLayout());
    const Player player = state.turn();
    const Bitboard goal = board.goal(player);
    if (Rules::result(state, board) != GameResult::Ongoing
        || populationCount(state.pieces(player)) != 10
        || populationCount(state.pieces(opponent(player))) != 10
        || populationCount(state.pieces(player) & goal) != 9
        || contains(goal, move.from) || !contains(goal, move.to)
        || !state.hasPiece(opponent(player), move.to)) {
        throw std::invalid_argument("Swap requires nine arrivals and one enemy-blocked target");
    }
    const auto home = board.home(player);
    if (!contains(home, move.from) && contains(home, move.to)) {
        throw std::invalid_argument("Swap mover may not reenter its home");
    }
    std::array<bool, BoardTopology::CellCount> visited{};
    for (const Cell cell : move.path) {
        if (visited[cell]) throw std::invalid_argument("Swap path revisits a cell");
        visited[cell] = true;
    }
    const auto& neighbors = board.neighbors(move.from);
    if (move.path.size() == 2
        && std::find(neighbors.begin(), neighbors.end(), move.to) != neighbors.end()) return;

    // Only the target blocker is removed. The moving source stays frozen.
    const Bitboard occupied = state.occupied() & ~bit(move.to);
    for (std::size_t i = 1; i < move.path.size(); ++i) {
        const Cell from = move.path[i-1], to = move.path[i];
        const auto& arcs = board.jumps(from);
        if (contains(occupied, to)
            || std::none_of(arcs.begin(), arcs.end(), [&](const JumpArc& arc) {
                return arc.to == to && contains(occupied, arc.over);
            })) {
            throw std::invalid_argument("No legal final-entry path after removing the blocker");
        }
    }
}

void validateMoveShape(const Move& move) {
    if (move.type != MoveType::Step && move.type != MoveType::Jump
        && move.type != MoveType::GoalSwap) {
        throw std::invalid_argument("Unknown move type");
    }
    if (move.from >= BoardTopology::CellCount
        || move.to >= BoardTopology::CellCount) {
        throw std::out_of_range("Move endpoint is outside the board");
    }
    if (move.from == move.to) {
        throw std::invalid_argument("Move endpoints must be different");
    }
    if (move.path.size() < 2
        || move.path.front() != move.from
        || move.path.back() != move.to) {
        throw std::invalid_argument("Move path does not match its endpoints");
    }
    if (move.type == MoveType::Step && move.path.size() != 2) {
        throw std::invalid_argument("A step must contain two path cells");
    }
    for (const Cell cell : move.path) {
        if (cell >= BoardTopology::CellCount) {
            throw std::out_of_range("Move path contains an invalid cell");
        }
    }
}

} // namespace

Undo Rules::apply(GameState& state, const Move& move) {
    validateMoveShape(move);
    const Player player = state.turn_;
    if (state.swapWinner_) throw std::invalid_argument("Cannot move after a terminal swap");
    if (state.ruleVariant_ != RuleVariant::Classic
        && result(state, ruleBoard(state.ruleLayout_)) != GameResult::Ongoing) {
        throw std::invalid_argument("Cannot move after completion");
    }
    if (!state.hasPiece(player, move.from)) {
        throw std::invalid_argument("The mover has no piece at the source");
    }
    const bool swapped = move.type == MoveType::GoalSwap;
    if (swapped) validateSwap(state, move);
    if (!swapped && state.isOccupied(move.to)) {
        throw std::invalid_argument("The destination is occupied");
    }

    const auto previousWinner = state.swapWinner_;
    if (swapped) {
        Bitboard& other = player == Player::Red ? state.green_ : state.red_;
        other &= ~bit(move.to);
        other |= bit(move.from);
        state.swapWinner_ = player;
    }

    Bitboard& pieces = player == Player::Red ? state.red_ : state.green_;
    pieces &= ~bit(move.from);
    pieces |= bit(move.to);
    state.turn_ = opponent(player);
    return {player, move.from, move.to, swapped, previousWinner};
}

void Rules::undo(GameState& state, const Undo& undo) {
    if (undo.from >= BoardTopology::CellCount
        || undo.to >= BoardTopology::CellCount) {
        throw std::out_of_range("Undo endpoint is outside the board");
    }
    if (state.turn_ != opponent(undo.previousTurn)) {
        throw std::invalid_argument("Undo does not match the current turn");
    }

    Bitboard& pieces = undo.previousTurn == Player::Red
        ? state.red_
        : state.green_;
    if (!contains(pieces, undo.to)
        || (undo.swapped ? !state.hasPiece(opponent(undo.previousTurn), undo.from)
                         : state.isOccupied(undo.from))) {
        throw std::invalid_argument("Undo does not match the board state");
    }
    if (undo.swapped) {
        if (state.ruleVariant_ != RuleVariant::TerminalSwap
            || state.swapWinner_ != undo.previousTurn) {
            throw std::invalid_argument("Undo does not match the terminal swap");
        }
        Bitboard& other = undo.previousTurn == Player::Red ? state.green_ : state.red_;
        other &= ~bit(undo.from);
        other |= bit(undo.to);
    } else if (state.swapWinner_) {
        throw std::invalid_argument("Terminal swap requires a swap undo");
    }

    pieces &= ~bit(undo.to);
    pieces |= bit(undo.from);
    state.turn_ = undo.previousTurn;
    state.swapWinner_ = undo.previousSwapWinner;
}

bool Rules::hasWon(
    const GameState& state,
    Player player,
    const BoardTopology& board
) {
    if (state.ruleVariant() != RuleVariant::Classic
        && state.ruleLayout() != board.duelLayout()) {
        throw std::invalid_argument("Rule state and board layout do not match");
    }
    if (state.terminalSwapWinner()) return state.terminalSwapWinner() == player;
    const Bitboard goal = board.goal(player);
    return (state.pieces(player) & goal) == goal;
}

GameResult Rules::result(
    const GameState& state,
    const BoardTopology& board
) {
    if (hasWon(state, Player::Red, board)) {
        return GameResult::RedWin;
    }
    if (hasWon(state, Player::Green, board)) {
        return GameResult::GreenWin;
    }
    return GameResult::Ongoing;
}

} // namespace diamond_star
