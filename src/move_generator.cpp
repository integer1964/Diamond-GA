#include "diamond_star/move_generator.hpp"
#include "diamond_star/rules.hpp"

#include <algorithm>
#include <array>
#include <queue>
#include <stdexcept>

namespace diamond_star {

MoveGenerator::MoveGenerator(const BoardTopology& board)
    : board_(board) {}

std::vector<Move> MoveGenerator::generate(const GameState& state) const {
    std::vector<Move> result;
    const Player player = state.turn();
    const Bitboard home = board_.home(player);

    if (state.ruleVariant() != RuleVariant::Classic) {
        if (state.ruleLayout() != board_.duelLayout()) {
            throw std::invalid_argument("Rule state and board layout do not match");
        }
        if (Rules::result(state, board_) != GameResult::Ongoing) return result;
    }

    for (std::size_t index = 0; index < BoardTopology::CellCount; ++index) {
        const Cell from = static_cast<Cell>(index);
        if (!state.hasPiece(player, from)) {
            continue;
        }
        appendSteps(state, from, home, result);
        appendJumps(state, from, home, result);
    }

    if (state.ruleVariant() == RuleVariant::TerminalSwap
        && populationCount(state.pieces(player)) == 10
        && populationCount(state.pieces(opponent(player))) == 10
        && populationCount(state.pieces(player) & board_.goal(player)) == 9) {
        const Bitboard outside = state.pieces(player) & ~board_.goal(player);
        const Bitboard missing = board_.goal(player) & ~state.pieces(player);
        Cell from{}, to{};
        for (std::size_t i = 0; i < BoardTopology::CellCount; ++i) {
            if (contains(outside, static_cast<Cell>(i))) from = static_cast<Cell>(i);
            if (contains(missing, static_cast<Cell>(i))) to = static_cast<Cell>(i);
        }
        if (state.hasPiece(opponent(player), to)) {
            const GameState reduced(state.pieces(Player::Red) & ~(player == Player::Green ? bit(to) : Bitboard{}),
                                    state.pieces(Player::Green) & ~(player == Player::Red ? bit(to) : Bitboard{}),
                                    player);
            std::vector<Move> entries;
            appendSteps(reduced, from, home, entries);
            appendJumps(reduced, from, home, entries);
            const auto found = std::find_if(entries.begin(), entries.end(),
                [to](const Move& move) { return move.to == to; });
            if (found != entries.end()) {
                result.push_back({from, to, MoveType::GoalSwap, found->path});
            }
        }
    }

    std::sort(
        result.begin(), result.end(),
        [](const Move& left, const Move& right) {
            if (left.from != right.from) {
                return left.from < right.from;
            }
            if (left.type != right.type) {
                return left.type < right.type;
            }
            return left.to < right.to;
        }
    );
    return result;
}

void MoveGenerator::appendSteps(
    const GameState& state,
    Cell from,
    Bitboard home,
    std::vector<Move>& result
) const {
    const bool hasLeftHome = !contains(home, from);
    for (const Cell to : board_.neighbors(from)) {
        if (state.isOccupied(to)) {
            continue;
        }
        if (hasLeftHome && contains(home, to)) {
            continue;
        }
        result.push_back({from, to, MoveType::Step, {from, to}});
    }
}

void MoveGenerator::appendJumps(
    const GameState& state,
    Cell from,
    Bitboard home,
    std::vector<Move>& result
) const {
    const bool hasLeftHome = !contains(home, from);
    std::array<bool, BoardTopology::CellCount> visited{};
    std::array<int, BoardTopology::CellCount> parent{};
    parent.fill(-1);

    std::queue<Cell> queue;
    visited[from] = true;
    queue.push(from);

    // Occupancy is intentionally frozen at the position before the turn.
    while (!queue.empty()) {
        const Cell current = queue.front();
        queue.pop();

        for (const JumpArc arc : board_.jumps(current)) {
            if (!state.isOccupied(arc.over)
                || state.isOccupied(arc.to)
                || visited[arc.to]) {
                continue;
            }

            visited[arc.to] = true;
            parent[arc.to] = current;
            queue.push(arc.to);

            std::vector<Cell> path;
            Cell cursor = arc.to;
            while (true) {
                path.push_back(cursor);
                if (cursor == from) {
                    break;
                }
                const int previous = parent[cursor];
                if (previous < 0) {
                    throw std::logic_error("Jump path has no predecessor");
                }
                cursor = static_cast<Cell>(previous);
            }
            std::reverse(path.begin(), path.end());

            // A jump may pass through home. Only its final cell is restricted.
            if (!hasLeftHome || !contains(home, arc.to)) {
                result.push_back({from, arc.to, MoveType::Jump, std::move(path)});
            }
        }
    }
}

} // namespace diamond_star
