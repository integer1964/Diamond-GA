#include "diamond_star/completion_evaluator.hpp"

#include "diamond_star/board.hpp"
#include "diamond_star/rules.hpp"
#include "diamond_star/state.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <system_error>

namespace diamond_star {
namespace {

constexpr std::size_t PieceCount = 10;
constexpr int Infinity = std::numeric_limits<int>::max() / 4;
using CostMatrix = std::array<std::array<int, PieceCount>, PieceCount>;
using PieceCells = std::array<Cell, PieceCount>;

void validateState(const GameState& state, Player player) {
    if (state.ruleVariant() != RuleVariant::Classic) {
        throw std::invalid_argument("Completion evaluation supports classic rules only");
    }
    if (player != Player::Red && player != Player::Green) {
        throw std::invalid_argument("Invalid completion evaluation player");
    }
    if (populationCount(state.pieces(Player::Red)) != PieceCount
        || populationCount(state.pieces(Player::Green)) != PieceCount) {
        throw std::invalid_argument("Completion evaluation requires ten pieces per side");
    }
}

template <std::size_t Count>
std::array<Cell, Count> cellsIn(Bitboard mask) {
    std::array<Cell, Count> result{};
    std::size_t next = 0;
    for (std::size_t i = 0; i < BoardTopology::CellCount; ++i) {
        const auto cell = static_cast<Cell>(i);
        if (contains(mask, cell)) result[next++] = cell;
    }
    return result;
}

struct GeometryCache {
    std::array<std::array<int, BoardTopology::CellCount>, BoardTopology::CellCount> distances{};
    std::array<PieceCells, 2> goals{};
    std::array<std::array<int, BoardTopology::CellCount>, 2> goalDepths{};
    std::array<Bitboard, 2> homeMasks{};
    std::array<Bitboard, 2> goalMasks{};
    std::array<Bitboard, BoardTopology::CellCount> neighborMasks{};
    std::array<std::array<JumpArc, 6>, BoardTopology::CellCount> jumps{};
    std::array<std::size_t, BoardTopology::CellCount> jumpCounts{};

    explicit GeometryCache(const BoardTopology& board) {
        for (std::size_t from = 0; from < BoardTopology::CellCount; ++from) {
            const auto cell = static_cast<Cell>(from);
            for (Cell to : board.neighbors(cell)) neighborMasks[from] |= bit(to);
            const auto& arcs = board.jumps(cell);
            if (arcs.size() > jumps[from].size()) {
                throw std::logic_error("Completion geometry exceeds six jump directions");
            }
            std::copy(arcs.begin(), arcs.end(), jumps[from].begin());
            jumpCounts[from] = arcs.size();
            for (std::size_t to = 0; to < BoardTopology::CellCount; ++to) {
                distances[from][to] = board.distance(static_cast<Cell>(from), static_cast<Cell>(to));
            }
        }
        for (Player player : {Player::Red, Player::Green}) {
            const auto index = static_cast<std::size_t>(player);
            homeMasks[index] = board.home(player);
            const Bitboard goal = board.goal(player);
            goalMasks[index] = goal;
            goals[index] = cellsIn<PieceCount>(goal);
            for (Cell cell : goals[index]) {
                int depth = Infinity;
                for (std::size_t outside = 0; outside < BoardTopology::CellCount; ++outside) {
                    if (!contains(goal, static_cast<Cell>(outside))) {
                        depth = std::min(depth, distances[cell][outside]);
                    }
                }
                goalDepths[index][cell] = depth;
            }
        }
    }
};

const GeometryCache& geometryCache(const BoardTopology& board) {
    switch (board.duelLayout()) {
    case DuelLayout::Offset: {
        static const GeometryCache offset(board);
        return offset;
    }
    case DuelLayout::Opposite: {
        static const GeometryCache opposite(board);
        return opposite;
    }
    }
    throw std::invalid_argument("Unknown completion evaluation layout");
}

int minimumAssignmentSum(const CostMatrix& costs) {
    // One-indexed Hungarian potentials; column zero roots each augmenting path.
    std::array<int, PieceCount + 1> rowPotential{}, columnPotential{};
    std::array<std::size_t, PieceCount + 1> owner{}, previous{};
    for (std::size_t row = 1; row <= PieceCount; ++row) {
        owner[0] = row;
        std::size_t column = 0;
        std::array<int, PieceCount + 1> slack;
        slack.fill(Infinity);
        std::array<bool, PieceCount + 1> used{};
        do {
            used[column] = true;
            const std::size_t currentRow = owner[column];
            int delta = Infinity;
            std::size_t nextColumn = 0;
            for (std::size_t next = 1; next <= PieceCount; ++next) {
                if (used[next]) continue;
                const int reduced = costs[currentRow - 1][next - 1]
                    - rowPotential[currentRow] - columnPotential[next];
                if (reduced < slack[next]) {
                    slack[next] = reduced;
                    previous[next] = column;
                }
                if (slack[next] < delta) {
                    delta = slack[next];
                    nextColumn = next;
                }
            }
            for (std::size_t next = 0; next <= PieceCount; ++next) {
                if (used[next]) {
                    rowPotential[owner[next]] += delta;
                    columnPotential[next] -= delta;
                } else {
                    slack[next] -= delta;
                }
            }
            column = nextColumn;
        } while (owner[column] != 0);
        do {
            const std::size_t next = previous[column];
            owner[column] = owner[next];
            column = next;
        } while (column != 0);
    }
    return -columnPotential[0];
}

bool augment(const CostMatrix& costs, int threshold, std::size_t row,
             std::array<int, PieceCount>& owner, std::array<bool, PieceCount>& visited) {
    for (std::size_t column = 0; column < PieceCount; ++column) {
        if (visited[column] || costs[row][column] > threshold) continue;
        visited[column] = true;
        if (owner[column] < 0
            || augment(costs, threshold, static_cast<std::size_t>(owner[column]), owner, visited)) {
            owner[column] = static_cast<int>(row);
            return true;
        }
    }
    return false;
}

bool hasPerfectMatching(const CostMatrix& costs, int threshold) {
    std::array<int, PieceCount> owner;
    owner.fill(-1);
    for (std::size_t row = 0; row < PieceCount; ++row) {
        std::array<bool, PieceCount> visited{};
        if (!augment(costs, threshold, row, owner, visited)) return false;
    }
    return true;
}

int minimumBottleneck(const CostMatrix& costs) {
    int lower = 0, upper = 0;
    for (const auto& row : costs) {
        lower = std::max(lower, *std::min_element(row.begin(), row.end()));
        upper = std::max(upper, *std::max_element(row.begin(), row.end()));
    }
    for (std::size_t column = 0; column < PieceCount; ++column) {
        int nearest = Infinity;
        for (const auto& row : costs) nearest = std::min(nearest, row[column]);
        lower = std::max(lower, nearest);
    }
    while (lower < upper) {
        const int middle = lower + (upper - lower) / 2;
        if (hasPerfectMatching(costs, middle)) upper = middle;
        else lower = middle + 1;
    }
    return lower;
}

bool hasLegalEndpoint(const GeometryCache& cache, Bitboard occupied, Bitboard home, Cell from) {
    Bitboard endpoints = ~occupied;
    if (!contains(home, from)) endpoints &= ~home;
    if (any(cache.neighborMasks[from] & endpoints)) return true;

    const Bitboard supports = occupied & ~bit(from);
    Bitboard visited = bit(from);
    std::array<Cell, BoardTopology::CellCount> queue{};
    std::size_t head = 0, tail = 0;
    queue[tail++] = from;
    while (head < tail) {
        const Cell current = queue[head++];
        for (std::size_t i = 0; i < cache.jumpCounts[current]; ++i) {
            const JumpArc arc = cache.jumps[current][i];
            if (!contains(supports, arc.over) || contains(occupied, arc.to)
                || contains(visited, arc.to)) continue;
            if (contains(endpoints, arc.to)) return true;
            // A forbidden home endpoint remains a legal intermediate vertex.
            visited |= bit(arc.to);
            queue[tail++] = arc.to;
        }
    }
    return false;
}

CompletionFeatures playerFeatures(const GeometryCache& cache, const GameState& state,
                                  const std::array<Cell, 2 * PieceCount>& occupied,
                                  Player player) {
    const auto index = static_cast<std::size_t>(player);
    const Bitboard own = state.pieces(player);
    const Bitboard goal = cache.goalMasks[index];
    const PieceCells pieces = cellsIn<PieceCount>(own);
    CostMatrix costs{};
    int isolation = 0, depth = 0, immobile = 0;
    for (std::size_t row = 0; row < PieceCount; ++row) {
        const Cell piece = pieces[row];
        const auto& distances = cache.distances[piece];
        for (std::size_t column = 0; column < PieceCount; ++column) {
            costs[row][column] = distances[cache.goals[index][column]];
        }
        depth += cache.goalDepths[index][piece];
        if (contains(goal, piece)) continue;
        if (!hasLegalEndpoint(cache, state.occupied(), cache.homeMasks[index], piece)) ++immobile;
        int nearest = Infinity;
        for (Cell other : occupied) {
            if (other == piece) continue;
            nearest = std::min(nearest, distances[other]);
            if (nearest <= 2) break;
        }
        isolation += std::max(0, nearest - 2);
    }
    return {
        static_cast<double>(minimumAssignmentSum(costs)),
        static_cast<double>(minimumBottleneck(costs)),
        static_cast<double>(populationCount(own & cache.homeMasks[index])),
        static_cast<double>(isolation),
        static_cast<double>(populationCount(own & goal)),
        static_cast<double>(depth),
        static_cast<double>(populationCount(state.pieces(opponent(player)) & goal)),
        static_cast<double>(immobile),
    };
}

std::string readToken(std::istream& input) {
    std::string token;
    if (!(input >> token)) {
        if (input.bad()) throw std::runtime_error("Cannot read completion evaluation artifact");
        throw std::invalid_argument("Truncated completion evaluation artifact");
    }
    return token;
}

void expect(std::istream& input, std::string_view expected) {
    if (readToken(input) != expected) {
        throw std::invalid_argument("Expected completion evaluation token: " + std::string(expected));
    }
}

template <typename Number>
Number readNumber(std::istream& input) {
    const std::string token = readToken(input);
    std::string_view number = token;
    if (!number.empty() && number.front() == '+') number.remove_prefix(1);
    if (number.empty() || (token.front() == '+' && number.front() == '-')) {
        throw std::invalid_argument("Invalid completion evaluation number");
    }
    Number value{};
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) {
        throw std::invalid_argument("Invalid completion evaluation number: " + token);
    }
    return value;
}

} // namespace

std::array<std::string_view, CompletionFeatureCount> CompletionEvaluationModel::featureNames() {
    return {"assignment_distance_sum", "bottleneck_distance", "home_count",
            "isolation_distance_sum", "goal_count", "goal_depth_sum", "enemy_goal_count",
            "immobile_outside_goal_count"};
}

void CompletionEvaluationModel::validate() const {
    bool positive = false;
    for (double weight : weights) {
        if (!std::isfinite(weight) || weight < 0) {
            throw std::invalid_argument("Completion weights must be finite and nonnegative");
        }
        positive = positive || weight > 0;
    }
    if (!positive) throw std::invalid_argument("Completion weights must not all be zero");
}

CompletionEvaluationModel CompletionEvaluationModel::load(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open completion evaluation artifact: " + path.string());
    input.imbue(std::locale::classic());
    expect(input, "DIAMOND_COMPLETION_EVAL_V1");
    expect(input, "weights");
    if (readNumber<std::size_t>(input) != CompletionFeatureCount) {
        throw std::invalid_argument("Completion weights have an invalid dimension");
    }
    CompletionEvaluationModel result;
    for (double& weight : result.weights) weight = readNumber<double>(input);
    expect(input, "END");
    std::string extra;
    if (input >> extra) throw std::invalid_argument("Excess tokens in completion evaluation artifact");
    if (!input.eof() || input.bad()) throw std::runtime_error("Cannot read completion evaluation artifact");
    result.validate();
    return result;
}

void CompletionEvaluationModel::save(const std::filesystem::path& path) const {
    validate();
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot write completion evaluation artifact: " + path.string());
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "DIAMOND_COMPLETION_EVAL_V1\nweights " << CompletionFeatureCount;
    for (double weight : weights) output << ' ' << weight;
    output << "\nEND\n";
    output.close();
    if (!output) throw std::runtime_error("Failed to write completion evaluation artifact: " + path.string());
}

CompletionFeatures CompletionEvaluationModel::features(
    const BoardTopology& board, const GameState& state, Player player
) const {
    validateState(state, player);
    return playerFeatures(geometryCache(board), state, cellsIn<2 * PieceCount>(state.occupied()), player);
}

double CompletionEvaluationModel::evaluate(
    const BoardTopology& board, const GameState& state, Player perspective
) const {
    validateState(state, perspective);
    validate();
    const GameResult result = Rules::result(state, board);
    double redScore;
    if (result == GameResult::RedWin) redScore = 1e6;
    else if (result == GameResult::GreenWin) redScore = -1e6;
    else {
        const auto& cache = geometryCache(board);
        const auto occupied = cellsIn<2 * PieceCount>(state.occupied());
        const auto red = playerFeatures(cache, state, occupied, Player::Red);
        const auto green = playerFeatures(cache, state, occupied, Player::Green);
        long double total = 0;
        for (std::size_t i = 0; i < CompletionFeatureCount; ++i) {
            const int sign = (i == 4 || i == 5) ? 1 : -1;
            total += sign * static_cast<long double>(weights[i]) * (red[i] - green[i]);
        }
        if (!std::isfinite(total) || std::abs(total) > std::numeric_limits<double>::max()) {
            throw std::overflow_error("Completion evaluation score overflow");
        }
        redScore = static_cast<double>(total);
    }
    return perspective == Player::Red ? redScore : -redScore;
}

} // namespace diamond_star
