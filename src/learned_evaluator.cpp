#include "diamond_star/learned_evaluator.hpp"

#include "diamond_star/board.hpp"
#include "diamond_star/completion_evaluator.hpp"
#include "diamond_star/move_generator.hpp"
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
#include <system_error>

namespace diamond_star {
namespace {

constexpr std::array<std::string_view, 11> BaseNames{
    "goal_fraction",
    "home_fraction",
    "nearest_goal_distance_sum",
    "nearest_goal_distance_max",
    "missing_goal_outside_distance_sum",
    "goal_depth_sum",
    "opponent_goal_occupancy",
    "best_positive_move_gain",
    "top3_positive_move_gain_mean",
    "goal_entry_destination_count",
    "forward_jump_log_count",
};

std::size_t baseCount(std::string_view profile) {
    if (profile == "geometry") return 7;
    if (profile == "tactical") return 11;
    if (profile == "completion") return CompletionFeatureCount + 4;
    throw std::invalid_argument("Learned evaluation profile must be geometry, tactical or completion");
}

std::vector<Cell> cells(Bitboard mask) {
    std::vector<Cell> result;
    for (std::size_t i = 0; i < BoardTopology::CellCount; ++i) {
        const Cell cell = static_cast<Cell>(i);
        if (contains(mask, cell)) result.push_back(cell);
    }
    return result;
}

int nearestDistance(const BoardTopology& board, Cell from,
                    const std::vector<Cell>& targets) {
    int result = std::numeric_limits<int>::max();
    for (Cell to : targets) result = std::min(result, board.distance(from, to));
    return result;
}

struct GeometryCache {
    std::array<std::vector<Cell>, 2> goals;
    std::array<std::array<int, BoardTopology::CellCount>, 2> nearestGoal{};
    std::array<std::array<int, BoardTopology::CellCount>, 2> goalDepth{};

    explicit GeometryCache(DuelLayout layout) {
        const BoardTopology board(layout);
        for (Player player : {Player::Red, Player::Green}) {
            const auto index = static_cast<std::size_t>(player);
            const Bitboard goal = board.goal(player);
            goals[index] = cells(goal);
            const auto outside = cells(board.boardMask() & ~goal);
            for (std::size_t i = 0; i < BoardTopology::CellCount; ++i) {
                const Cell cell = static_cast<Cell>(i);
                nearestGoal[index][i] = nearestDistance(board, cell, goals[index]);
                if (contains(goal, cell)) {
                    goalDepth[index][i] = nearestDistance(board, cell, outside);
                }
            }
        }
    }
};

const GeometryCache& geometryCache(DuelLayout layout) {
    if (layout == DuelLayout::Offset) {
        static const GeometryCache offset(DuelLayout::Offset);
        return offset;
    }
    static const GeometryCache opposite(DuelLayout::Opposite);
    return opposite;
}

void requireState(const GameState& state, std::string_view profile) {
    if (state.ruleVariant() != RuleVariant::Classic) {
        throw std::invalid_argument("Learned evaluation supports classic rules only");
    }
    if (profile == "completion"
        && (populationCount(state.pieces(Player::Red)) != 10
            || populationCount(state.pieces(Player::Green)) != 10)) {
        throw std::invalid_argument("Learned completion evaluation requires ten pieces per side");
    }
}

std::vector<double> playerFeatures(const BoardTopology& board,
                                   const MoveGenerator& generator,
                                   const GameState& state, Player player,
                                   std::size_t count) {
    const Bitboard own = state.pieces(player);
    const Bitboard goal = board.goal(player);
    const auto& cache = geometryCache(board.duelLayout());
    const auto index = static_cast<std::size_t>(player);
    const auto& goalCells = cache.goals[index];
    const auto& nearestGoal = cache.nearestGoal[index];
    const auto& goalDepth = cache.goalDepth[index];
    const auto outsidePieces = cells(own & ~goal);

    int distanceSum = 0;
    int distanceMax = 0;
    int depthSum = 0;
    for (Cell piece : cells(own)) {
        distanceSum += nearestGoal[piece];
        distanceMax = std::max(distanceMax, nearestGoal[piece]);
        depthSum += goalDepth[piece];
    }
    int missingDistanceSum = 0;
    if (!outsidePieces.empty()) {
        for (Cell target : goalCells) {
            if (!contains(own, target)) {
                missingDistanceSum += nearestDistance(board, target, outsidePieces);
            }
        }
    }

    std::vector<double> result{
        populationCount(own & goal) / 10.0,
        populationCount(own & board.home(player)) / 10.0,
        distanceSum / 120.0,
        distanceMax / 12.0,
        missingDistanceSum / 120.0,
        depthSum / 40.0,
        populationCount(state.pieces(opponent(player)) & goal) / 10.0,
    };
    if (count == 7) return result;

    std::array<int, 3> topGains{};
    Bitboard entries{};
    std::size_t forwardJumps = 0;
    for (const Move& move : generator.generate(state.withTurn(player))) {
        const int gain = nearestGoal[move.from] - nearestGoal[move.to];
        if (gain > 0) {
            int candidate = gain;
            for (int& best : topGains) {
                if (candidate > best) std::swap(candidate, best);
            }
            if (move.type == MoveType::Jump) ++forwardJumps;
        }
        if (!contains(goal, move.from) && contains(goal, move.to)) {
            entries |= bit(move.to);
        }
    }
    result.push_back(topGains[0] / 12.0);
    result.push_back((topGains[0] + topGains[1] + topGains[2]) / 36.0);
    result.push_back(populationCount(entries) / 10.0);
    result.push_back(std::log1p(static_cast<double>(forwardJumps)) / std::log(601.0));
    return result;
}

std::vector<double> completionPlayerFeatures(const BoardTopology& board,
                                             const MoveGenerator& generator,
                                             const GameState& state, Player player) {
    constexpr std::array<double, CompletionFeatureCount> divisors{
        120.0, 12.0, 10.0, 100.0, 10.0, 40.0, 10.0, 10.0,
    };
    const auto raw = CompletionEvaluationModel{}.features(board, state, player);
    std::vector<double> result;
    result.reserve(CompletionFeatureCount + 4);
    for (std::size_t i = 0; i < raw.size(); ++i) result.push_back(raw[i] / divisors[i]);
    const auto tactical = playerFeatures(board, generator, state, player, 11);
    result.insert(result.end(), tactical.begin() + 7, tactical.end());
    return result;
}

void validateVector(const std::vector<double>& values, std::size_t expected,
                    const char* name) {
    if (values.size() != expected) {
        throw std::invalid_argument(std::string(name) + " has an invalid dimension");
    }
    if (!std::all_of(values.begin(), values.end(), [](double value) {
            return std::isfinite(value);
        })) {
        throw std::invalid_argument(std::string(name) + " must contain finite values");
    }
}

std::string readToken(std::istream& input) {
    std::string token;
    if (!(input >> token)) throw std::invalid_argument("Truncated learned evaluation artifact");
    return token;
}

void expect(std::istream& input, std::string_view expected) {
    if (readToken(input) != expected) {
        throw std::invalid_argument("Expected learned evaluation token: " + std::string(expected));
    }
}

template <typename Number>
Number readNumber(std::istream& input) {
    const std::string token = readToken(input);
    std::string_view number = token;
    if (!number.empty() && number.front() == '+') number.remove_prefix(1);
    if (number.empty() || (token.front() == '+' && number.front() == '-')) {
        throw std::invalid_argument("Invalid learned evaluation number: " + token);
    }
    Number value{};
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) {
        throw std::invalid_argument("Invalid learned evaluation number: " + token);
    }
    return value;
}

std::vector<double> readWeights(std::istream& input, const char* name, std::size_t count) {
    expect(input, name);
    if (readNumber<std::size_t>(input) != count) {
        throw std::invalid_argument(std::string(name) + " has an invalid dimension");
    }
    std::vector<double> result(count);
    for (double& value : result) value = readNumber<double>(input);
    return result;
}

long double dot(const std::vector<double>& values, const std::vector<double>& weights) {
    long double result = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        result += static_cast<long double>(values[i]) * static_cast<long double>(weights[i]);
    }
    if (!std::isfinite(result)) throw std::overflow_error("Learned evaluation logit overflow");
    return result;
}

} // namespace

LearnedEvaluationFeatures learnedEvaluationFeatures(
    const BoardTopology& board, const MoveGenerator& generator,
    const GameState& state, std::string_view profile
) {
    requireState(state, profile);
    const std::size_t count = baseCount(profile);
    LearnedEvaluationFeatures result;
    if (profile == "completion") {
        result.baseRed = completionPlayerFeatures(board, generator, state, Player::Red);
        result.baseGreen = completionPlayerFeatures(board, generator, state, Player::Green);
    } else {
        result.baseRed = playerFeatures(board, generator, state, Player::Red, count);
        result.baseGreen = playerFeatures(board, generator, state, Player::Green, count);
    }
    result.odd.resize(2 * count + 1);
    result.even.resize(2 * count + 1);
    const std::size_t homeIndex = profile == "completion" ? 2 : 1;
    const std::size_t goalIndex = profile == "completion" ? 4 : 0;
    const double rhoRed = (1.0 - result.baseRed[homeIndex] + result.baseRed[goalIndex]) / 2.0;
    const double rhoGreen = (1.0 - result.baseGreen[homeIndex] + result.baseGreen[goalIndex]) / 2.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double red = result.baseRed[i];
        const double green = result.baseGreen[i];
        result.odd[i] = red - green;
        result.odd[count + i] = rhoRed * red - rhoGreen * green;
        result.even[i] = (red + green) / 2.0;
        result.even[count + i] = std::abs(red - green);
    }
    result.odd.back() = state.turn() == Player::Red ? 1.0 : -1.0;
    result.even.back() = 1.0;
    return result;
}

std::vector<std::string> LearnedEvaluationModel::baseFeatureNames(std::string_view profile) {
    const std::size_t count = baseCount(profile);
    if (profile == "completion") {
        const auto names = CompletionEvaluationModel::featureNames();
        std::vector<std::string> result(names.begin(), names.end());
        result.insert(result.end(), BaseNames.begin() + 7, BaseNames.end());
        return result;
    }
    return {BaseNames.begin(), BaseNames.begin() + static_cast<std::ptrdiff_t>(count)};
}

void LearnedEvaluationModel::validate() const {
    const std::size_t count = 2 * baseCount(profile) + 1;
    if (horizon <= 0) throw std::invalid_argument("Learned evaluation horizon must be positive");
    if (!std::isfinite(scale) || scale <= 0) {
        throw std::invalid_argument("Learned evaluation scale must be positive and finite");
    }
    validateVector(oddWeights, count, "Odd weights");
    validateVector(evenWeights, count, "Even weights");
}

LearnedEvaluationModel LearnedEvaluationModel::load(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open learned evaluation artifact: " + path.string());
    input.imbue(std::locale::classic());
    expect(input, "DIAMOND_LEARNED_EVAL_V1");
    LearnedEvaluationModel result;
    expect(input, "profile");
    result.profile = readToken(input);
    const std::size_t count = 2 * baseCount(result.profile) + 1;
    expect(input, "horizon");
    result.horizon = readNumber<int>(input);
    expect(input, "scale");
    result.scale = readNumber<double>(input);
    result.oddWeights = readWeights(input, "odd", count);
    result.evenWeights = readWeights(input, "even", count);
    expect(input, "END");
    std::string extra;
    if (input >> extra) throw std::invalid_argument("Excess tokens in learned evaluation artifact");
    if (!input.eof() || input.bad()) throw std::runtime_error("Cannot read learned evaluation artifact");
    result.validate();
    return result;
}

void LearnedEvaluationModel::save(const std::filesystem::path& path) const {
    validate();
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot write learned evaluation artifact: " + path.string());
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "DIAMOND_LEARNED_EVAL_V1\nprofile " << profile
           << "\nhorizon " << horizon << "\nscale " << scale;
    const auto writeWeights = [&](const char* name, const std::vector<double>& weights) {
        output << '\n' << name << ' ' << weights.size();
        for (double weight : weights) output << ' ' << weight;
    };
    writeWeights("odd", oddWeights);
    writeWeights("even", evenWeights);
    output << "\nEND\n";
    output.close();
    if (!output) throw std::runtime_error("Failed to write learned evaluation artifact: " + path.string());
}

LearnedEvaluationFeatures LearnedEvaluationModel::features(
    const BoardTopology& board, const MoveGenerator& generator, const GameState& state
) const {
    return learnedEvaluationFeatures(board, generator, state, profile);
}

std::array<double, 3> LearnedEvaluationModel::probabilities(
    const LearnedEvaluationFeatures& extracted
) const {
    validate();
    validateVector(extracted.odd, oddWeights.size(), "Odd features");
    validateVector(extracted.even, evenWeights.size(), "Even features");
    const long double z = dot(extracted.odd, oddWeights);
    const long double u = dot(extracted.even, evenWeights);
    const long double maximum = std::max({z, -z, u});
    const long double red = std::exp(z - maximum);
    const long double green = std::exp(-z - maximum);
    const long double unresolved = std::exp(u - maximum);
    const long double total = (red + green) + unresolved;
    return {static_cast<double>(red / total), static_cast<double>(green / total),
            static_cast<double>(unresolved / total)};
}

std::array<double, 3> LearnedEvaluationModel::probabilities(
    const BoardTopology& board, const MoveGenerator& generator, const GameState& state
) const {
    return probabilities(features(board, generator, state));
}

double LearnedEvaluationModel::evaluate(
    const BoardTopology& board, const MoveGenerator& generator,
    const GameState& state, Player perspective
) const {
    requireState(state, profile);
    validate();
    if (perspective != Player::Red && perspective != Player::Green) {
        throw std::invalid_argument("Invalid learned evaluation perspective");
    }
    const GameResult result = Rules::result(state, board);
    double redScore;
    if (result == GameResult::RedWin) redScore = 1e6;
    else if (result == GameResult::GreenWin) redScore = -1e6;
    else {
        const auto probability = probabilities(board, generator, state);
        redScore = scale * (probability[0] - probability[1]);
    }
    return perspective == Player::Red ? redScore : -redScore;
}

} // namespace diamond_star
