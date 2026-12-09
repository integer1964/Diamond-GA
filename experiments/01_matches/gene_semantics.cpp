// Expose the unchanged native decoder in this translation unit, not a reimplementation.
#include "../../src/strategic_rhca_agent.cpp"
#include "diamond_star/rhca_model_io.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
using namespace diamond_star;

int number(std::istream& input, int maximum) {
    std::string text;
    if (!(input >> text)) throw std::invalid_argument("Missing integer");
    int value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0 || value > maximum)
        throw std::invalid_argument("Invalid integer");
    return value;
}

int action(const Move& move) {
    static_assert(BoardTopology::CellCount == 73);
    return static_cast<int>(move.type) * 73 * 73 + move.from * 73 + move.to;
}

void query(std::istream& input, const RhcaModelDefinition& model) {
    std::string layout;
    input >> layout;
    if (layout != "offset" && layout != "opposite")
        throw std::invalid_argument("Invalid layout");
    const BoardTopology board(layout == "offset" ? DuelLayout::Offset : DuelLayout::Opposite);
    const auto turn = static_cast<Player>(number(input, 1));
    Bitboard pieces[2]{}, occupied{};
    for (auto& group : pieces) {
        for (int i = 0; i < 10; ++i) {
            const auto cell = static_cast<Cell>(number(input, 72));
            if (contains(occupied, cell)) throw std::invalid_argument("Overlapping pieces");
            group |= bit(cell);
            occupied |= bit(cell);
        }
    }
    std::string extra;
    if (input >> extra) throw std::invalid_argument("Trailing input");
    const GameState state(pieces[0], pieces[1], turn, RuleVariant::TerminalSwap, board.duelLayout());
    if (Rules::result(state, board) != GameResult::Ongoing)
        throw std::invalid_argument("Terminal query");
    const MoveGenerator generator(board);
    const Evaluator evaluator = model.phaseEvaluation
        ? Evaluator(board, generator, *model.phaseEvaluation)
        : Evaluator(board, generator, model.evaluation);
    const StatePolicyGeometry geometry(board);
    const History history;
    const SearchBudget budget{};
    SearchStats stats{};
    Context context{generator, evaluator, geometry, history, budget, stats,
                    Clock::now(), turn, false, {}, {}};
    const auto& node = context.node(state);
    const auto metrics = evaluator.phaseRouter().metrics(state, turn);
    std::ostringstream output;
    output << "{\"legal\":[";
    for (std::size_t i = 0; i < node.moves.size(); ++i) {
        if (i) output << ',';
        output << action(node.moves[i]);
    }
    output << "],\"ranked\":[";
    for (std::size_t gene = 0; gene < 24 && !node.moves.empty(); ++gene) {
        if (gene) output << ',';
        const auto& rank = node.ranks[gene / Ranks];
        output << action(node.moves[rank[gene % Ranks % rank.size()]]);
    }
    output << "],\"decoded\":[";
    for (std::size_t gene = 0; gene < 24 && !node.moves.empty(); ++gene) {
        if (gene) output << ',';
        const auto& rank = node.ranks[gene / Ranks];
        output << action(node.moves[node.win.value_or(rank[gene % Ranks % rank.size()])]);
    }
    output << "],\"immediate_win\":";
    if (node.win) output << action(node.moves[*node.win]);
    else output << "null";
    output << ",\"phase\":\"" << phaseName(metrics.phase)
           << "\",\"home\":" << metrics.homePieces << ",\"goals\":" << metrics.goalPieces << '}';
    std::cout << output.str() << std::endl;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Supply frozen model path");
        std::ifstream input(std::filesystem::path(reinterpret_cast<const char8_t*>(argv[1])));
        if (!input) throw std::runtime_error("Cannot open model");
        const auto model = diamond_star::readRhcaModel(input);
        for (std::string line; std::getline(std::cin, line);) {
            std::istringstream command(line);
            query(command, model);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
