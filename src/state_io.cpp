#include "diamond_star/state_io.hpp"

#include <array>
#include <charconv>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace diamond_star {
namespace {

std::uint64_t parseHex(std::string_view text) {
    std::uint64_t value{};
    const auto [position, error] = std::from_chars(
        text.data(), text.data() + text.size(), value, 16
    );
    if (error != std::errc{} || position != text.data() + text.size()) {
        throw std::invalid_argument("Invalid hexadecimal state field");
    }
    return value;
}

template<std::size_t N>
std::array<std::string_view, N> splitFields(std::string_view text) {
    std::array<std::string_view, N> fields{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto separator = text.find(':');
        if (i + 1 == N) {
            if (separator != std::string_view::npos) {
                throw std::invalid_argument("State specification has extra fields");
            }
            fields[i] = text;
        } else {
            if (separator == std::string_view::npos) {
                throw std::invalid_argument("State specification is incomplete");
            }
            fields[i] = text.substr(0, separator);
            text.remove_prefix(separator + 1);
        }
    }
    return fields;
}

} // namespace

std::string stateSpec(const GameState& state) {
    const Bitboard red = state.pieces(Player::Red);
    const Bitboard green = state.pieces(Player::Green);
    std::ostringstream output;
    if (state.ruleVariant() == RuleVariant::Classic) {
        output << "ds1:";
    } else {
        output << "ds3:" << duelLayoutName(state.ruleLayout()) << ':'
               << ruleVariantName(state.ruleVariant()) << ':';
    }
    output << std::hex << std::setfill('0')
           << std::setw(16) << red.low << ':'
           << std::setw(16) << red.high << ':'
           << std::setw(16) << green.low << ':'
           << std::setw(16) << green.high << ':'
           << (state.turn() == Player::Red ? 'R' : 'G');
    if (state.ruleVariant() != RuleVariant::Classic) {
        output << ':' << (state.terminalSwapWinner()
            ? (*state.terminalSwapWinner() == Player::Red ? 'R' : 'G') : '-');
    }
    return output.str();
}

GameState stateFromSpec(std::string_view spec) {
    if (spec.starts_with("ds3:")) {
        const auto fields = splitFields<8>(spec.substr(4));
        const auto layout = duelLayoutFromName(fields[0]);
        const auto variant = ruleVariantFromName(fields[1]);
        if (variant == RuleVariant::Classic
            || (fields[6] != "R" && fields[6] != "G")
            || (fields[7] != "-" && fields[7] != "R" && fields[7] != "G")) {
            throw std::invalid_argument("Invalid versioned rule-state metadata");
        }
        std::optional<Player> winner;
        if (fields[7] != "-") winner = fields[7] == "R" ? Player::Red : Player::Green;
        return {{parseHex(fields[2]), parseHex(fields[3])},
                {parseHex(fields[4]), parseHex(fields[5])},
                fields[6] == "R" ? Player::Red : Player::Green,
                variant, layout, winner};
    }
    constexpr std::string_view Prefix = "ds1:";
    if (!spec.starts_with(Prefix)) {
        throw std::invalid_argument("State specification must start with ds1:");
    }
    spec.remove_prefix(Prefix.size());

    std::array<std::string_view, 5> fields{};
    for (std::size_t index = 0; index < fields.size(); ++index) {
        const std::size_t separator = spec.find(':');
        if (index + 1 == fields.size()) {
            if (separator != std::string_view::npos) {
                throw std::invalid_argument("State specification has extra fields");
            }
            fields[index] = spec;
            break;
        }
        if (separator == std::string_view::npos) {
            throw std::invalid_argument("State specification is incomplete");
        }
        fields[index] = spec.substr(0, separator);
        spec.remove_prefix(separator + 1);
    }
    if (fields[4] != "R" && fields[4] != "G") {
        throw std::invalid_argument("State turn must be R or G");
    }
    return GameState{
        {parseHex(fields[0]), parseHex(fields[1])},
        {parseHex(fields[2]), parseHex(fields[3])},
        fields[4] == "R" ? Player::Red : Player::Green,
    };
}

std::string stateSpec(const GameState& state, DuelLayout layout) {
    if (state.ruleVariant() != RuleVariant::Classic) {
        if (state.ruleLayout() != layout) {
            throw std::invalid_argument("Rule state and requested layout do not match");
        }
        return stateSpec(state);
    }
    const std::string legacy = stateSpec(state);
    if (layout == DuelLayout::Offset) return legacy;
    return "ds2:" + std::string(duelLayoutName(layout)) + ':' + legacy.substr(4);
}

GameState stateFromSpec(std::string_view spec, DuelLayout expectedLayout) {
    if (spec.starts_with("ds3:")) {
        const auto state = stateFromSpec(spec);
        if (state.ruleLayout() != expectedLayout) {
            throw std::invalid_argument("Rule state and selected board layout do not match");
        }
        return state;
    }
    if (spec.starts_with("ds1:")) {
        if (expectedLayout != DuelLayout::Offset) {
            throw std::invalid_argument("Legacy ds1 states belong to the offset layout");
        }
        return stateFromSpec(spec);
    }
    if (!spec.starts_with("ds2:")) {
        throw std::invalid_argument("State specification must start with ds1: or ds2:");
    }
    spec.remove_prefix(4);
    const std::size_t separator = spec.find(':');
    if (separator == std::string_view::npos) {
        throw std::invalid_argument("Layout-tagged state is incomplete");
    }
    if (duelLayoutFromName(spec.substr(0, separator)) != expectedLayout) {
        throw std::invalid_argument("State layout does not match the selected board layout");
    }
    return stateFromSpec("ds1:" + std::string(spec.substr(separator + 1)));
}

} // namespace diamond_star
