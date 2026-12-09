#include "diamond_star/phase.hpp"

#include <algorithm>
#include <stdexcept>

namespace diamond_star {
namespace {

double linearFraction(int value, int begin, int end) {
    return std::clamp(
        static_cast<double>(value - begin)
            / static_cast<double>(end - begin),
        0.0,
        1.0
    );
}

} // namespace

PhaseRouter::PhaseRouter(
    const BoardTopology& board,
    PhaseRouterConfig config
)
    : board_(board), config_(config) {
    if (config_.openingMaximumProgress < 0
        || config_.endgameMinimumProgress
            <= config_.openingMaximumProgress
        || config_.openingBlendStart < 0
        || config_.openingBlendEnd <= config_.openingBlendStart
        || config_.endgameBlendStart < config_.openingBlendEnd
        || config_.endgameBlendEnd <= config_.endgameBlendStart) {
        throw std::invalid_argument("Invalid phase-router thresholds");
    }
}

PhaseMetrics PhaseRouter::metrics(
    const GameState& state,
    Player player
) const {
    PhaseMetrics result;
    result.pieces = populationCount(state.pieces(player));
    result.homePieces = populationCount(
        state.pieces(player) & board_.home(player)
    );
    result.exitedPieces = result.pieces - result.homePieces;
    result.goalPieces = populationCount(
        state.pieces(player) & board_.goal(player)
    );
    result.progress = result.exitedPieces + result.goalPieces;
    if (result.progress <= config_.openingMaximumProgress) {
        result.phase = Phase::Opening;
    } else if (result.progress >= config_.endgameMinimumProgress) {
        result.phase = Phase::Endgame;
    } else {
        result.phase = Phase::Middlegame;
    }
    return result;
}

Phase PhaseRouter::phase(const GameState& state, Player player) const {
    return metrics(state, player).phase;
}

PhaseBlend PhaseRouter::blend(
    const GameState& state,
    Player player
) const {
    const int progress = metrics(state, player).progress;
    if (progress <= config_.openingBlendStart) {
        return {1.0, 0.0, 0.0};
    }
    if (progress < config_.openingBlendEnd) {
        const double middle = linearFraction(
            progress,
            config_.openingBlendStart,
            config_.openingBlendEnd
        );
        return {1.0 - middle, middle, 0.0};
    }
    if (progress <= config_.endgameBlendStart) {
        return {0.0, 1.0, 0.0};
    }
    if (progress < config_.endgameBlendEnd) {
        const double endgame = linearFraction(
            progress,
            config_.endgameBlendStart,
            config_.endgameBlendEnd
        );
        return {0.0, 1.0 - endgame, endgame};
    }
    return {0.0, 0.0, 1.0};
}

const PhaseRouterConfig& PhaseRouter::config() const {
    return config_;
}

const char* phaseName(Phase phase) {
    switch (phase) {
    case Phase::Opening:
        return "OPENING";
    case Phase::Middlegame:
        return "MIDDLEGAME";
    case Phase::Endgame:
        return "ENDGAME";
    }
    return "UNKNOWN";
}

} // namespace diamond_star
