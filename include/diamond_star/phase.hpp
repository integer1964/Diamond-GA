#pragma once

#include "diamond_star/board.hpp"
#include "diamond_star/state.hpp"

namespace diamond_star {

enum class Phase {
    Opening,
    Middlegame,
    Endgame,
};

struct PhaseRouterConfig {
    int openingMaximumProgress{6};
    int endgameMinimumProgress{16};
    int openingBlendStart{4};
    int openingBlendEnd{8};
    int endgameBlendStart{14};
    int endgameBlendEnd{18};
};

struct PhaseMetrics {
    int pieces{};
    int homePieces{};
    int exitedPieces{};
    int goalPieces{};
    int progress{};
    Phase phase{Phase::Opening};
};

struct PhaseBlend {
    double opening{};
    double middlegame{};
    double endgame{};
};

class PhaseRouter {
public:
    explicit PhaseRouter(
        const BoardTopology& board,
        PhaseRouterConfig config = {}
    );

    PhaseMetrics metrics(const GameState& state, Player player) const;
    Phase phase(const GameState& state, Player player) const;
    PhaseBlend blend(const GameState& state, Player player) const;
    const PhaseRouterConfig& config() const;

private:
    const BoardTopology& board_;
    PhaseRouterConfig config_;
};

const char* phaseName(Phase phase);

} // namespace diamond_star
