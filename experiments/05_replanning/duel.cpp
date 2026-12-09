#include "diamond_star/alpha_beta_agent.hpp"
#include "diamond_star/flat_monte_carlo_agent.hpp"
#include "diamond_star/rhca_model_io.hpp"
#include "diamond_star/rules.hpp"
#include "diamond_star/state_io.hpp"
#include "diamond_star/strategic_rhca_agent.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace diamond_star;
namespace h24pilot { bool own_genetic = true; }
namespace {
void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
int goalDistance(const BoardTopology& board, Cell from, Player p) {
    int best = 100;
    for (std::size_t i=0; i<BoardTopology::CellCount; ++i) {
        const auto cell = static_cast<Cell>(i);
        if (contains(board.goal(p), cell)) best=std::min(best, board.distance(from,cell));
    }
    return best;
}

Move openingMove(const BoardTopology& board, const std::vector<Move>& legal,
                 const GameState& state, std::mt19937_64& rng) {
    std::vector<Move> forward;
    for (const auto& m: legal) {
        if (goalDistance(board,m.path.back(),state.turn()) < goalDistance(board,m.path.front(),state.turn()))
            forward.push_back(m);
    }
    const auto& eligible=forward.empty() ? legal : forward;
    return eligible[std::uniform_int_distribution<std::size_t>(0,eligible.size()-1)(rng)];
}

void logMove(int ply, const char* actor, const Move& m, const GameState& after,
             DuelLayout layout, long long us, const SearchStats& st) {
    std::cout << "{\"kind\":\"move\",\"ply\":" << ply << ",\"actor\":\"" << actor << "\",\"path\":[";
    for (std::size_t i=0;i<m.path.size();++i) std::cout << (i?",":"") << int(m.path[i]);
    std::cout << "],\"after\":\"" << stateSpec(after,layout) << "\",\"us\":" << us
              << ",\"gen\":" << st.generationsCompleted << ",\"own\":" << st.rootGeneticOffspring
              << ",\"opp\":" << st.geneticOffspring-st.rootGeneticOffspring
              << ",\"evals\":" << st.evaluatedStates << "}\n";
}
}

int main(int argc,char** argv) try {
    need(argc==8,"Use: h24_external book|game model layout book_seed ab|fm R|G GG|RG");
    const std::string mode=argv[1], layoutName=argv[3], opponentName=argv[5], seat=argv[6], arm=argv[7];
    need((mode=="book"||mode=="game") && (opponentName=="ab"||opponentName=="fm") &&
         (seat=="R"||seat=="G") && (arm=="GG"||arm=="RG"),"Bad trial specification");
    const auto bookSeed=std::stoull(argv[4]); const auto layout=duelLayoutFromName(layoutName);
    const auto focal=seat=="R"?Player::Red:Player::Green;
    BoardTopology board(layout); MoveGenerator generator(board);
    std::ifstream file(argv[2]); need(file.good(),"Missing phase model");
    const auto model=readRhcaModel(file); need(model.phaseEvaluation.has_value(),"No phase evaluator");
    Evaluator ownEval(board,generator,*model.phaseEvaluation), externalEval(board,generator);
    StrategicRhcaConfig cfg;
    cfg.horizonPlies=24; cfg.populationSize=12; cfg.eliteCount=3; cfg.maximumGenerations=64;
    cfg.rootCandidateLimit=12; cfg.opponentSamples=3; cfg.useFinishAnchors=true;
    need(cfg.useGeneticVariation && cfg.mutationRate==.25 && cfg.riskWeight==.3 &&
         !cfg.useRacePolicies && !cfg.arrivalObjective && !cfg.winProbabilityObjective,"H24 configuration changed");
    h24pilot::own_genetic=arm=="GG";
    StrategicRhcaAgent own(generator,ownEval,cfg);
    AlphaBetaConfig abCfg; abCfg.useLearnedMoveOrdering=true;
    FlatMonteCarloConfig fmCfg; fmCfg.useAdaptiveSampling=true; fmCfg.rolloutUtilityScale=20;
    AlphaBetaAgent ab(generator,externalEval,abCfg);
    FlatMonteCarloAgent fm(generator,externalEval,fmCfg);
    Agent& external=opponentName=="ab"?static_cast<Agent&>(ab):fm;
    std::mt19937_64 bookRng(bookSeed);
    auto state=GameState::initial(board); own.observe(state); external.observe(state);
    std::cout << "{\"kind\":\"start\",\"layout\":\"" << layoutName << "\",\"seed\":" << bookSeed
              << ",\"mode\":\"" << mode << "\",\"opponent\":\"" << opponentName
              << "\",\"seat\":\"" << seat << "\",\"arm\":\"" << arm << "\"}\n";
    int ply=0;
    for (; ply<(mode=="book"?8:500) && Rules::result(state,board)==GameResult::Ongoing;++ply) {
        const auto legal=generator.generate(state); if (legal.empty()) break;
        const bool book=ply<8, isOwn=state.turn()==focal;
        SearchStats st{};
        std::seed_seq key{static_cast<unsigned>(bookSeed),static_cast<unsigned>(bookSeed>>32),
                          static_cast<unsigned>(ply),isOwn?1U:2U,20261125U};
        std::mt19937_64 rng(key);
        const auto start=std::chrono::steady_clock::now();
        const auto m=book?openingMove(board,legal,state,bookRng):
            (isOwn?static_cast<Agent&>(own):external).chooseMove(state,{0,std::chrono::milliseconds(100)},rng,st);
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now()-start).count();
        need(std::find(legal.begin(),legal.end(),m)!=legal.end(),"Illegal native move");
        need(st.rootGeneticOffspring<=st.geneticOffspring &&
             (!isOwn || arm=="GG" || st.rootGeneticOffspring==0),"Reproduction counter mismatch");
        Rules::apply(state,m); own.observe(state); external.observe(state);
        logMove(ply+1,book?"book":isOwn?"focal":"external",m,state,layout,us,st);
    }
    const auto outcome=Rules::result(state,board);
    const auto tag=outcome==GameResult::RedWin?"red":outcome==GameResult::GreenWin?"green":
                   mode=="book"?"book":ply==500?"limit":"no_legal";
    std::cout << "{\"kind\":\"end\",\"plies\":" << ply << ",\"finish\":\"" << tag << "\"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr << e.what() << '\n'; return 1;}
