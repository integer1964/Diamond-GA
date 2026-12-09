#pragma once

#include "diamond_star/evolutionary_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace replanning_inheritance {

struct Telemetry {
    std::size_t hookCalls{};
    std::size_t rootChildren{};
    std::size_t opponentChildren{};
    std::size_t eligibleTailLoci{};
    std::size_t resetTailLoci{};
    std::size_t changedTailLoci{};
    std::size_t priorDrawCalls{};
    std::size_t protectedFirstChecks{};
    std::size_t protectedMutatedChecks{};
    std::size_t protectedOpponentChecks{};
    std::size_t protectedFailures{};
    bool operator==(const Telemetry&) const = default;
};

struct Context {
    bool erase;
    std::mt19937_64 random;
    Telemetry counts{};

    Context(bool eraseInherited, std::uint64_t seed)
        : erase(eraseInherited), random(seed) {}
};

inline thread_local Context* activeContext = nullptr;

class ScopedContext {
public:
    explicit ScopedContext(Context& context) : previous_(activeContext) {
        activeContext = &context;
    }
    ~ScopedContext() { activeContext = previous_; }
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
private:
    Context* previous_;
};

// Called only for ordinary makeChild offspring, after all normal variation.
// The production planner RNG is deliberately not an argument to this function.
inline void intervene(std::vector<std::uint64_t>& genes,
                      const std::vector<bool>& mutated,
                      bool rootPopulation,
                      const diamond_star::EvolutionaryGenePolicy& policy) {
    auto* context = activeContext;
    if (!context) return;
    if (genes.size() != mutated.size() || genes.empty()) {
        throw std::logic_error("Intervention locus mask mismatch");
    }
    auto& counts = context->counts;
    ++counts.hookCalls;
    if (rootPopulation) ++counts.rootChildren;
    else ++counts.opponentChildren;
    const auto before = genes;
    for (std::size_t index = 0; index < genes.size(); ++index) {
        if (rootPopulation && index > 0 && !mutated[index]) {
            ++counts.eligibleTailLoci;
            if (context->erase) {
                genes[index] = diamond_star::randomEvolutionaryGene(policy, context->random);
                ++counts.priorDrawCalls;
                ++counts.resetTailLoci;
                counts.changedTailLoci += genes[index] != before[index];
            }
        }
    }
    for (std::size_t index = 0; index < genes.size(); ++index) {
        bool protectedLocus = false;
        if (!rootPopulation) {
            ++counts.protectedOpponentChecks;
            protectedLocus = true;
        } else {
            if (index == 0) {
                ++counts.protectedFirstChecks;
                protectedLocus = true;
            }
            if (mutated[index]) {
                ++counts.protectedMutatedChecks;
                protectedLocus = true;
            }
        }
        if ((protectedLocus || !context->erase) && genes[index] != before[index]) {
            ++counts.protectedFailures;
            throw std::logic_error("Protected intervention locus changed");
        }
    }
}

// Fixed SplitMix64 finalizer; no arm, state, history, or previous RNG state.
inline std::uint64_t mix(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

enum class Role : std::uint64_t { Focal = 1, Opponent = 2, Intervention = 3 };

inline std::uint64_t decisionSeed(std::uint64_t playSeed, std::size_t ply,
                                  unsigned opponentIndex, Role role) {
    return mix(playSeed ^ mix(0x202610300000ULL + static_cast<std::uint64_t>(role))
               ^ mix(static_cast<std::uint64_t>(ply))
               ^ mix(0x100ULL + opponentIndex));
}

} // namespace replanning_inheritance
