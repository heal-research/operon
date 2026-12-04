// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include "operon/cache/zobrist_checkpoint.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace Operon::Serialization {

auto ToCacheCheckpoint(ZobristState const& state) -> CacheCheckpoint
{
    CacheCheckpoint cache;
    cache.TableFingerprint = state.TableFingerprint;
    cache.Clock = state.Clock;
    cache.MaxAge = state.MaxAge;
    cache.Visibility = static_cast<uint8_t>(state.Visibility);
    cache.Keys.reserve(state.Entries.size());
    cache.InsertGenerations.reserve(state.Entries.size());
    cache.Lengths.reserve(state.Entries.size());
    for (auto const& entry : state.Entries) {
        cache.Keys.push_back(entry.Key);
        cache.InsertGenerations.push_back(entry.InsertGeneration);
        if (entry.Value.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::length_error("a cache entry has more fitness values than a checkpoint can store");
        }
        cache.Lengths.push_back(static_cast<uint32_t>(entry.Value.size()));
        cache.Values.insert(cache.Values.end(), entry.Value.begin(), entry.Value.end());
    }
    return cache;
}

auto ToZobristState(CacheCheckpoint const& cache) -> ZobristState
{
    if (auto const problem = CacheProblem(cache); !problem.empty()) {
        throw std::invalid_argument(problem);
    }
    ZobristState state;
    state.TableFingerprint = cache.TableFingerprint;
    state.Clock = cache.Clock;
    state.MaxAge = static_cast<std::size_t>(cache.MaxAge);
    state.Visibility = static_cast<CacheVisibility>(cache.Visibility);
    state.Entries.reserve(cache.Keys.size());
    std::size_t offset = 0; // within bounds: the lengths were checked to add up to Values.size()
    for (std::size_t i = 0; i < cache.Keys.size(); ++i) {
        auto const first = cache.Values.begin() + static_cast<std::ptrdiff_t>(offset);
        offset += cache.Lengths[i];
        state.Entries.push_back({ .Key = static_cast<Operon::Hash>(cache.Keys[i]),
            .InsertGeneration = cache.InsertGenerations[i],
            .Value
            = Operon::Vector<Operon::Scalar>(first, cache.Values.begin() + static_cast<std::ptrdiff_t>(offset)) });
    }
    return state;
}

} // namespace Operon::Serialization
