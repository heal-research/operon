// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#ifndef OPERON_CACHE_ZOBRIST_CHECKPOINT_HPP
#define OPERON_CACHE_ZOBRIST_CHECKPOINT_HPP

#include "operon/cache/zobrist.hpp"
#include "operon/core/serialization.hpp"
#include "operon/operon_export.hpp"

namespace Operon::Serialization {

OPERON_EXPORT auto ToCacheCheckpoint(ZobristState const& state) -> CacheCheckpoint;

// Throws std::invalid_argument if CacheProblem reports the arrays as inconsistent.
OPERON_EXPORT auto ToZobristState(CacheCheckpoint const& cache) -> ZobristState;

} // namespace Operon::Serialization

#endif
