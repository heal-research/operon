// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#ifndef OPERON_CORE_MODEL_DIGEST_HPP
#define OPERON_CORE_MODEL_DIGEST_HPP

#include <string>

#include "operon/core/tree.hpp"
#include "operon/operon_export.hpp"

namespace Operon {

// SHA-256 (hex) of ModelSerialization(tree): the identity of a model in run records. Trees share a digest exactly
// when their nodes (type, symbol, arity, enabled and optimize flags, ref target, every bit of the coefficient) match
// in order. Linear scaling materialized into the tree is part of the digest.
[[nodiscard]] OPERON_EXPORT auto ModelDigest(Operon::Tree const& tree) -> std::string;

// Canonical text hashed by ModelDigest: a version line, the node count, then one line per node in postfix order,
// `<C|V|R|F> <symbol hash, hex> <arity> <enabled> <optimize> <ref target> <value>`. Values print as the shortest
// double that reads back exactly, so for the same value the text is independent of the build precision.
[[nodiscard]] OPERON_EXPORT auto ModelSerialization(Operon::Tree const& tree) -> std::string;

} // namespace Operon

#endif
