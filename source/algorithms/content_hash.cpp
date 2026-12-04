// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include "operon/algorithms/content_hash.hpp"

#include <algorithm>
#include <vector>

#include "operon/cache/zobrist.hpp"

namespace Operon {

namespace {
    // splitmix64/boost::hash_combine-style: cheap, no allocation, no table
    // lookups - unlike Tree::Hash()'s combine step, which concatenates children's
    // hashes into a byte buffer and runs a general-purpose streaming hash
    // (Operon::Hasher/XXH64) over it, overkill for folding in one 64-bit value.
    // Internal-only: not part of the public API, just ComputeContentHash's combine step.
    auto MixHash(Operon::Hash a, Operon::Hash b) noexcept -> Operon::Hash
    {
        constexpr Operon::Hash Mul = 0x9E3779B97F4A7C15ULL; // golden-ratio odd constant
        a ^= b + Mul + (a << 6UL) + (a >> 2UL);
        return a;
    }
} // namespace

auto ComputeContentHash(Tree const& tree, Zobrist const& zobrist, ContentHashScratch scratch) noexcept -> Operon::Hash
{
    auto const& nodes = tree.Nodes();
    auto& hashes = scratch.Hashes;
    auto& indices = scratch.Indices;

    if (nodes.empty()) {
        return 0;
    } // matches Tree::HashValue()'s empty-tree convention

    EXPECT(hashes.size() >= nodes.size());
    EXPECT(indices.size() >= nodes.size());

    for (std::size_t i = 0; i < nodes.size(); ++i) {
        auto const& n = nodes[i];

        if (n.IsRef()) {
            // A Ref inherits its target's hash, same as Tree::Hash() (see
            // tree.cpp), so structurally equivalent subexpressions hash
            // identically regardless of whether they're shared via Ref.
            EXPECT(n.RefTo < i); // must be a backward reference
            hashes[i] = hashes[n.RefTo];
            continue;
        }

        // Optimize is masked out: two structurally-identical subtrees that
        // differ only in which leaves are marked optimizable should collide
        // here, since weights are re-fit rather than treated as distinct
        // symbols (unlike Zobrist::ComputeHash's whole-tree role, where
        // Optimize legitimately participates - see zobrist.hpp).
        auto masked = n;
        masked.Optimize = false;
        auto h = zobrist.ComputeHash(masked, /*pos=*/0);

        if (!n.IsLeaf()) {
            auto begin = indices.begin();
            auto end = std::ranges::copy(Tree::Indices(nodes, i), begin).out;
            if (n.IsCommutative()) {
                std::sort(begin, end, [&](auto a_, auto b_) { return hashes[a_] < hashes[b_]; });
            }
            for (auto it = begin; it != end; ++it) {
                h = MixHash(h, hashes[*it]);
            }
        }

        hashes[i] = h;
    }

    return hashes[nodes.size() - 1];
}

auto ComputeContentHash(Tree const& tree, Zobrist const& zobrist) -> Operon::Hash
{
    std::vector<Operon::Hash> hashes(tree.Nodes().size());
    std::vector<std::size_t> indices(tree.Nodes().size());
    return ComputeContentHash(tree, zobrist, ContentHashScratch { .Hashes = hashes, .Indices = indices });
}

} // namespace Operon
