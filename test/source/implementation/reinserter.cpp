// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <random>
#include <vector>

#include "operon/core/individual.hpp"
#include "operon/operators/reinserter.hpp"

namespace Operon::Test {

namespace {
    auto Make(std::vector<Operon::Scalar> const& values) -> std::vector<Individual>
    {
        std::vector<Individual> inds;
        inds.reserve(values.size());
        for (auto const v : values) {
            Individual ind(1);
            ind[0] = v;
            inds.push_back(std::move(ind));
        }
        return inds;
    }

    auto Values(std::vector<Individual> const& inds) -> std::vector<Operon::Scalar>
    {
        std::vector<Operon::Scalar> values;
        values.reserve(inds.size());
        for (auto const& ind : inds) {
            values.push_back(ind[0]);
        }
        std::sort(values.begin(), values.end());
        return values;
    }

    // The population after reinsertion must be exactly the |pop| best of pop+pool.
    auto Expected(std::vector<Operon::Scalar> pop, std::vector<Operon::Scalar> const& pool, size_t elites = 0)
        -> std::vector<Operon::Scalar>
    {
        std::sort(pop.begin(), pop.end());
        auto const tail = pop.size() - std::min(elites, pop.size());
        std::vector<Operon::Scalar> rest(pop.begin() + static_cast<std::ptrdiff_t>(pop.size() - tail), pop.end());
        rest.insert(rest.end(), pool.begin(), pool.end());
        std::sort(rest.begin(), rest.end());
        rest.resize(tail);
        std::vector<Operon::Scalar> result(pop.begin(), pop.begin() + static_cast<std::ptrdiff_t>(pop.size() - tail));
        result.insert(result.end(), rest.begin(), rest.end());
        std::sort(result.begin(), result.end());
        return result;
    }

    auto Reinsert(std::vector<Operon::Scalar> const& popValues, std::vector<Operon::Scalar> const& poolValues,
        size_t elites = 0) -> std::vector<Operon::Scalar>
    {
        auto pop = Make(popValues);
        auto pool = Make(poolValues);
        Operon::KeepBestReinserter const reinserter { Operon::SingleObjectiveComparison { 0 }, elites };
        Operon::RandomGenerator rng { 1 };
        reinserter(rng, { pop.data(), pop.size() }, { pool.data(), pool.size() });
        return Values(pop);
    }
} // namespace

TEST_CASE("KeepBestReinserter retains displaced population members that beat the rest of the pool", "[reinserter]")
{
    // Three pool individuals beat pop[0..2]. The best 5 of all ten are {0, 0.1, 0.2, 1, 2}. Swapping on each win
    // used to put the displaced 1, 2 and 3 where they were never compared again, keeping 4 and 5 instead.
    using V = std::vector<Operon::Scalar>;
    CHECK(Reinsert({ 1, 2, 3, 4, 5 }, { 0, 0.1, 0.2, 9, 9 }) == V { 0, 0.1, 0.2, 1, 2 });
}

TEST_CASE("KeepBestReinserter keeps the best |pop| of pop+pool", "[reinserter]")
{
    using V = std::vector<Operon::Scalar>;
    SECTION("pool entirely better")
    {
        CHECK(Reinsert({ 4, 5, 6 }, { 1, 2, 3 }) == V { 1, 2, 3 });
    }
    SECTION("pool entirely worse")
    {
        CHECK(Reinsert({ 1, 2, 3 }, { 4, 5, 6 }) == V { 1, 2, 3 });
    }
    SECTION("pool larger than population")
    {
        CHECK(Reinsert({ 3, 4 }, { 5, 1, 2, 0 }) == V { 0, 1 });
    }
    SECTION("pool smaller than population")
    {
        CHECK(Reinsert({ 1, 2, 3, 4 }, { 0 }) == V { 0, 1, 2, 3 });
    }
    SECTION("empty pool")
    {
        CHECK(Reinsert({ 2, 1 }, {}) == V { 1, 2 });
    }
    SECTION("interleaved")
    {
        CHECK(Reinsert({ 1, 4, 5, 8 }, { 2, 3, 6, 7 }) == V { 1, 2, 3, 4 });
    }
}

TEST_CASE("KeepBestReinserter prefers incumbents on ties", "[reinserter]")
{
    auto pop = Make({ 1, 1 });
    auto pool = Make({ 1, 1 });
    pop[0].Rank = 10;
    pop[1].Rank = 11;
    pool[0].Rank = 20;
    pool[1].Rank = 21;
    Operon::KeepBestReinserter const reinserter { Operon::SingleObjectiveComparison { 0 } };
    Operon::RandomGenerator rng { 1 };
    reinserter(rng, { pop.data(), pop.size() }, { pool.data(), pool.size() });
    // equal-fitness pool members must not displace the incumbents
    CHECK(pop[0].Rank == 10);
    CHECK(pop[1].Rank == 11);
}

TEST_CASE("KeepBestReinserter protects elites", "[reinserter]")
{
    using V = std::vector<Operon::Scalar>;
    // The best of pop (2) is protected, so only the 3 competes with the pool {0, 1}. Without elites the result
    // would be {0, 1}.
    CHECK(Reinsert({ 3, 2 }, { 0, 1 }, 1) == V { 0, 2 });
}

TEST_CASE("KeepBestReinserter matches a full sort of pop+pool on random inputs", "[reinserter]")
{
    std::mt19937 gen { 12345 };
    std::uniform_int_distribution<int> sizeDist { 0, 12 };
    std::uniform_int_distribution<int> valueDist { 0, 20 }; // small range: many ties
    for (auto trial = 0; trial < 500; ++trial) {
        std::vector<Operon::Scalar> pop(static_cast<size_t>(sizeDist(gen)));
        std::vector<Operon::Scalar> pool(static_cast<size_t>(sizeDist(gen)));
        for (auto& v : pop) {
            v = static_cast<Operon::Scalar>(valueDist(gen));
        }
        for (auto& v : pool) {
            v = static_cast<Operon::Scalar>(valueDist(gen));
        }
        auto const elites = static_cast<size_t>(sizeDist(gen)) % 4;
        INFO("trial " << trial << " elites " << elites);
        CHECK(Reinsert(pop, pool, elites) == Expected(pop, pool, elites));
    }
}

} // namespace Operon::Test
