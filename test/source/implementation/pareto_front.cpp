// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include <catch2/catch_test_macros.hpp>

#include <initializer_list>
#include <limits>
#include <vector>

#include "operon/core/individual.hpp"
#include "operon/operators/non_dominated_sorter.hpp"
#include "pareto_front.hpp"

namespace Operon::Test {

namespace {
    auto Make(std::vector<std::vector<Operon::Scalar>> const& fits, std::vector<size_t> const& ranks)
        -> std::vector<Individual>
    {
        std::vector<Individual> pop;
        for (auto i = 0UL; i < fits.size(); ++i) {
            Individual ind(fits[i].size());
            for (auto j = 0UL; j < fits[i].size(); ++j) {
                ind[j] = fits[i][j];
            }
            ind.Rank = ranks[i];
            pop.push_back(std::move(ind));
        }
        return pop;
    }

    // Population with the traps of a stale-rank scan: ranks as left behind by sorting parents + offspring, a
    // dominated individual that is first in population order and has the lowest first objective and rank 0, and a
    // duplicate-fitness pair.
    //   idx  fitness         rank  note
    //    0   (1, 6)          0     dominated by 1
    //    1   (1, 5)          4     non-dominated
    //    2   (2, 2)          3     non-dominated, same fitness as 3, different genotype
    //    3   (2, 2)          2
    //    4   (2.125, 1.875)  1     non-dominated, epsilon-equivalent (0.25) to 2 and 3
    //    5   (4, 1)          0     non-dominated
    //    6   (5, 5)          0     dominated
    auto MakeFinalPopulation() -> std::vector<Individual>
    {
        return Make({ { 1, 6 }, { 1, 5 }, { 2, 2 }, { 2, 2 }, { 2.125F, 1.875F }, { 4, 1 }, { 5, 5 } },
            { 0, 4, 3, 2, 1, 0, 0 });
    }

    using Pointers = std::vector<Individual const*>;

    auto Pick(std::vector<Individual> const& pop, std::initializer_list<size_t> idx) -> Pointers
    {
        Pointers out;
        for (auto const i : idx) {
            out.push_back(&pop[i]);
        }
        return out;
    }
} // namespace

TEST_CASE("ExactParetoFront ignores stored ranks and keeps equal-fitness individuals", "[cli][pareto][final]")
{
    auto const pop = MakeFinalPopulation();
    auto const span = Operon::Span<Individual const> { pop.data(), pop.size() };
    RankIntersectSorter const rankIntersect;
    MergeSorter const merge;
    DeductiveSorter const deductive;
    for (NondominatedSorterBase const* sorter : { static_cast<NondominatedSorterBase const*>(&rankIntersect),
             static_cast<NondominatedSorterBase const*>(&merge),
             static_cast<NondominatedSorterBase const*>(&deductive) }) {
        // lexicographic fitness order; the duplicate pair (2, 3) is listed in population order; the stale rank-0
        // individuals 0 and 6 are dominated, the stale nonzero-rank individuals 1-4 are not
        CHECK(ExactParetoFront(span, *sorter) == Pick(pop, { 1, 2, 3, 4, 5 }));
    }

    std::vector<Individual> none;
    CHECK(ExactParetoFront({ none.data(), none.size() }, rankIntersect).empty());
}

TEST_CASE("SelectModel chooses across the exact front, including equal-fitness genotypes", "[cli][pareto][final]")
{
    auto const pop = MakeFinalPopulation();
    auto const front = ExactParetoFront({ pop.data(), pop.size() }, RankIntersectSorter {});
    REQUIRE(front == Pick(pop, { 1, 2, 3, 4, 5 }));

    auto const indexOf = [&](Individual const& ind) -> size_t { return static_cast<size_t>(&ind - pop.data()); };

    SECTION("default obj0 is the lowest first objective among non-dominated models")
    {
        // a scan over the whole population (or over stored rank 0) would take the dominated individual 0
        auto const* selected = SelectModel(front, [](Individual const& ind) -> Operon::Scalar { return ind[0]; });
        CHECK(selected == &pop[1]);
    }

    SECTION("a criterion that differs between genotypes of identical fitness picks the better one")
    {
        // individuals 2 and 3 have the same fitness; 3 has the better criterion value. Individuals 0 and 6
        // (dominated, stored rank 0) have even better values but are not candidates.
        std::vector<Operon::Scalar> const score { 0, 9, 5, 3, 7, 8, 0 };
        auto const* selected
            = SelectModel(front, [&](Individual const& ind) -> Operon::Scalar { return score[indexOf(ind)]; });
        CHECK(selected == &pop[3]);
    }

    SECTION("criterion ties go to the first individual in population order")
    {
        // the tied individuals 2 and 3 are visited in the opposite order, so only the tie-break decides
        std::vector<Operon::Scalar> const score { 0, 9, 5, 5, 7, 8, 0 };
        auto const* selected = SelectModel(
            Pick(pop, { 3, 2 }), [&](Individual const& ind) -> Operon::Scalar { return score[indexOf(ind)]; });
        CHECK(selected == &pop[2]);
    }

    SECTION("non-finite criterion values lose against finite ones")
    {
        auto const nan = std::numeric_limits<Operon::Scalar>::quiet_NaN();
        auto const inf = std::numeric_limits<Operon::Scalar>::infinity();
        std::vector<Operon::Scalar> const score { 0, -inf, inf, 4, nan, 6, 0 };
        auto const* selected
            = SelectModel(front, [&](Individual const& ind) -> Operon::Scalar { return score[indexOf(ind)]; });
        CHECK(selected == &pop[3]);
    }

    CHECK(SelectModel({}, [](Individual const&) -> Operon::Scalar { return 0; }) == nullptr);
}

TEST_CASE("ThinParetoFront never omits the selected model", "[cli][pareto][final]")
{
    auto const pop = MakeFinalPopulation();
    auto const front = Pick(pop, { 1, 2, 3, 4, 5 });

    // epsilon 0.25 merges 2, 3 and 4; the other models are far apart
    CHECK(ThinParetoFront(front, nullptr, 0.25F) == Pick(pop, { 1, 2, 5 }));
    CHECK(ThinParetoFront(front, &pop[2], 0.25F) == Pick(pop, { 1, 2, 5 }));
    CHECK(ThinParetoFront(front, &pop[3], 0.25F) == Pick(pop, { 1, 3, 5 })); // equal-fitness duplicate of the first
    CHECK(ThinParetoFront(front, &pop[4], 0.25F) == Pick(pop, { 1, 4, 5 })); // not the lexicographically smallest
    CHECK(ThinParetoFront(front, &pop[5], 0.25F) == Pick(pop, { 1, 2, 5 }));

    // epsilon 0 (and below) disables thinning: every non-dominated individual, duplicates included
    CHECK(ThinParetoFront(front, &pop[4], 0) == front);

    // a tolerance larger than every difference leaves exactly the selected model
    CHECK(ThinParetoFront(front, &pop[5], 100.F) == Pick(pop, { 5 }));
    CHECK(ThinParetoFront(front, &pop[3], 100.F) == Pick(pop, { 3 }));
}

TEST_CASE("ThinParetoFront groups against the first member of each group", "[cli][pareto][final]")
{
    // a, b and c are non-dominated; a is epsilon-equivalent to b and b to c, but a is not equivalent to c
    auto const pop = Make({ { 0, 2 }, { 0.2F, 1.8F }, { 0.4F, 1.6F } }, { 0, 0, 0 });
    auto const front = Pick(pop, { 0, 1, 2 });

    CHECK(ThinParetoFront(front, nullptr, 0.25F) == Pick(pop, { 0, 2 }));
    CHECK(ThinParetoFront(front, &pop[1], 0.25F) == Pick(pop, { 1, 2 }));
}

} // namespace Operon::Test
