// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "operon/core/dataset.hpp"
#include "operon/core/problem.hpp"
#include "operon/core/types.hpp"
#include "operon/optimizer/optimizer.hpp"
#include "operon/parser/infix.hpp"
#include "operon/random/random.hpp"

namespace Operon::Test {

namespace {
    // y = X1 + X2 + X3 on 500 rows, with every coefficient of the tree starting at 0.1.
    struct RestartFixture {
        static constexpr auto Nrow { 500 };
        static constexpr auto Ncol { 4 };
        using DTable = DispatchTable<Operon::Scalar>;

        Operon::RandomGenerator rng { 0 };
        Operon::Dataset ds;
        Operon::Tree tree;
        DTable dtable;
        Operon::Problem problem;

        RestartFixture()
            : ds([&]() -> Operon::Dataset {
                std::vector<std::vector<Operon::Scalar>> cols(Ncol, std::vector<Operon::Scalar>(Nrow));
                for (auto j = 0; j < Ncol - 1; ++j) {
                    for (auto& v : cols[j]) {
                        v = Operon::Random::Uniform(rng, -1.0F, +1.0F);
                    }
                }
                for (auto i = 0; i < Nrow; ++i) {
                    cols[Ncol - 1][i] = cols[0][i] + cols[1][i] + cols[2][i];
                }
                return Operon::Dataset(cols);
            }())
            , tree([&]() -> Tree {
                auto t = InfixParser::ParseOrThrow("X1 + X2 + X3", ds);
                for (auto& node : t.Nodes()) {
                    if (node.IsVariable()) {
                        node.Value = static_cast<Operon::Scalar>(0.1);
                    }
                }
                return t;
            }())
            , problem(&ds)
        {
            problem.SetTrainingRange({ 0, Nrow });
            problem.SetTestRange({ 0, Nrow });
            problem.SetTarget("X4");
        }
    };

    // An optimizer that replays a script: call i returns step i, started from the tree's own coefficients, and records the
    // coefficients it was started from. It draws no random numbers.
    struct ScriptedOptimizer final : OptimizerBase {
        enum class Kind { Success, NoImprovement, EvaluationError };
        struct Step {
            Kind Outcome;
            Operon::Scalar InitialCost;
            Operon::Scalar FinalCost;
            std::vector<Operon::Scalar> FinalParameters;
            int Function { 1 };
            int Jacobian { 1 };
            int Iterations { 1 };
        };

        ScriptedOptimizer(gsl::not_null<Problem const*> problem, std::vector<Step> script)
            : OptimizerBase { problem }
            , script_(std::move(script))
        {
            SetIterations(10);
        }

        [[nodiscard]] auto Optimize(Operon::RandomGenerator& /*unused*/, Operon::Tree const& tree) const
            -> FitOutcome final
        {
            starts.push_back(tree.GetCoefficients());
            auto const& step = script_.at(starts.size() - 1);
            FitDiagnostics diag;
            diag.InitialParameters = tree.GetCoefficients();
            diag.FinalParameters = step.FinalParameters;
            diag.InitialCost = step.InitialCost;
            diag.FinalCost = step.FinalCost;
            diag.FunctionEvaluations = step.Function;
            diag.JacobianEvaluations = step.Jacobian;
            diag.Iterations = step.Iterations;
            switch (step.Outcome) {
            case Kind::Success:
                return FitResult { std::move(diag) };
            case Kind::NoImprovement:
                return tl::unexpected(FitFailure { std::move(diag) });
            case Kind::EvaluationError:
                break;
            }
            FitEvaluationError failure;
            static_cast<FitDiagnostics&>(failure) = std::move(diag);
            return tl::unexpected(FitError { std::move(failure) });
        }

        mutable std::vector<std::vector<Operon::Scalar>> starts; // NOLINT(readability-identifier-naming)

    private:
        std::vector<Step> script_;
    };

    // The coefficients the restarts start from: the carried ones perturbed with the documented formula, drawing z1 and z2 in turn.
    auto ExpectedRestartStarts(Operon::RandomGenerator rng, std::vector<Operon::Scalar> const& carried, double scale,
        std::size_t count) -> std::vector<std::vector<Operon::Scalar>>
    {
        std::normal_distribution<double> normal { 0.0, 1.0 };
        std::vector<std::vector<Operon::Scalar>> starts;
        for (std::size_t r = 0; r < count; ++r) {
            auto p = carried;
            for (auto& c : p) {
                auto const value = static_cast<double>(c);
                auto const z1 = normal(rng);
                auto const z2 = normal(rng);
                c = static_cast<Operon::Scalar>(value + scale * (std::abs(value) * z1 + 0.1 * z2));
            }
            starts.push_back(std::move(p));
        }
        return starts;
    }
} // namespace

TEST_CASE("RestartingOptimizer selection", "[optimizer][restarts]")
{
    using Kind = ScriptedOptimizer::Kind;
    using Step = ScriptedOptimizer::Step;
    RestartFixture fix;
    auto const carried = fix.tree.GetCoefficients();
    REQUIRE(carried.size() == 3);
    auto const params = [](Operon::Scalar v) { return std::vector<Operon::Scalar>(3, v); };
    constexpr auto nan = std::numeric_limits<Operon::Scalar>::quiet_NaN();

    SECTION("iterations and batch size are the inner optimizer's")
    {
        ScriptedOptimizer scripted { &fix.problem, {} };
        scripted.SetIterations(17);
        scripted.SetBatchSize(4);
        RestartingOptimizer const restarting { &scripted, 2, 0.5 };
        CHECK(restarting.Iterations() == 17);
        CHECK(restarting.BatchSize() == 4);

        restarting.SetIterations(5);
        restarting.SetBatchSize(9);
        CHECK(scripted.Iterations() == 5);
        CHECK(scripted.BatchSize() == 9);
    }

    SECTION("a middle restart wins, a later better-than-carried one loses; work and starts are exact")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::Success, 10, 5, params(0.5F), 7, 3, 2 }, Step { Kind::Success, 8, 3, params(0.3F), 11, 5, 3 },
                Step { Kind::Success, 6, 4, params(0.4F), 13, 17, 19 } } };
        RestartingOptimizer const restarting { &scripted, 2, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FinalParameters == params(0.3F));
        CHECK(outcome->FinalCost == 3);
        CHECK(outcome->FunctionEvaluations == 7 + 11 + 13);
        CHECK(outcome->JacobianEvaluations == 3 + 5 + 17);
        CHECK(outcome->Iterations == 2 + 3 + 19);
        REQUIRE(scripted.starts.size() == 3);
        CHECK(scripted.starts[0] == carried);
        auto const expected = ExpectedRestartStarts(fix.rng, carried, 0.5, 2);
        CHECK(scripted.starts[1] == expected[0]);
        CHECK(scripted.starts[2] == expected[1]);
    }

    SECTION("no restarts is the inner fit and draws nothing")
    {
        ScriptedOptimizer scripted { &fix.problem, { Step { Kind::Success, 10, 5, params(0.5F), 7, 3, 2 } } };
        RestartingOptimizer const restarting { &scripted, 0, 1.0 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(scripted.starts.size() == 1);
        CHECK(rng.state() == fix.rng.state());
        CHECK(outcome->FunctionEvaluations == 7);
        CHECK(outcome->FinalParameters == params(0.5F));
    }

    SECTION("a restart can rescue a carried fit whose start cost is NaN")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::NoImprovement, nan, nan, params(0.1F), 2, 2, 2 }, Step { Kind::Success, 4, 1, params(0.2F), 3, 3, 3 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FinalParameters == params(0.2F));
        CHECK(outcome->FinalCost == 1);
        CHECK(outcome->FunctionEvaluations == 2 + 3);
    }

    SECTION("a restart that did not improve on its own start does not win")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::Success, 10, 5, params(0.5F), 1, 1, 1 }, Step { Kind::NoImprovement, 1, 1, params(0.7F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FinalParameters == params(0.5F));
        CHECK(outcome->FunctionEvaluations == 2);
    }

    SECTION("a successful restart that does not beat the carried start is refused")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::NoImprovement, 5, 6, params(0.9F), 1, 1, 1 }, Step { Kind::Success, 7, 6, params(0.8F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        CHECK_FALSE(outcome.has_value());
        CHECK(Diagnostics(outcome).FinalParameters == params(0.9F));
    }

    SECTION("a restart whose perturbed coefficients are not representable is skipped")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::Success, 10, 5, params(0.5F), 1, 1, 1 }, Step { Kind::Success, 10, 1, params(0.1F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 1e300 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FinalParameters == params(0.5F)); // the cost-1 restart never ran
        CHECK(scripted.starts.size() == 1);
    }

    SECTION("a carried fit that did not improve stays unless a restart beats the carried start")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::NoImprovement, 5, 6, params(0.9F), 1, 1, 1 }, Step { Kind::NoImprovement, 7, 8, params(0.8F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        CHECK_FALSE(outcome.has_value());
        CHECK(Diagnostics(outcome).FinalParameters == params(0.9F));
        CHECK(Diagnostics(outcome).FunctionEvaluations == 2);
    }

    SECTION("work counters saturate at INT_MAX")
    {
        constexpr int big = std::numeric_limits<int>::max();
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::Success, 10, 5, params(0.5F), big, big, big }, Step { Kind::Success, 10, 6, params(0.6F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FunctionEvaluations == big);
        CHECK(outcome->JacobianEvaluations == big);
        CHECK(outcome->Iterations == big);
    }

    SECTION("a typed evaluation error is never chosen, whatever cost it carries")
    {
        ScriptedOptimizer scripted { &fix.problem,
            { Step { Kind::Success, 10, 5, params(0.5F), 1, 1, 1 }, Step { Kind::EvaluationError, 1, 0, params(0.9F), 1, 1, 1 } } };
        RestartingOptimizer const restarting { &scripted, 1, 0.5 };
        auto rng = fix.rng;
        auto outcome = restarting.Optimize(rng, fix.tree);
        REQUIRE(outcome.has_value());
        CHECK(outcome->FinalParameters == params(0.5F));
        CHECK(outcome->FunctionEvaluations == 2);
    }
}

TEST_CASE("RestartingOptimizer over Levenberg-Marquardt", "[optimizer][restarts]")
{
    RestartFixture fix;
    LevenbergMarquardtOptimizer<RestartFixture::DTable, OptimizerType::Eigen> lm { &fix.dtable, &fix.problem };
    lm.SetIterations(10);
    auto rngPlain = fix.rng;
    auto rngRestarted = fix.rng;
    auto const plain = lm.Optimize(rngPlain, fix.tree);
    RestartingOptimizer const restarting { &lm, 3, 0.5 };
    auto const restarted = restarting.Optimize(rngRestarted, fix.tree);
    REQUIRE(plain.has_value());
    REQUIRE(restarted.has_value());
    // never worse than the fit from the carried coefficients, and still a success
    CHECK(restarted->FinalCost <= plain->FinalCost);
    CHECK(restarted->FinalCost < restarted->InitialCost);
    // four fits ran, and the extra starts drew random numbers
    CHECK(restarted->FunctionEvaluations > plain->FunctionEvaluations);
    CHECK(restarted->Iterations > plain->Iterations);
    CHECK_FALSE(rngPlain.state() == rngRestarted.state());
}

} // namespace Operon::Test
