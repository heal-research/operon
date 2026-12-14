// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <limits>

#include "../operon_test.hpp"
#include "operon/core/dataset.hpp"
#include "operon/core/individual.hpp"
#include "operon/core/types.hpp"
#include "operon/operators/evaluator.hpp"
#include "operon/operators/linear_scaling.hpp"
#include "operon/operators/local_search.hpp"
#include "operon/operators/shape_constrained_evaluator.hpp"
#include "operon/optimizer/likelihood/gaussian_likelihood.hpp"
#include "operon/optimizer/likelihood/poisson_likelihood.hpp"
#include "operon/optimizer/optimizer.hpp"
#include "operon/parser/infix.hpp"
#include "operon/random/random.hpp"

#include "fixed_scaling_evaluator.hpp"

namespace Operon::Test {

// ──────────────────────────────────────────────────────────────────────────────
// Shared fixture: y = X1 + X2 + X3 on 500 rows.
//   tree        — variable weights = 0.1 (imperfect fit, SSR > 0)
//   perfectTree — variable weights = 1.0 (exact fit, SSR = 0; tests epsilon clamp)
// ──────────────────────────────────────────────────────────────────────────────
struct EvaluatorFixture {
    static constexpr auto Nrow { 500 };
    static constexpr auto Ncol { 4 }; // X1, X2, X3, y

    Operon::RandomGenerator rng { 0 }; // NOLINT(readability-identifier-naming)
    Eigen::Array<Operon::Scalar, -1, -1> data { Nrow, Ncol }; // NOLINT(readability-identifier-naming)
    Operon::Dataset ds; // NOLINT(readability-identifier-naming)
    Operon::Tree tree; // NOLINT(readability-identifier-naming)
    Operon::Tree perfectTree; // NOLINT(readability-identifier-naming)
    using DTable = DispatchTable<Operon::Scalar>;
    DTable dtable; // NOLINT(readability-identifier-naming)
    Operon::Problem problem; // NOLINT(readability-identifier-naming)

    EvaluatorFixture()
        : ds([&]() -> Operon::Dataset {
            for (auto i = 0; i < Ncol - 1; ++i) {
                auto col = data.col(i);
                std::generate(
                    col.begin(), col.end(), [&]() -> float { return Operon::Random::Uniform(rng, -1.0F, +1.0F); });
            }
            data.col(Ncol - 1) = data.col(0) + data.col(1) + data.col(2);
            return Operon::Dataset(gsl::not_null { data.data() }, Nrow, Ncol);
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
        , perfectTree([&]() -> Tree {
            auto t = InfixParser::ParseOrThrow("X1 + X2 + X3", ds);
            for (auto& node : t.Nodes()) {
                if (node.IsVariable()) {
                    node.Value = static_cast<Operon::Scalar>(1.0);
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

    static auto MakeIndividual(Operon::Tree const& t) -> Operon::Individual
    {
        Operon::Individual ind;
        ind.Genotype = t;
        return ind;
    }
};

// skipNonFinite is a scoring-only option; the scaling fit policy is declared by the problem, so the evaluator
// requires the problem's fitting policy to omit non-finite rows.
struct SkipNonFiniteFixture : EvaluatorFixture {
    SkipNonFiniteFixture() { problem.SetLinearScalingOmitsNonFinite(true); }
};

class FixedCoefficientOptimizer final : public OptimizerBase {
public:
    explicit FixedCoefficientOptimizer(gsl::not_null<Problem const*> problem) : OptimizerBase(problem) {}

    [[nodiscard]] auto Optimize(Operon::RandomGenerator& /*rng*/, Tree const& tree) const -> FitOutcome override
    {
        FitResult result;
        result.InitialParameters = tree.GetCoefficients();
        result.FinalParameters.assign(result.InitialParameters.size(), static_cast<Operon::Scalar>(1));
        result.InitialCost = static_cast<Operon::Scalar>(1);
        result.FinalCost = static_cast<Operon::Scalar>(0);
        result.FunctionEvaluations = 1;
        return result;
    }
};

TEST_CASE("ScoreIndividual evaluates optimized coefficients before non-Lamarckian restore", "[evaluator]")
{
    EvaluatorFixture fix;
    fix.problem.SetLinearScalingEnabled(false);
    Evaluator<EvaluatorFixture::DTable> evaluator { &fix.problem, &fix.dtable, MSE {} };
    FixedCoefficientOptimizer optimizer { &fix.problem };
    CoefficientOptimizer coeffOptimizer { &optimizer };
    Operon::Vector<Operon::Scalar> buf(fix.problem.TrainingRange().Size());
    Operon::OptimizerAccounting accounting;

    SECTION("non-Lamarckian local search restores genotype but keeps optimized fitness")
    {
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        Operon::RandomGenerator rng { 1 };

        ScoreIndividual(rng, ind, evaluator, &coeffOptimizer, /*pLocal=*/1.0, /*pLamarck=*/0.0,
            Operon::Span<Operon::Scalar> { buf }, accounting);
        CHECK(accounting.Snapshot().Residual == 1);
        CHECK(evaluator.TotalEvaluations() == 1);

        CHECK_THAT(static_cast<double>(ind.Fitness.front()), Catch::Matchers::WithinAbs(0.0, 1e-6));
        for (auto c : ind.Genotype.GetCoefficients()) {
            CHECK_THAT(static_cast<double>(c), Catch::Matchers::WithinRel(0.1, 1e-5));
        }
    }

    SECTION("Lamarckian local search keeps optimized genotype")
    {
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        Operon::RandomGenerator rng { 1 };

        ScoreIndividual(rng, ind, evaluator, &coeffOptimizer, /*pLocal=*/1.0, /*pLamarck=*/1.0,
            Operon::Span<Operon::Scalar> { buf }, accounting);
        // The optimizer's single residual evaluation is the run's, not the evaluator's (which scored once).
        CHECK(accounting.Snapshot().Residual == 1);
        CHECK(evaluator.TotalEvaluations() == 1);

        CHECK_THAT(static_cast<double>(ind.Fitness.front()), Catch::Matchers::WithinAbs(0.0, 1e-6));
        for (auto c : ind.Genotype.GetCoefficients()) {
            CHECK_THAT(static_cast<double>(c), Catch::Matchers::WithinRel(1.0, 1e-5));
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Poisson likelihood static methods
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("Poisson likelihood static methods", "[likelihood]")
{
    constexpr auto n { 100 };

    SECTION("LogInput=true, log-rate=0, count=1: NLL = n")
    {
        using Lik = PoissonLikelihood<Operon::Scalar>;
        std::vector<Operon::Scalar> pred(n, 0.0F); // log-rate = 0
        std::vector<Operon::Scalar> target(n, 1.0F); // count = 1
        // f(0, 1) = exp(0) - 0·1 + lgamma(2) = 1 - 0 + 0 = 1
        auto nll = Lik::ComputeLikelihood(pred, target, {});
        CHECK_THAT(static_cast<double>(nll), Catch::Matchers::WithinRel(static_cast<double>(n), 1e-5));
    }

    SECTION("LogInput=false, rate=1, count=1: NLL = n")
    {
        using Lik = PoissonLikelihood<Operon::Scalar, false>;
        std::vector<Operon::Scalar> pred(n, 1.0F); // rate = 1
        std::vector<Operon::Scalar> target(n, 1.0F); // count = 1
        // f(1, 1) = 1 - 1·log(1) + lgamma(2) = 1 - 0 + 0 = 1
        auto nll = Lik::ComputeLikelihood(pred, target, {});
        CHECK_THAT(static_cast<double>(nll), Catch::Matchers::WithinRel(static_cast<double>(n), 1e-5));
    }

    SECTION("LogInput=false, scalar weight scales rate: f(1,1,2) = 2 - log(2) per obs")
    {
        using Lik = PoissonLikelihood<Operon::Scalar, false>;
        std::vector<Operon::Scalar> pred(n, 1.0F);
        std::vector<Operon::Scalar> target(n, 1.0F);
        std::vector<Operon::Scalar> w(1, 2.0F);
        // f(x,y,w) = f(w*x, y) = 2 - 1·log(2) + 0 = 2 - log(2)
        auto nll = Lik::ComputeLikelihood(pred, target, w);
        auto const expected = static_cast<double>(n) * (2.0 - std::numbers::ln2);
        CHECK_THAT(static_cast<double>(nll), Catch::Matchers::WithinRel(expected, 1e-5));
    }

    SECTION("LogInput=false, per-row exposure scales each rate independently")
    {
        using Lik = PoissonLikelihood<Operon::Scalar, false>;
        std::vector<Operon::Scalar> pred(n, 1.0F); // rate = 1 before exposure
        std::vector<Operon::Scalar> target(n, 1.0F);
        std::vector<Operon::Scalar> exposure(n);
        // f(w*x, y) = w - log(w) per observation with x = y = 1.
        auto expected = 0.0;
        for (auto i = 0UL; i < n; ++i) {
            exposure[i] = static_cast<Operon::Scalar>(i + 1);
            expected += static_cast<double>(i + 1) - std::log(static_cast<double>(i + 1));
        }
        auto nll = Lik::ComputeLikelihood(pred, target, exposure);
        CHECK_THAT(static_cast<double>(nll), Catch::Matchers::WithinRel(expected, 1e-5));
    }

    SECTION("Fisher diagonal LogInput=true: pred=log(i+1), J=I => diag(F)_i = exp(pred_i) = i+1")
    {
        // F = J^T · diag(exp(pred)) · J; with J = I the diagonal is exp(pred).
        using Lik = PoissonLikelihood<Operon::Scalar>;
        using Extents = std::dextents<std::size_t, 2>;
        using Mapping = std::layout_stride::mapping<Extents>;
        constexpr std::size_t m { 10 };
        std::vector<Operon::Scalar> pred(m);
        std::vector<Operon::Scalar> jac(m * m, 0.0F);
        for (std::size_t i = 0; i < m; ++i) {
            pred[i] = static_cast<Operon::Scalar>(std::log(static_cast<double>(i + 1)));
            jac[(i * m) + i] = 1.0F;
        }
        Operon::ConstScalarMatrixView const view { jac.data(),
            Mapping { Extents { m, m }, std::array<std::size_t, 2> { m, 1 } } };
        std::vector<Operon::Scalar> diagonal(m);
        REQUIRE(Lik::ComputeFisherDiagonal(pred, view, {}, diagonal).has_value());
        for (std::size_t i = 0; i < m; ++i) {
            CHECK_THAT(static_cast<double>(diagonal[i]), Catch::Matchers::WithinRel(static_cast<double>(i + 1), 1e-5));
        }
    }

    SECTION("Fisher diagonal LogInput=false: pred=i+1, J=I => diag(F)_i = 1/pred_i")
    {
        // F = J^T · diag(1/pred) · J; with J = I the diagonal is 1/pred.
        using Lik = PoissonLikelihood<Operon::Scalar, false>;
        using Extents = std::dextents<std::size_t, 2>;
        using Mapping = std::layout_stride::mapping<Extents>;
        constexpr std::size_t m { 10 };
        std::vector<Operon::Scalar> pred(m);
        std::vector<Operon::Scalar> jac(m * m, 0.0F);
        for (std::size_t i = 0; i < m; ++i) {
            pred[i] = static_cast<Operon::Scalar>(i + 1);
            jac[(i * m) + i] = 1.0F;
        }
        Operon::ConstScalarMatrixView const view { jac.data(),
            Mapping { Extents { m, m }, std::array<std::size_t, 2> { m, 1 } } };
        std::vector<Operon::Scalar> diagonal(m);
        REQUIRE(Lik::ComputeFisherDiagonal(pred, view, {}, diagonal).has_value());
        for (std::size_t i = 0; i < m; ++i) {
            CHECK_THAT(
                static_cast<double>(diagonal[i]), Catch::Matchers::WithinRel(1.0 / static_cast<double>(i + 1), 1e-5));
        }
    }
}

TEST_CASE("Likelihood Fisher diagonals use canonical strided views", "[likelihood][fisher]")
{
    using Extents = std::dextents<std::size_t, 2>;
    using Mapping = std::layout_stride::mapping<Extents>;
    auto storage = std::array<Operon::Scalar, 6> { 1, 0, -7, 0, 1, -7 };
    auto const jacobian = Operon::ConstScalarMatrixView { storage.data(),
        Mapping { Extents { 2, 2 }, std::array<std::size_t, 2> { 3, 1 } } };
    auto diagonal = std::array<Operon::Scalar, 2> {};

    SECTION("Gaussian")
    {
        auto const prediction = std::array<Operon::Scalar, 2> { 0, 0 };
        auto const sigma = std::array<Operon::Scalar, 1> { 2 };
        REQUIRE(Operon::GaussianLikelihood<Operon::Scalar>::ComputeFisherDiagonal(prediction, jacobian, sigma, diagonal)
                .has_value());
        CHECK(diagonal[0] == Catch::Approx(0.25F));
        CHECK(diagonal[1] == Catch::Approx(0.25F));
    }

    SECTION("Poisson log-rate")
    {
        auto const prediction = std::array<Operon::Scalar, 2> { 0, 0 };
        REQUIRE(Operon::PoissonLikelihood<Operon::Scalar>::ComputeFisherDiagonal(prediction, jacobian, {}, diagonal)
                .has_value());
        CHECK(diagonal[0] == Catch::Approx(1));
        CHECK(diagonal[1] == Catch::Approx(1));
    }

    SECTION("Poisson rate")
    {
        auto const prediction = std::array<Operon::Scalar, 2> { 1, 1 };
        REQUIRE(
            Operon::PoissonLikelihood<Operon::Scalar, false>::ComputeFisherDiagonal(prediction, jacobian, {}, diagonal)
                .has_value());
        CHECK(diagonal[0] == Catch::Approx(1));
        CHECK(diagonal[1] == Catch::Approx(1));
    }
}

TEST_CASE("Gaussian Fisher diagonal accepts the profiled perfect-fit sigma", "[likelihood][fisher]")
{
    auto const prediction = std::array<Operon::Scalar, 2> { 3, 5 };
    auto const sigma = std::array<Operon::Scalar, 1> { std::numeric_limits<Operon::Scalar>::epsilon() };
    auto const jacobianStorage = std::array<Operon::Scalar, 2> { 1, 1 };
    using Extents = std::dextents<std::size_t, 2>;
    using Mapping = std::layout_stride::mapping<Extents>;
    auto const jacobian = Operon::ConstScalarMatrixView { jacobianStorage.data(),
        Mapping { Extents { 2, 1 }, std::array<std::size_t, 2> { 1, 2 } } };
    auto diagonal = std::array<Operon::Scalar, 1> {};

    REQUIRE(Operon::GaussianLikelihood<Operon::Scalar>::ComputeFisherDiagonal(prediction, jacobian, sigma, diagonal)
            .has_value());
    CHECK(std::isfinite(static_cast<double>(diagonal[0])));
}

// ──────────────────────────────────────────────────────────────────────────────
// Gaussian per-sample sigma
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("Gaussian per-sample sigma", "[likelihood]")
{
    using Lik = GaussianLikelihood<Operon::Scalar>;
    constexpr auto n { 100 };
    constexpr auto s { 2.0F };

    std::vector<Operon::Scalar> pred(n, 1.0F);
    std::vector<Operon::Scalar> target(n, 0.0F);
    std::vector<Operon::Scalar> scalarSigma(1, s);
    std::vector<Operon::Scalar> perSampleSigma(n, s);

    SECTION("ComputeLikelihood: uniform per-sample sigma matches scalar sigma")
    {
        auto const nllScalar = Lik::ComputeLikelihood(pred, target, scalarSigma);
        auto const nllPerSample = Lik::ComputeLikelihood(pred, target, perSampleSigma);
        CHECK_THAT(static_cast<double>(nllPerSample), Catch::Matchers::WithinRel(static_cast<double>(nllScalar), 1e-4));
    }

    SECTION("ComputeLikelihood: mismatched sigma size yields NaN, not a wrong NLL")
    {
        std::vector<Operon::Scalar> mismatched(n - 1, s);
        auto const nll = Lik::ComputeLikelihood(pred, target, mismatched);
        CHECK(std::isnan(static_cast<double>(nll)));
    }

    SECTION("ComputeFisherDiagonal: uniform per-sample sigma matches scalar sigma")
    {
        using Extents = std::dextents<std::size_t, 2>;
        using Mapping = std::layout_stride::mapping<Extents>;
        constexpr std::size_t m { 10 };
        std::vector<Operon::Scalar> p(m, 0.0F);
        std::vector<Operon::Scalar> jac(m * m, 0.0F);
        for (std::size_t i = 0; i < m; ++i) {
            jac[(i * m) + i] = 1.0F;
        }
        Operon::ConstScalarMatrixView const view { jac.data(),
            Mapping { Extents { m, m }, std::array<std::size_t, 2> { m, 1 } } };
        std::vector<Operon::Scalar> sig1(1, s);
        std::vector<Operon::Scalar> sigN(m, s);
        std::vector<Operon::Scalar> d1(m);
        std::vector<Operon::Scalar> dN(m);
        REQUIRE(Lik::ComputeFisherDiagonal(p, view, sig1, d1).has_value());
        REQUIRE(Lik::ComputeFisherDiagonal(p, view, sigN, dN).has_value());
        for (std::size_t i = 0; i < m; ++i) {
            CHECK_THAT(static_cast<double>(d1[i]), Catch::Matchers::WithinAbs(static_cast<double>(dN[i]), 1e-5));
            CHECK_THAT(static_cast<double>(d1[i]),
                Catch::Matchers::WithinRel(1.0 / (static_cast<double>(s) * static_cast<double>(s)), 1e-5));
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// MDL evaluator
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("MDL evaluator", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    SECTION("Gaussian / profiled sigma: finite result")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
        // With Problem linear scaling enabled, this fixture's 0.1-weight tree
        // fits the target almost exactly after scaling (scale ~= 10), so the
        // profiled NLL/MDL can be negative. The regression guard is finiteness,
        // not positivity of the old raw-tree score.
    }

    SECTION("Gaussian / fixed sigma: finite positive result")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        ev.SetSigma({ 0.5F });
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
        CHECK(result[0] > 0);
    }

    SECTION("Gaussian / invalid fixed sigma is rejected at configuration")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        CHECK_THROWS_AS(ev.SetSigma({ 0.F }), std::invalid_argument);
        CHECK_THROWS_AS(ev.SetSigma({ std::numeric_limits<Operon::Scalar>::quiet_NaN() }), std::invalid_argument);
        CHECK_THROWS_AS(ev.SetSigma({ std::numeric_limits<Operon::Scalar>::infinity() }), std::invalid_argument);
    }

    SECTION("Gaussian / wrong-length sigma is a configuration error, not a silent ErrMax")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        ev.SetSigma({ 0.5F, 0.5F }); // neither scalar nor one value per training row
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        CHECK_THROWS_AS(ev(fix.rng, ind), std::runtime_error);
    }

    SECTION("Poisson: finite result")
    {
        MinimumDescriptionLengthEvaluator<DTable, PoissonLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
    }

    SECTION("Gaussian / profiled sigma: SSR=0 does not produce NaN (epsilon clamp)")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.perfectTree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
    }

    // End-to-end regression test (through the real evaluator path, not just
    // detail::ProfileSigma in isolation): EvaluatorBase::operator()'s contract
    // permits buf.size() > TrainingRange().Size(), and the operator() body
    // now slices down to exactly TrainingRange().Size() before using it
    // anywhere (interpreter output, the Fisher diagonal's row-count
    // inference) - so an oversized buffer must produce the same result as
    // an exactly-sized one, not crash or silently diverge.
    SECTION("Gaussian / profiled sigma: oversized buffer matches exact-size buffer")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        std::vector<Operon::Scalar> oversizedBuf(EvaluatorFixture::Nrow + 50);
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }

    SECTION("Gaussian / profiled sigma: evaluator MDL matches scaled Pareto export pattern")
    {
        MinimumDescriptionLengthEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);

        std::vector<Operon::Scalar> buf(EvaluatorFixture::Nrow);
        auto const result = ev(fix.rng, ind, buf);
        REQUIRE(result.size() == 1);

        auto const trainingRange = fix.problem.TrainingRange();
        Operon::Interpreter<Operon::Scalar, DTable> const interp { &fix.dtable, &fix.ds, &ind.Genotype };
        auto const coeffs = ind.Genotype.GetCoefficients();
        auto estimTrain = interp.Evaluate(coeffs, trainingRange).value();

        auto scale = Operon::Scalar { 1 };
        auto const scaling = Operon::FitLinearScaling(ind.Genotype, fix.problem, fix.dtable, trainingRange);
        REQUIRE(scaling);
        CHECK(scaling->Scale != Catch::Approx(1.0)); // this is a real non-identity scaling regression
        scale = static_cast<Operon::Scalar>(scaling->Scale);
        scaling->ApplyInPlace(Operon::Span<Operon::Scalar> { estimTrain });

        auto const targetTrain = fix.problem.TargetValues(trainingRange);
        auto ssr = double { 0 };
        for (std::size_t i = 0; i < estimTrain.size(); ++i) {
            auto const err = static_cast<double>(estimTrain[i]) - static_cast<double>(targetTrain[i]);
            ssr += err * err;
        }
        auto const sigma
            = std::max(static_cast<Operon::Scalar>(std::sqrt(ssr / static_cast<double>(estimTrain.size()))),
                std::numeric_limits<Operon::Scalar>::epsilon());
        auto const sigmaArr = std::array<Operon::Scalar, 1> { sigma };
        auto const nll = static_cast<double>(GaussianLikelihood<Operon::Scalar>::ComputeLikelihood(
            { estimTrain.data(), estimTrain.size() }, targetTrain, { sigmaArr.data(), sigmaArr.size() }));
        auto jac = Util::JacRev(interp, coeffs, trainingRange);
        INFO("JacRev error: " << (jac ? "none" : Operon::FormatInterpreterError(jac.error())));
        REQUIRE(jac);
        auto jacobian = std::move(*jac);
        jacobian *= scale; // same scaled-Jacobian step used by pareto_front.cpp's MDL export
        using Extents = std::dextents<std::size_t, 2>;
        using Mapping = std::layout_stride::mapping<Extents>;
        auto const rows = estimTrain.size();
        auto const cols = static_cast<std::size_t>(jacobian.cols());
        Operon::ConstScalarMatrixView const jacobianView { jacobian.data(),
            Mapping { Extents { rows, cols }, std::array<std::size_t, 2> { 1, rows } } };
        std::vector<Operon::Scalar> fisherDiagonal(cols);
        auto const fisherResult
            = GaussianLikelihood<Operon::Scalar>::ComputeFisherDiagonal({ estimTrain.data(), estimTrain.size() },
                jacobianView, { sigmaArr.data(), sigmaArr.size() }, fisherDiagonal);
        auto expected = std::numeric_limits<double>::quiet_NaN();
        if (fisherResult) {
            expected = Operon::MinimumDescriptionLength(ind.Genotype, coeffs, fisherDiagonal, nll);
        }

        if (std::isfinite(expected)) {
            CHECK(result[0] == Catch::Approx(expected));
        } else {
            CHECK(result[0] == Operon::EvaluatorBase::ErrMax);
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// FBF evaluator
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("FBF evaluator", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    SECTION("Gaussian / profiled sigma: finite result")
    {
        FractionalBayesFactorEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
        // Same scaled near-exact fit as the MDL fixture above: the profiled
        // likelihood term can make FBF negative, so only finiteness is asserted.
    }

    SECTION("Gaussian / fixed sigma: finite positive result")
    {
        FractionalBayesFactorEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        ev.SetSigma({ 0.5F });
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
        CHECK(result[0] > 0);
    }

    SECTION("Poisson: finite result")
    {
        FractionalBayesFactorEvaluator<DTable, PoissonLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
    }

    SECTION("Poisson FBF includes NLL contribution (regression: NLL was silently zero before fix)")
    {
        // Before the fix, the Poisson NLL was always 0 so FBF = fComplexity + cParameters.
        // After the fix, Poisson and Gaussian NLLs are computed differently, so results must differ.
        FractionalBayesFactorEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const evG { &fix.problem,
            &fix.dtable };
        FractionalBayesFactorEvaluator<DTable, PoissonLikelihood<Operon::Scalar>> const evP { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const rG = evG(fix.rng, ind);
        auto const rP = evP(fix.rng, ind);
        CHECK(rG[0] != rP[0]);
    }

    // Same regression guard as MDL's - see the comment there.
    SECTION("Gaussian / profiled sigma: oversized buffer matches exact-size buffer")
    {
        FractionalBayesFactorEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        std::vector<Operon::Scalar> oversizedBuf(EvaluatorFixture::Nrow + 50);
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }

    SECTION("Gaussian / profiled sigma: SSR=0 does not produce NaN (epsilon clamp)")
    {
        FractionalBayesFactorEvaluator<DTable, GaussianLikelihood<Operon::Scalar>> const ev { &fix.problem,
            &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.perfectTree);
        auto const result = ev(fix.rng, ind);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// LikelihoodEvaluator
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("LikelihoodEvaluator", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    SECTION("Gaussian: finite result")
    {
        // LikelihoodEvaluator only overrides the 3-arg operator() (unlike
        // MDL/FBF, which also provide their own 2-arg override), so this
        // always calls the buffered form directly rather than through
        // EvaluatorBase::operator().
        GaussianLikelihoodEvaluator<DTable> const ev { &fix.problem, &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        std::vector<Operon::Scalar> buf(EvaluatorFixture::Nrow);
        auto const result = ev(fix.rng, ind, buf);
        REQUIRE(result.size() == 1);
        CHECK(std::isfinite(result[0]));
    }

    SECTION("Gaussian: invalid configured sigma is rejected")
    {
        GaussianLikelihoodEvaluator<DTable> const ev { &fix.problem, &fix.dtable };
        CHECK_THROWS_AS(ev.SetSigma({}), std::invalid_argument);
        CHECK_THROWS_AS(ev.SetSigma({ 0.F }), std::invalid_argument);
    }

    // Same regression guard as MDL/FBF's - see MinimumDescriptionLengthEvaluator's
    // operator() for why the slice fix is needed.
    SECTION("Gaussian: oversized buffer matches exact-size buffer")
    {
        GaussianLikelihoodEvaluator<DTable> const ev { &fix.problem, &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        std::vector<Operon::Scalar> oversizedBuf(EvaluatorFixture::Nrow + 50);
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// detail::ProfileSigma
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("ProfileSigma", "[evaluator]")
{
    SECTION("estimated longer than target: bounded by the shorter span, no out-of-bounds read")
    {
        // Regression guard: EvaluatorBase::operator()'s contract only requires
        // buf.size() >= TrainingRange().Size(), not equality, so a caller
        // may legitimately hand ProfileSigma an oversized `estimated` span.
        // It must not index `target` past its own (shorter) length.
        std::vector<Operon::Scalar> const target { 1.0F, 2.0F, 3.0F };
        std::vector<Operon::Scalar> estimated { 1.1F, 2.1F, 3.1F, 999.F, 999.F }; // 2 extra, unrelated entries
        auto const sigma = Operon::detail::ProfileSigma(estimated, target);
        CHECK(std::isfinite(sigma));
        // sqrt(SSR/n) over exactly the 3 overlapping entries (residual 0.1 each): sqrt(3*0.01/3) = 0.1
        CHECK_THAT(static_cast<double>(sigma), Catch::Matchers::WithinRel(0.1, 1e-3));
    }

    SECTION("exact-size spans: matches the straightforward SSR/n computation")
    {
        std::vector<Operon::Scalar> const estimated { 1.0F, 2.0F, 3.0F, 4.0F };
        std::vector<Operon::Scalar> const target { 0.0F, 0.0F, 0.0F, 0.0F };
        auto const sigma = Operon::detail::ProfileSigma(estimated, target);
        // SSR = 1+4+9+16 = 30, n = 4, sigma = sqrt(30/4)
        CHECK_THAT(static_cast<double>(sigma), Catch::Matchers::WithinRel(std::sqrt(30.0 / 4.0), 1e-3));
    }

    SECTION("SSR=0 clamps to epsilon rather than returning exactly zero")
    {
        std::vector<Operon::Scalar> const v { 1.0F, 2.0F, 3.0F };
        auto const sigma = Operon::detail::ProfileSigma(v, v);
        CHECK(sigma == std::numeric_limits<Operon::Scalar>::epsilon());
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Weighted evaluator
//
// Four scenarios that justify sample weights:
//   1. No weights set       → result matches the pre-existing unweighted path.
//   2. Uniform weights      → weighted MSE == unweighted MSE (mathematical invariant).
//   3. Outlier suppression  → zero-weighting a single far-out point reduces MSE to 0
//                             when the model is otherwise perfect.
//   4. Weighted scaling     → FitLeastSquares with region-biased weights converges to
//                             the slope dominant in the high-weight region.
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("Weighted evaluator", "[evaluator]")
{
    using DTable = DispatchTable<Operon::Scalar>;

    // ── shared data: 100 rows, Y = X1 ────────────────────────────────────────
    constexpr int N = 100;
    Eigen::Array<Operon::Scalar, -1, -1> data(N, 2); // X1, Y
    for (auto i = 0; i < N; ++i) {
        data(i, 0) = static_cast<Operon::Scalar>(i) / N; // X1 in [0, 1)
        data(i, 1) = data(i, 0); // Y = X1
    }
    auto makeDataset = [&]() { return Operon::Dataset(gsl::not_null { data.data() }, N, 2); };

    auto makeProblem = [&](Operon::Dataset* ds) {
        auto p = std::make_unique<Operon::Problem>(ds);
        p->SetTrainingRange({ 0, N });
        p->SetTestRange({ 0, N });
        p->SetTarget("X2");
        return p;
    };

    // single-variable expression; all variable nodes get the same coefficient (fine here, X1 only)
    auto makeInd = [&](Operon::Dataset const& ds, float varWeight) -> Operon::Individual {
        auto t = InfixParser::ParseOrThrow("X1", ds);
        for (auto& node : t.Nodes()) {
            if (node.IsVariable()) {
                node.Value = varWeight;
            }
        }
        Operon::Individual ind;
        ind.Genotype = t;
        return ind;
    };

    DTable dtable;
    Operon::RandomGenerator rng { 42 };

    SECTION("No weights: result matches unweighted evaluator")
    {
        auto ds = makeDataset();
        auto problem = makeProblem(&ds);
        problem->SetLinearScalingEnabled(false);
        auto ind = makeInd(ds, 0.5F); // imperfect: predicts 0.5 * X1

        Evaluator<DTable> ev { problem.get(), &dtable, MSE {} };
        auto r1 = ev(rng, ind);
        REQUIRE(r1.size() == 1);
        CHECK(std::isfinite(r1[0]));
        CHECK(r1[0] > 0);

        // setting uniform weights must not change the result
        std::vector<Operon::Scalar> w(N, 1.0F);
        ds.SetWeights(w);
        auto r2 = ev(rng, ind);
        CHECK_THAT(static_cast<double>(r2[0]), Catch::Matchers::WithinRel(static_cast<double>(r1[0]), 1e-5));
    }

    SECTION("Uniform weights equal unweighted result")
    {
        auto ds = makeDataset();
        auto problem = makeProblem(&ds);
        problem->SetLinearScalingEnabled(false);
        auto ind = makeInd(ds, 0.7F); // imperfect

        Evaluator<DTable> ev { problem.get(), &dtable, MSE {} };
        auto unweighted = ev(rng, ind)[0];

        std::vector<Operon::Scalar> w(N, 1.0F);
        ds.SetWeights(w);
        auto weighted = ev(rng, ind)[0];

        CHECK_THAT(static_cast<double>(weighted), Catch::Matchers::WithinRel(static_cast<double>(unweighted), 1e-5));
    }

    SECTION("Outlier suppression: zero weight on outlier row gives MSE = 0 for perfect model")
    {
        data(0, 1) = 1000.0F; // inject outlier before dataset copies the array
        auto ds = makeDataset();
        auto problem = makeProblem(&ds);
        problem->SetLinearScalingEnabled(false);
        auto perfect = makeInd(ds, 1.0F); // predicts X1 exactly (residual != 0 at row 0)

        Evaluator<DTable> ev { problem.get(), &dtable, MSE {} };

        // without weights: MSE is dominated by the outlier
        auto mseUnweighted = ev(rng, perfect)[0];
        CHECK(mseUnweighted > 1.0F);

        // zero out the outlier row; perfect on all remaining rows → weighted MSE = 0
        std::vector<Operon::Scalar> w(N, 1.0F);
        w[0] = 0.0F;
        ds.SetWeights(w);
        auto mseWeighted = ev(rng, perfect)[0];
        CHECK_THAT(static_cast<double>(mseWeighted), Catch::Matchers::WithinAbs(0.0, 1e-5));
    }

    SECTION("Weighted FitLeastSquares converges to slope of high-weight region")
    {
        // Two datasets, each with a mixed-slope layout. In both cases the high-weight
        // region is the FIRST half so the bivariate accumulator is seeded with non-zero
        // weights before encountering any zero-weight observations. (vstat's
        // bivariate_accumulator computes f = w/(sum_w * sum_w_old); leading zero-weight
        // rows keep sum_w_old = 0, causing NaN on the first non-zero-weight row.)
        //
        // Dataset A: rows 0..49 have slope 2, rows 50..99 have slope 3.
        //   Weights = 1 on first half  → FitLeastSquares finds a ≈ 2 → weighted MSE ≈ 0.
        //
        // Dataset B: rows 0..49 have slope 3, rows 50..99 have slope 2.
        //   Weights = 1 on first half  → FitLeastSquares finds a ≈ 3 → weighted MSE ≈ 0.
        //
        // Together the two checks prove the scale adapts to whichever slope dominates
        // the weight distribution.
        auto runScalingTest = [&](float slopeHigh, float slopeLow) -> Operon::Scalar {
            Eigen::Array<Operon::Scalar, -1, -1> d(N, 2);
            for (auto i = 0; i < N / 2; ++i) {
                d(i, 0) = static_cast<Operon::Scalar>(i + 1) / N;
                d(i, 1) = slopeHigh * d(i, 0);
            }
            for (auto i = N / 2; i < N; ++i) {
                d(i, 0) = static_cast<Operon::Scalar>(i + 1) / N;
                d(i, 1) = slopeLow * d(i, 0);
            }
            auto ds = Operon::Dataset(gsl::not_null { d.data() }, N, 2);
            auto problem = makeProblem(&ds);
            auto ind = makeInd(ds, 1.0F);
            Evaluator<DTable> ev { problem.get(), &dtable, MSE {} };
            std::vector<Operon::Scalar> w(N, 0.0F);
            std::fill(w.begin(), w.begin() + N / 2, 1.0F); // weight only the first half
            ds.SetWeights(w);
            return ev(rng, ind)[0];
        };

        auto mseSlope2 = runScalingTest(2.0F, 3.0F); // first half slope 2, weighted → a ≈ 2
        auto mseSlope3 = runScalingTest(3.0F, 2.0F); // first half slope 3, weighted → a ≈ 3

        CHECK_THAT(static_cast<double>(mseSlope2), Catch::Matchers::WithinAbs(0.0, 1e-4));
        CHECK_THAT(static_cast<double>(mseSlope3), Catch::Matchers::WithinAbs(0.0, 1e-4));
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// skipNonFinite_ evaluator mode: instead of clamping fitness to ErrMax the
// moment any predicted row is non-finite, compute the metric over the
// finite subset and add a penalty proportional to the non-finite fraction.
// log(X1) is a natural non-finite-producing tree here: X1 ranges over
// [-1, 1] (EvaluatorFixture), so log(X1) is NaN for roughly half the rows.
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("skipNonFinite_ evaluator mode", "[evaluator]")
{
    using DTable = DispatchTable<Operon::Scalar>;

    SECTION("all-finite tree: matches default (skipNonFinite_ off) exactly")
    {
        SkipNonFiniteFixture fix;
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree); // X1+X2+X3, always finite
        DTable dtable;

        Evaluator<DTable> baseline { &fix.problem, &dtable, MSE {} };
        Evaluator<DTable> skipMode { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/1.0 };

        auto r1 = baseline(fix.rng, ind)[0];
        auto r2 = skipMode(fix.rng, ind)[0];
        CHECK(std::isfinite(r1));
        CHECK_THAT(static_cast<double>(r2), Catch::Matchers::WithinAbs(static_cast<double>(r1), 1e-9));
    }

    SECTION("partial non-finite tree: default clamps to ErrMax, skip mode gives a graded score")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> baseline { &fix.problem, &dtable, MSE {} };
        auto rBaseline = baseline(fix.rng, ind)[0];
        CHECK_THAT(static_cast<double>(rBaseline),
            Catch::Matchers::WithinRel(static_cast<double>(EvaluatorBase::ErrMax), 1e-5));

        Evaluator<DTable> skipMode { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        auto rSkip = skipMode(fix.rng, ind)[0];
        CHECK(std::isfinite(rSkip));
        CHECK(rSkip < EvaluatorBase::ErrMax);
    }

    SECTION("penalty weight scales monotonically with the non-finite fraction's contribution")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> lowPenalty { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        Evaluator<DTable> highPenalty { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/10.0 };

        auto rLow = lowPenalty(fix.rng, ind)[0];
        auto rHigh = highPenalty(fix.rng, ind)[0];
        CHECK(std::isfinite(rLow));
        CHECK(std::isfinite(rHigh));
        CHECK(rHigh > rLow);
    }

    SECTION("NMSE also supports skipNonFinite_")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> skipMode { &fix.problem, &dtable, NMSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.5 };
        auto r = skipMode(fix.rng, ind)[0];
        CHECK(std::isfinite(r));
        CHECK(r < EvaluatorBase::ErrMax);

        // Value-level hardening: two skip-mode runs with different penalty
        // weights on the same tree must differ by exactly
        // (weightHi - weightLo) * (nonFiniteCount / trainingRangeSize).
        // Verifies the penalty term is actually composed in
        // SkipNonFiniteScore rather than silently dropped, AND that the
        // metric component (NMSE over the finite subset) is independent of
        // the penalty coefficient -- i.e. Kmse(rHi) - Kmse(rLo) must equal
        // the listed delta, NOT a value correlated with the metric. The
        // exact nonFinite count is back-derived: fraction =
        // (rHi - rLo) / (weightHi - weightLo); with log(X1) on X1~U(-1,1),
        // fraction should be ~0.5 (X1 <= 0 -> NaN), so count ~ Nrow/2.
        Evaluator<DTable> loPen { &fix.problem, &dtable, NMSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        Evaluator<DTable> hiPen { &fix.problem, &dtable, NMSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.5 };
        auto rLo = loPen(fix.rng, ind)[0];
        auto rHi = hiPen(fix.rng, ind)[0];
        CHECK(std::isfinite(rLo));
        CHECK(std::isfinite(rHi));
        CHECK(rHi > rLo); // penalty strictly increases fit when some rows are non-finite

        auto const fraction = static_cast<double>(rHi - rLo) / 0.5; // weightHi - weightLo
        CHECK(fraction > 0.0);
        CHECK(fraction <= 1.0);
        auto const nTotal = static_cast<double>(fix.problem.TrainingRange().Size());
        auto const nonFiniteCount = static_cast<std::size_t>(std::round(fraction * nTotal));
        auto constexpr expectedFraction = 0.5; // log(X1): NaN iff X1<=0, X1~U(-1,+1)
        // 5-sigma-style tolerance (well within U(0,1) sampling noise for
        // Nrow=500: stddev of binomial(500, 0.5)/500 ~= 0.022).
        CHECK_THAT(static_cast<double>(nonFiniteCount) / nTotal, Catch::Matchers::WithinRel(expectedFraction, 0.10));
    }

    SECTION("MSE penalty is scaled by target variance (unlike NMSE)")
    {
        // MSE/SSE/RMSE/MAE are unit-dependent on the target, unlike NMSE
        // which already divides by target variance -- SkipNonFiniteScore
        // scales their penalty term by variance(target) too, so a single
        // nonFinitePenaltyWeight_ stays meaningful across metrics/datasets.
        // Same value-level hardening as the NMSE section: two runs with
        // different penalty weights must differ by exactly
        // (weightHi - weightLo) * variance(target) * (nonFiniteCount / N).
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> loPen { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        Evaluator<DTable> hiPen { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.5 };
        auto rLo = loPen(fix.rng, ind)[0];
        auto rHi = hiPen(fix.rng, ind)[0];
        CHECK(std::isfinite(rLo));
        CHECK(std::isfinite(rHi));
        CHECK(rHi > rLo);

        auto targetValues = fix.problem.TargetValues(fix.problem.TrainingRange());
        auto const targetVariance
            = vstat::univariate::accumulate<Operon::Scalar>(targetValues.begin(), targetValues.end()).variance;
        auto const fraction = static_cast<double>(rHi - rLo) / (0.5 * targetVariance); // weightHi - weightLo
        CHECK(fraction > 0.0);
        CHECK(fraction <= 1.0);
        auto const nTotal = static_cast<double>(fix.problem.TrainingRange().Size());
        auto const nonFiniteCount = static_cast<std::size_t>(std::round(fraction * nTotal));
        auto constexpr expectedFraction = 0.5; // log(X1): NaN iff X1<=0, X1~U(-1,+1)
        CHECK_THAT(static_cast<double>(nonFiniteCount) / nTotal, Catch::Matchers::WithinRel(expectedFraction, 0.10));
    }

    SECTION("RMSE/MAE penalty is scaled by target stddev, not variance (regression: both are linear-error-unit "
            "metrics, variance is a squared-error-unit scale)")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        auto targetValues = fix.problem.TargetValues(fix.problem.TrainingRange());
        auto const targetStdDev = std::sqrt(
            vstat::univariate::accumulate<Operon::Scalar>(targetValues.begin(), targetValues.end()).variance);
        auto const nTotal = static_cast<double>(fix.problem.TrainingRange().Size());

        for (auto metric : std::initializer_list<ErrorMetric> { RMSE {}, MAE {} }) {
            Evaluator<DTable> loPen { &fix.problem, &dtable, metric, /*skipNonFinite=*/true,
                /*nonFinitePenaltyWeight=*/0.0 };
            Evaluator<DTable> hiPen { &fix.problem, &dtable, metric, /*skipNonFinite=*/true,
                /*nonFinitePenaltyWeight=*/0.5 };
            auto rLo = loPen(fix.rng, ind)[0];
            auto rHi = hiPen(fix.rng, ind)[0];
            CHECK(std::isfinite(rLo));
            CHECK(std::isfinite(rHi));

            auto const fraction = static_cast<double>(rHi - rLo) / (0.5 * targetStdDev); // weightHi - weightLo
            auto const nonFiniteCount = static_cast<std::size_t>(std::round(fraction * nTotal));
            auto constexpr expectedFraction = 0.5; // log(X1): NaN iff X1<=0, X1~U(-1,+1)
            CHECK_THAT(
                static_cast<double>(nonFiniteCount) / nTotal, Catch::Matchers::WithinRel(expectedFraction, 0.10));
        }
    }

    SECTION("SSE penalty is scaled by variance * finite-point-count, not variance alone (regression: SSE is a sum, not "
            "an average, of squared errors)")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> loPen { &fix.problem, &dtable, SSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        Evaluator<DTable> hiPen { &fix.problem, &dtable, SSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.5 };
        auto rLo = loPen(fix.rng, ind)[0];
        auto rHi = hiPen(fix.rng, ind)[0];
        CHECK(std::isfinite(rLo));
        CHECK(std::isfinite(rHi));

        auto targetValues = fix.problem.TargetValues(fix.problem.TrainingRange());
        auto const targetVariance
            = vstat::univariate::accumulate<Operon::Scalar>(targetValues.begin(), targetValues.end()).variance;
        auto const nTotal = fix.problem.TrainingRange().Size();
        // log(X1) is NaN for X1<=0, X1~U(-1,+1): ~half the points are non-finite.
        // penalty = penaltyWeight * (variance * finiteCount) * nonFiniteFraction
        auto constexpr expectedNonFiniteFraction = 0.5;
        auto const expectedFiniteCount = static_cast<double>(nTotal) * (1.0 - expectedNonFiniteFraction);
        auto const expectedDelta
            = 0.5 * targetVariance * expectedFiniteCount * expectedNonFiniteFraction; // weightHi - weightLo
        CHECK_THAT(static_cast<double>(rHi - rLo), Catch::Matchers::WithinRel(expectedDelta, 0.15));
    }

    SECTION("SSE/RMSE/MAE also support skipNonFinite_")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        for (auto metric : std::initializer_list<ErrorMetric> { SSE {}, RMSE {}, MAE {} }) {
            Evaluator<DTable> skipMode { &fix.problem, &dtable, metric, /*skipNonFinite=*/true,
                /*nonFinitePenaltyWeight=*/0.5 };
            auto r = skipMode(fix.rng, ind)[0];
            CHECK(std::isfinite(r));
            CHECK(r < EvaluatorBase::ErrMax);
        }
    }

    SECTION("R2/C2 support skipNonFinite_ with a dimensionless penalty")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        for (auto metric : std::initializer_list<ErrorMetric> { R2 {}, C2 {} }) {
            Evaluator<DTable> loPen { &fix.problem, &dtable, metric, /*skipNonFinite=*/true,
                /*nonFinitePenaltyWeight=*/0.0 };
            Evaluator<DTable> hiPen { &fix.problem, &dtable, metric, /*skipNonFinite=*/true,
                /*nonFinitePenaltyWeight=*/0.5 };

            auto const rLo = loPen(fix.rng, ind)[0];
            auto const rHi = hiPen(fix.rng, ind)[0];
            CHECK(std::isfinite(rLo));
            CHECK(std::isfinite(rHi));
            CHECK(rHi > rLo);

            auto const fraction = static_cast<double>(rHi - rLo) / 0.5;
            CHECK(fraction > 0.0);
            CHECK(fraction <= 1.0);
            CHECK_THAT(fraction, Catch::Matchers::WithinRel(0.5, 0.10));
        }
    }

    SECTION("all non-finite predictions are clamped instead of scoring as perfect SSE")
    {
        SkipNonFiniteFixture fix;
        auto t = InfixParser::ParseOrThrow("log(X1 - X1 - 1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> skipMode { &fix.problem, &dtable, SSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.0 };
        auto r = skipMode(fix.rng, ind)[0];
        CHECK(r == EvaluatorBase::ErrMax);
    }

    SECTION("non-finite target values do not poison skip-mode penalty variance")
    {
        SkipNonFiniteFixture fix;
        fix.data(0, EvaluatorFixture::Ncol - 1) = std::numeric_limits<Operon::Scalar>::quiet_NaN();
        auto t = InfixParser::ParseOrThrow("log(X1)", *fix.problem.GetDataset());
        auto ind = EvaluatorFixture::MakeIndividual(t);
        DTable dtable;

        Evaluator<DTable> skipMode { &fix.problem, &dtable, MSE {}, /*skipNonFinite=*/true,
            /*nonFinitePenaltyWeight=*/0.5 };
        auto r = skipMode(fix.rng, ind)[0];
        CHECK(std::isfinite(r));
        CHECK(r < EvaluatorBase::ErrMax);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Evaluator<DTable> (default R2/MSE/NMSE/MAE path) and the BIC/AIC evaluators
// that delegate to it - same oversized-scratch-buffer bug class as the MDL/
// FBF/Likelihood evaluators above (issue #114), but on the evaluator behind
// every R2/MSE/NMSE/MAE run plus BayesianInformationCriterionEvaluator/
// AkaikeInformationCriterionEvaluator. The buffer's unused tail is poisoned
// with NaN rather than left zeroed, so a wrong slice (reading/writing past
// TrainingRange().Size()) shows up as a non-finite result instead of
// accidentally matching by coincidence.
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("Evaluator<DTable>: oversized buffer matches exact-size buffer", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    auto ind = EvaluatorFixture::MakeIndividual(fix.tree); // imperfect fit: SSR > 0, scaling has real work to do

    auto makeOversizedBuf = [] {
        std::vector<Operon::Scalar> buf(EvaluatorFixture::Nrow + 50, std::numeric_limits<Operon::Scalar>::quiet_NaN());
        return buf;
    };

    SECTION("Scaling on (default)")
    {
        Evaluator<DTable> const ev { &fix.problem, &fix.dtable };

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        auto oversizedBuf = makeOversizedBuf();
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }

    SECTION("Scaling off")
    {
        fix.problem.SetLinearScalingEnabled(false);
        Evaluator<DTable> const ev { &fix.problem, &fix.dtable, MSE {} };

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        auto oversizedBuf = makeOversizedBuf();
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }

    SECTION("BayesianInformationCriterionEvaluator (delegates to Evaluator<DTable>)")
    {
        BayesianInformationCriterionEvaluator<DTable> const ev { &fix.problem, &fix.dtable };

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        auto oversizedBuf = makeOversizedBuf();
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }

    SECTION("AkaikeInformationCriterionEvaluator (delegates to Evaluator<DTable>)")
    {
        AkaikeInformationCriterionEvaluator<DTable> const ev { &fix.problem, &fix.dtable };

        std::vector<Operon::Scalar> exactBuf(EvaluatorFixture::Nrow);
        auto const exactResult = ev(fix.rng, ind, exactBuf);

        auto oversizedBuf = makeOversizedBuf();
        auto const oversizedResult = ev(fix.rng, ind, oversizedBuf);

        REQUIRE(exactResult.size() == 1);
        REQUIRE(oversizedResult.size() == 1);
        CHECK(std::isfinite(oversizedResult[0]));
        CHECK(oversizedResult[0] == exactResult[0]);
    }
}

TEST_CASE("BIC and AIC honor Problem linear scaling flag", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    auto tree = InfixParser::ParseOrThrow("X1", *fix.problem.GetDataset());
    for (auto& node : tree.Nodes()) {
        if (node.IsVariable()) {
            node.Value = static_cast<Operon::Scalar>(0.1);
        }
    }
    auto ind = EvaluatorFixture::MakeIndividual(tree);

    BayesianInformationCriterionEvaluator<DTable> const bic { &fix.problem, &fix.dtable };
    AkaikeInformationCriterionEvaluator<DTable> const aic { &fix.problem, &fix.dtable };

    fix.problem.SetLinearScalingEnabled(true);
    auto const bicScaled = bic(fix.rng, ind)[0];
    auto const aicScaled = aic(fix.rng, ind)[0];

    fix.problem.SetLinearScalingEnabled(false);
    auto const bicUnscaled = bic(fix.rng, ind)[0];
    auto const aicUnscaled = aic(fix.rng, ind)[0];

    REQUIRE(std::isfinite(bicScaled));
    REQUIRE(std::isfinite(bicUnscaled));
    REQUIRE(std::isfinite(aicScaled));
    REQUIRE(std::isfinite(aicUnscaled));
    CHECK(bicScaled != bicUnscaled);
    CHECK(aicScaled != aicUnscaled);
}

TEST_CASE("BIC and AIC penalize the parameter count", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    // Same predictions, one extra parameter: the constant 1 multiplies the sum exactly.
    auto const nParams = [](Operon::Tree const& t) {
        return std::ranges::count_if(t.Nodes(), &Operon::Node::Optimize);
    };
    auto const small = fix.tree;
    auto const large = [&]() -> Operon::Tree {
        auto t = InfixParser::ParseOrThrow("(X1 + X2 + X3) * 1", fix.ds);
        for (auto& node : t.Nodes()) {
            if (node.IsVariable()) {
                node.Value = static_cast<Operon::Scalar>(0.1);
            }
        }
        return t;
    }();
    REQUIRE(nParams(large) == nParams(small) + 1);

    auto const indSmall = EvaluatorFixture::MakeIndividual(small);
    auto const indLarge = EvaluatorFixture::MakeIndividual(large);
    auto const n = static_cast<double>(EvaluatorFixture::Nrow);

    BayesianInformationCriterionEvaluator<DTable> const bic { &fix.problem, &fix.dtable };
    AkaikeInformationCriterionEvaluator<DTable> const aic { &fix.problem, &fix.dtable };

    auto const dBic = static_cast<double>(bic(fix.rng, indLarge)[0]) - static_cast<double>(bic(fix.rng, indSmall)[0]);
    auto const dAic = static_cast<double>(aic(fix.rng, indLarge)[0]) - static_cast<double>(aic(fix.rng, indSmall)[0]);
    CHECK_THAT(dBic, Catch::Matchers::WithinAbs(std::log(n), 1e-2));
    CHECK_THAT(dAic, Catch::Matchers::WithinAbs(2.0, 1e-2));
}

TEST_CASE("BIC and AIC weigh the fit term by n * log(mse)", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    fix.problem.SetLinearScalingEnabled(false);

    auto const withWeight = [&](Operon::Scalar w) {
        auto t = fix.tree;
        for (auto& node : t.Nodes()) {
            if (node.IsVariable()) {
                node.Value = w;
            }
        }
        return EvaluatorFixture::MakeIndividual(t);
    };
    auto const a = withWeight(0.1F); // same structure, so the same parameter count
    auto const b = withWeight(0.5F);

    Evaluator<DTable> const mseEvaluator { &fix.problem, &fix.dtable, Operon::MSE {} };
    auto const mseA = static_cast<double>(mseEvaluator(fix.rng, a)[0]);
    auto const mseB = static_cast<double>(mseEvaluator(fix.rng, b)[0]);
    REQUIRE(mseA > 0);
    REQUIRE(mseB > 0);
    auto const expected = static_cast<double>(EvaluatorFixture::Nrow) * std::log(mseB / mseA);

    BayesianInformationCriterionEvaluator<DTable> const bic { &fix.problem, &fix.dtable };
    AkaikeInformationCriterionEvaluator<DTable> const aic { &fix.problem, &fix.dtable };
    CHECK(static_cast<double>(bic(fix.rng, b)[0]) - static_cast<double>(bic(fix.rng, a)[0])
        == Catch::Approx(expected).epsilon(1e-3));
    CHECK(static_cast<double>(aic(fix.rng, b)[0]) - static_cast<double>(aic(fix.rng, a)[0])
        == Catch::Approx(expected).epsilon(1e-3));
}

TEST_CASE("BIC and AIC score a model with non-finite predictions as ErrMax", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    fix.problem.SetLinearScalingEnabled(false);

    auto const ind = EvaluatorFixture::MakeIndividual(InfixParser::ParseOrThrow("log(X1)", fix.ds)); // X1 < 0 gives NaN

    BayesianInformationCriterionEvaluator<DTable> const bic { &fix.problem, &fix.dtable };
    AkaikeInformationCriterionEvaluator<DTable> const aic { &fix.problem, &fix.dtable };
    CHECK(bic(fix.rng, ind)[0] == EvaluatorBase::ErrMax);
    CHECK(aic(fix.rng, ind)[0] == EvaluatorBase::ErrMax);
}

TEST_CASE("BIC and AIC score a perfect fit as the best model", "[evaluator][information-criteria]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    fix.problem.SetLinearScalingEnabled(false); // the perfect tree has SSR = 0 exactly

    auto const perfect = EvaluatorFixture::MakeIndividual(fix.perfectTree);
    auto const imperfect = EvaluatorFixture::MakeIndividual(fix.tree);

    BayesianInformationCriterionEvaluator<DTable> const bic { &fix.problem, &fix.dtable };
    AkaikeInformationCriterionEvaluator<DTable> const aic { &fix.problem, &fix.dtable };

    for (auto const* ev : std::array<Operon::EvaluatorBase const*, 2> { &bic, &aic }) {
        auto const best = (*ev)(fix.rng, perfect)[0];
        auto const other = (*ev)(fix.rng, imperfect)[0];
        CHECK(std::isfinite(best));
        CHECK(best < EvaluatorBase::ErrMax);
        CHECK(best < other);
    }
}

TEST_CASE("Problem linear scaling flag toggles Evaluator behavior", "[evaluator]")
{
    EvaluatorFixture fix;
    Operon::Evaluator<EvaluatorFixture::DTable> ev { &fix.problem, &fix.dtable, Operon::MSE {} };
    auto ind = EvaluatorFixture::MakeIndividual(fix.tree);

    fix.problem.SetLinearScalingEnabled(true);
    auto const scaled = ev(fix.rng, ind)[0];

    fix.problem.SetLinearScalingEnabled(false);
    auto const raw = ev(fix.rng, ind)[0];

    REQUIRE(std::isfinite(scaled));
    REQUIRE(std::isfinite(raw));
    CHECK(scaled != raw);
    CHECK(scaled < raw);
}

TEST_CASE("FitLinearScaling span overload agrees with FitLeastSquares and omits non-finite rows", "[evaluator]")
{
    std::vector<Operon::Scalar> estimated { 1, 2, 3, 4 };
    std::vector<Operon::Scalar> target { 3, 5, 7, 9 };
    auto const scaling = Operon::FitLinearScaling(estimated, target, {}, /*omitNonFinite=*/false);
    auto const legacy = Operon::FitLeastSquares(estimated, target);
    CHECK(scaling.Scale == legacy.first);
    CHECK(scaling.Offset == legacy.second);

    std::vector<Operon::Scalar> withNonFiniteEstimated { 1, std::numeric_limits<Operon::Scalar>::quiet_NaN(), 2,
        std::numeric_limits<Operon::Scalar>::infinity(), 3 };
    std::vector<Operon::Scalar> withNonFiniteTarget { 3, 100, 5, 100, 7 };
    auto const omitted
        = Operon::FitLinearScaling(withNonFiniteEstimated, withNonFiniteTarget, {}, /*omitNonFinite=*/true);

    std::vector<Operon::Scalar> finiteEstimated { 1, 2, 3 };
    std::vector<Operon::Scalar> finiteTarget { 3, 5, 7 };
    auto const manual = Operon::FitLinearScaling(finiteEstimated, finiteTarget, {}, /*omitNonFinite=*/false);

    CHECK(omitted.Scale == Catch::Approx(manual.Scale));
    CHECK(omitted.Offset == Catch::Approx(manual.Offset));
    CHECK(omitted.Scale == Catch::Approx(2.0));
    CHECK(omitted.Offset == Catch::Approx(1.0));
}

// ──────────────────────────────────────────────────────────────────────────────
// EvaluatorBase::operator() (deducing-this) dispatch
//
// Regression coverage for the CRTP-to-deducing-this rewrite: the unbuffered
// 2-arg operator() overload must reach the *concrete derived* 3-arg
// override via std::invoke(self, ...) - not the base's own pure-virtual
// operator(), and not some other evaluator's override. Verified per class by
// checking the 2-arg result matches an independently-computed expectation
// (either a direct 3-arg call, or - for the one evaluator whose 3-arg body
// consumes RNG state - a separately-seeded but identical RNG sequence).
// ──────────────────────────────────────────────────────────────────────────────
TEST_CASE("EvaluatorBase::operator() dispatch reaches the concrete derived override", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    SECTION("UserDefinedEvaluator")
    {
        int calls = 0;
        Operon::UserDefinedEvaluator ev { &fix.problem,
            [&](Operon::RandomGenerator&, Operon::Individual const&) -> Operon::EvaluatorBase::ReturnType {
                ++calls;
                return { Operon::Scalar { 42 } };
            } };
        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const result = ev(fix.rng, ind); // 2-arg
        REQUIRE(result.size() == 1);
        CHECK(result[0] == Operon::Scalar { 42 });
        CHECK(calls == 1); // the 3-arg override's lambda ran exactly once, not zero or twice
    }

    SECTION("MultiEvaluator")
    {
        Operon::Evaluator<DTable> r2 { &fix.problem, &fix.dtable, Operon::R2 {} };
        Operon::Evaluator<DTable> mse { &fix.problem, &fix.dtable, Operon::MSE {} };
        Operon::MultiEvaluator me { &fix.problem };
        me.Add(&r2);
        me.Add(&mse);

        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const combined = me(fix.rng, ind); // 2-arg
        auto const expectedR2 = r2(fix.rng, ind);
        auto const expectedMse = mse(fix.rng, ind);

        REQUIRE(combined.size() == 2);
        CHECK(combined[0] == expectedR2[0]);
        CHECK(combined[1] == expectedMse[0]);
    }

    SECTION("MultiEvaluator aggregate")
    {
        // Aggregating a single-objective evaluator is a no-op regardless of
        // AggregateType (min/max/median/mean of one element is that
        // element), so the 2-arg result must equal the wrapped evaluator's
        // own 2-arg result exactly.
        Operon::Evaluator<DTable> inner { &fix.problem, &fix.dtable, Operon::MSE {} };
        Operon::MultiEvaluator me { &fix.problem };
        me.Add(&inner);
        me.SetAggregateType(Operon::MultiEvaluator::AggregateType::Mean);

        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        auto const aggregated = me(fix.rng, ind); // 2-arg
        auto const expected = inner(fix.rng, ind);

        REQUIRE(aggregated.size() == 1);
        CHECK(aggregated[0] == expected[0]);
    }

    SECTION("DiversityEvaluator")
    {
        // The 3-arg override consumes RNG state (Operon::Random::Sample per
        // sample), so two independently-seeded-but-identical RandomGenerator
        // instances must produce bit-identical results if the 2-arg path
        // reaches the same code as a direct 3-arg call.
        Operon::DiversityEvaluator dv { &fix.problem };
        std::vector<Operon::Individual> pop {
            EvaluatorFixture::MakeIndividual(fix.tree),
            EvaluatorFixture::MakeIndividual(fix.perfectTree),
        };
        dv.Prepare(pop);

        auto ind = EvaluatorFixture::MakeIndividual(fix.tree);
        Operon::RandomGenerator rngA { 123 };
        Operon::RandomGenerator rngB { 123 };

        auto const via2Arg = dv(rngA, ind); // 2-arg
        std::vector<Operon::Scalar> buf(fix.problem.TrainingRange().Size());
        auto const via3Arg = dv(rngB, ind, buf); // 3-arg, direct

        REQUIRE(via2Arg.size() == 1);
        REQUIRE(via3Arg.size() == 1);
        CHECK(std::isfinite(via2Arg[0]));
        CHECK(via2Arg[0] == via3Arg[0]);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Evaluator contract: operator() is the sole execution path
// ──────────────────────────────────────────────────────────────────────────────
static_assert(!CanCallEvaluatePhase<Evaluator<ScalarDispatch>>);
static_assert(!CanCallEvaluatePhase<MultiEvaluator>);
static_assert(!CanCallEvaluatePhase<PredictionCountingEvaluator>);
static_assert(!CanCallScorePhase<Evaluator<ScalarDispatch>>);
static_assert(!CanCallScorePhase<MultiEvaluator>);
static_assert(!CanCallScorePhase<UserDefinedEvaluator>);
static_assert(!CanCallScorePhase<DiversityEvaluator>);
static_assert(!CanCallRestorationHook<Evaluator<ScalarDispatch>>);
static_assert(!CanCallRestorationHook<MultiEvaluator>);

TEST_CASE("Evaluator two-phase contract edge cases", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;

    SECTION("CallCount increments even when Evaluate fails")
    {
        // X99 is not in fix.ds; Evaluate will fail with a missing-variable error.
        Evaluator<DTable> const ev { &fix.problem, &fix.dtable };
        auto ind = EvaluatorFixture::MakeIndividual(Operon::InfixParser::ParseOrThrow("X1", fix.ds));
        // Corrupt the variable hash so the dispatch table lookup fails at runtime.
        ind.Genotype.Nodes().front().HashValue = static_cast<Operon::Hash>(0xDEADBEEFDEADBEEFULL);

        auto const initialCount = ev.CallCount.load();
        auto const fit = ev(fix.rng, ind);

        REQUIRE(fit.size() == ev.ObjectiveCount());
        REQUIRE(fit[0] == EvaluatorBase::ErrMax);
        REQUIRE(ev.CallCount.load() == initialCount + 1);
    }

    SECTION("a failing child keeps the composed vector width and every CallCount moves exactly once")
    {
        Evaluator<DTable> const mse { &fix.problem, &fix.dtable, MSE {} };
        Evaluator<DTable> const nmse { &fix.problem, &fix.dtable, NMSE {} };
        MultiEvaluator multi { &fix.problem };
        multi.Add(&mse);
        multi.Add(&nmse);

        auto ind = EvaluatorFixture::MakeIndividual(Operon::InfixParser::ParseOrThrow("X1", fix.ds));
        ind.Genotype.Nodes().front().HashValue = static_cast<Operon::Hash>(0xDEADBEEFDEADBEEFULL);

        auto const fit = multi(fix.rng, ind);
        REQUIRE(fit.size() == multi.ObjectiveCount());
        CHECK(fit[0] == EvaluatorBase::ErrMax);
        CHECK(fit[1] == EvaluatorBase::ErrMax);
        CHECK(multi.CallCount.load() == 1);
        CHECK(mse.CallCount.load() == 1);
        CHECK(nmse.CallCount.load() == 1);
    }
}

TEST_CASE("MultiEvaluator invokes children only through operator() and is order independent", "[evaluator]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    Evaluator<DTable> const mse { &fix.problem, &fix.dtable, MSE {} };
    Evaluator<DTable> const nmse { &fix.problem, &fix.dtable, NMSE {} };
    Operon::TreePropertyEvaluator const length { &fix.problem,
        [](Operon::Tree const& t) { return static_cast<Operon::Scalar>(t.Length()); } };
    auto const ind = EvaluatorFixture::MakeIndividual(fix.tree);
    std::vector<Operon::Scalar> buf(fix.problem.TrainingRange().Size());

    auto const expectedMse = mse(fix.rng, ind, buf)[0];
    auto const expectedNmse = nmse(fix.rng, ind, buf)[0];
    auto const expectedLength = length(fix.rng, ind, buf)[0];

    SECTION("one call increments the composition and each child exactly once")
    {
        MultiEvaluator multi { &fix.problem };
        multi.Add(&mse);
        multi.Add(&length);
        multi.Add(&nmse);
        auto const mseBefore = mse.CallCount.load();
        auto const lengthBefore = length.CallCount.load();
        auto const nmseBefore = nmse.CallCount.load();

        auto const fit = multi(fix.rng, ind, buf);
        REQUIRE(fit.size() == 3);
        CHECK(fit[0] == expectedMse);
        CHECK(fit[1] == expectedLength);
        CHECK(fit[2] == expectedNmse);
        CHECK(multi.CallCount.load() == 1);
        CHECK(mse.CallCount.load() == mseBefore + 1);
        CHECK(length.CallCount.load() == lengthBefore + 1);
        CHECK(nmse.CallCount.load() == nmseBefore + 1);
    }

    SECTION("reordering the children only reorders the objectives")
    {
        MultiEvaluator forward { &fix.problem };
        forward.Add(&mse);
        forward.Add(&length);
        forward.Add(&nmse);
        MultiEvaluator reversed { &fix.problem };
        reversed.Add(&nmse);
        reversed.Add(&length);
        reversed.Add(&mse);

        auto const a = forward(fix.rng, ind, buf);
        auto const b = reversed(fix.rng, ind, buf);
        REQUIRE(a.size() == 3);
        REQUIRE(b.size() == 3);
        CHECK(a[0] == b[2]);
        CHECK(a[1] == b[1]);
        CHECK(a[2] == b[0]);
    }

    SECTION("a nested composition equals the flat one")
    {
        MultiEvaluator inner { &fix.problem };
        inner.Add(&length);
        inner.Add(&nmse);
        MultiEvaluator outer { &fix.problem };
        outer.Add(&mse);
        outer.Add(&inner);

        auto const fit = outer(fix.rng, ind, buf);
        REQUIRE(fit.size() == outer.ObjectiveCount());
        REQUIRE(fit.size() == 3);
        CHECK(fit[0] == expectedMse);
        CHECK(fit[1] == expectedLength);
        CHECK(fit[2] == expectedNmse);
        CHECK(inner.CallCount.load() == 1);
    }
}

TEST_CASE("Evaluator fits its linear scaling under the problem's declared policy", "[evaluator][scaling]")
{
    EvaluatorFixture fix;
    using DTable = EvaluatorFixture::DTable;
    auto const ind = EvaluatorFixture::MakeIndividual(InfixParser::ParseOrThrow("3 - 0.5 * (X1 + X2 + X3)", fix.ds));
    auto const expected = FitLinearScaling(ind.Genotype, fix.problem, fix.dtable, fix.problem.TrainingRange());
    REQUIRE(expected);
    REQUIRE_THAT(expected->Scale, Catch::Matchers::WithinRel(-2.0, 1e-3));
    REQUIRE_THAT(expected->Offset, Catch::Matchers::WithinRel(6.0, 1e-3));

    Evaluator<DTable> const ev { &fix.problem, &fix.dtable, MSE {} };
    CHECK_THAT(static_cast<double>(ev(fix.rng, ind)[0]), Catch::Matchers::WithinAbs(0.0, 1e-4));

    SECTION("disabled scaling is respected")
    {
        fix.problem.SetLinearScalingEnabled(false);
        CHECK(ev(fix.rng, ind)[0] > 1.0F);
    }

    SECTION("skipNonFinite is scoring-only and must agree with the problem's fitting policy")
    {
        CHECK_THROWS_AS(
            (Evaluator<DTable> { &fix.problem, &fix.dtable, NMSE {}, /*skipNonFinite=*/true }), std::invalid_argument);

        fix.problem.SetLinearScalingOmitsNonFinite(true);
        Evaluator<DTable> const skip { &fix.problem, &fix.dtable, NMSE {}, /*skipNonFinite=*/true };
        CHECK_THAT(static_cast<double>(skip(fix.rng, ind)[0]), Catch::Matchers::WithinAbs(0.0, 1e-4));

        fix.problem.SetLinearScalingOmitsNonFinite(false);
        fix.problem.SetLinearScalingEnabled(false);
        CHECK_NOTHROW((Evaluator<DTable> { &fix.problem, &fix.dtable, NMSE {}, /*skipNonFinite=*/true }));
    }
}

} // namespace Operon::Test
