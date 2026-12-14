// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#ifndef OPERON_ALGORITHMS_ENUMERATION_HPP
#define OPERON_ALGORITHMS_ENUMERATION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gsl/pointers>
#include <gtl/phmap.hpp>

#include "operon/algorithms/content_hash.hpp"
#include "operon/algorithms/domain_pruning.hpp"
#include "operon/algorithms/enumeration_canonicalizer.hpp" // for CanonicalizeEnumerationTree
#include "operon/algorithms/stoppable.hpp" // for Operon::ReportCallback, StoppableAlgorithm
#include "operon/core/grammar.hpp"
#include "operon/core/tree.hpp"
#include "operon/cache/zobrist.hpp"
#include "operon/information_criteria/minimum_description_length.hpp" // for ParameterDescriptionLength
#include "operon/operators/evaluator.hpp" // for EvaluatorBase, Individual, detail::ProfileSigma, FitLinearScaling
#include "operon/operators/local_search.hpp" // for CoefficientOptimizer, OptimizerBase/FitResult/FitFailure fwd decls
#include "operon/operon_export.hpp"
#include "operon/random/random.hpp"

// forward declaration - keeps taskflow.hpp (heavy) out of this public header; only enumeration.cpp/nsga2.cpp-style
// .cpp files that actually build a Taskflow need the full definition.
namespace tf {
class Executor;
}

namespace Operon {

// Counts all non-Constant nodes.
[[nodiscard]] OPERON_EXPORT auto SymbolicComplexity(Operon::Tree const& tree) noexcept -> std::size_t;

// Bottom-up grammar enumerator. Build deduplicates reduced trees; fitting and ranking occur separately.
class OPERON_EXPORT EnumerationEngine {
public:
    EnumerationEngine(Operon::Grammar grammar, std::size_t maxComplexity, Operon::RandomGenerator& rng,
        DomainPruningConfig pruning = {});

    // Builds ordered budget levels; each level parallelizes candidate construction.
    void Build(tf::Executor& executor, Operon::ReportCallback shouldStop = {});

    // Uses `threads` workers; zero selects hardware concurrency.
    void Build(Operon::ReportCallback shouldStop = {}, std::size_t threads = 0);

    [[nodiscard]] auto Bucket(GrammarSymbol nt, std::size_t budget) const -> std::span<Operon::Tree const>;

    [[nodiscard]] auto GetGrammar() const -> Operon::Grammar const& { return grammar_; }
    [[nodiscard]] auto MaxComplexity() const -> std::size_t { return maxComplexity_; }

private:
    void SeedTerminals();
    void ProcessNonterminal(tf::Executor& executor, GrammarSymbol nt, std::size_t budget);
    auto TryInsert(GrammarSymbol nt, Operon::Tree tree) -> bool;

    Operon::Grammar grammar_;
    std::size_t maxComplexity_;
    std::size_t workingCeiling_;
    Operon::Zobrist zobrist_;
    std::vector<std::vector<std::vector<Operon::Tree>>> buckets_;
    std::vector<std::vector<gtl::parallel_flat_hash_set_m<Operon::Hash>>> seen_;
    DomainPruningConfig pruning_;
    std::vector<std::vector<std::mutex>> bucketMutex_;
};

// Candidate ranking criterion.
enum class EnumerationRanking : uint8_t {
    MinimumDescriptionLength,
    Objective,
};

struct EnumerationConfig {
    std::size_t MaxComplexity { 20 };
    std::size_t TopK { 10 }; // how many best-fitness models to retain (see GrammarEnumerationAlgorithm::BestTrees)
    EnumerationRanking Ranking { EnumerationRanking::MinimumDescriptionLength };
    // Scratch-buffer size required by the scorer. Callers must set this to at
    // least the scorer's training-range size before Run().
    std::size_t EvaluationBufferSize { 0 };
    DomainPruningConfig Pruning {};
};

// Lower scores are better. MDL uses bits; objective mode leaves component fields NaN.
struct EnumerationScore {
    Operon::Scalar Score {};
    double NegativeLogLikelihood { std::numeric_limits<double>::quiet_NaN() };
    double ParameterCodeBits { std::numeric_limits<double>::quiet_NaN() };
    double StructureCodeBits { std::numeric_limits<double>::quiet_NaN() };
};

using EnumerationScorer
    = Operon::MoveOnlyFunction<EnumerationScore(Operon::RandomGenerator&, Tree const&, double, Span<Scalar>)>;

// Builds an MDL scorer. Empty sigma profiles Gaussian noise; otherwise sigma is fixed
// (one entry, or one per training row). A non-empty sigma is validated once, here:
// every entry must be finite and positive, else std::invalid_argument is thrown at
// construction so a static caller misconfiguration surfaces before enumeration starts
// instead of from a Taskflow worker mid-run. A sigma length that matches neither 1 nor
// the per-candidate row count cannot be known until scoring and still throws there.
template <typename DTable, Concepts::Likelihood Lik>
    requires Concepts::HasFisherDiagonal<Lik>
auto MakeMdlScorer(gsl::not_null<Operon::Problem const*> problem, gsl::not_null<DTable const*> dtable,
    std::vector<Operon::Scalar> sigma = {}) -> EnumerationScorer
{
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        if (!std::isfinite(static_cast<double>(sigma[i])) || sigma[i] <= Operon::Scalar { 0 }) {
            throw std::invalid_argument("MakeMdlScorer: sigma[" + std::to_string(i) + "] must be finite and positive");
        }
    }
    return [problem, dtable, sigma = std::move(sigma)](Operon::RandomGenerator& /*rng*/, Operon::Tree const& tree,
               double structureBits, Operon::Span<Operon::Scalar> buf) -> EnumerationScore {
        auto const trainingRange = problem->TrainingRange();
        auto const* dataset = problem->GetDataset();
        auto parameters = tree.GetCoefficients();

        EXPECT(buf.size() >= trainingRange.Size());
        auto yPred = buf.subspan(0, trainingRange.Size());
        Operon::Interpreter<Operon::Scalar, DTable> const interpreter { dtable.get(), dataset, &tree };
        auto evaluated = interpreter.Evaluate(parameters, trainingRange, yPred);
        if (!evaluated) {
            throw std::runtime_error(FormatInterpreterError(evaluated.error()));
        }

        auto yTrue = problem->TargetValues(trainingRange);
        auto const weights = problem->Weights(trainingRange).value_or(Operon::Span<Operon::Scalar const> {});
        std::optional<Operon::LinearScaling> scaling {};
        if (problem->LinearScalingEnabled()) {
            scaling = Operon::FitLinearScaling(yPred, yTrue, weights, problem->LinearScalingOmitsNonFinite());
            scaling->ApplyInPlace(yPred);
        }

        Operon::Scalar profiledSigma {};
        if (sigma.empty() && Lik::UsesSigma) {
            profiledSigma = Operon::detail::ProfileSigma(yPred, yTrue);
        }
        auto const effectiveSigma = (sigma.empty() && Lik::UsesSigma)
            ? Operon::Span<Operon::Scalar const> { &profiledSigma, 1 }
            : Operon::Span<Operon::Scalar const> { sigma };

        auto const columns = parameters.size();
        auto jacobianStorage = std::vector<Operon::Scalar>(trainingRange.Size() * columns);
        using Extents = std::dextents<MemoryIndex, 2>;
        using Mapping = std::layout_stride::mapping<Extents>;
        // Column stride must stay nonzero for an empty training range (extent 0
        // addresses no element, but a zero stride violates layout_stride preconditions).
        auto const columnStride = std::max<MemoryIndex>(trainingRange.Size(), MemoryIndex { 1 });
        auto jacobianView = ScalarMatrixView { jacobianStorage.data(),
            Mapping { Extents { trainingRange.Size(), columns }, std::array<MemoryIndex, 2> { 1, columnStride } } };
        if (auto result = interpreter.JacRev(parameters, trainingRange, jacobianStorage); !result) {
            throw std::runtime_error(FormatInterpreterError(result.error()));
        }
        if (scaling) {
            for (std::size_t row = 0; row < trainingRange.Size(); ++row) {
                for (std::size_t column = 0; column < columns; ++column) {
                    At(jacobianView, row, column) *= static_cast<Operon::Scalar>(scaling->Scale);
                }
            }
        }
        auto fisherDiagonal = std::vector<Operon::Scalar>(columns);
        if (auto result = Lik::ComputeFisherDiagonal(yPred, jacobianView, effectiveSigma, fisherDiagonal); !result) {
            // Candidate-local numerical failures must not abort Taskflow's
            // enumeration. This includes an overflowing Fisher accumulation
            // and a non-finite profiled Gaussian sigma; both reached MDL as
            // NaN through the legacy Eigen facade and ranked at ErrMax.
            // Caller-supplied sigma values are rejected at MakeMdlScorer
            // construction; a length mismatch (InvalidShape) is only knowable
            // per candidate and still throws here.
            if (result.error().Code == FisherErrorCode::NonFiniteResult
                || (sigma.empty() && Lik::UsesSigma && result.error().Code == FisherErrorCode::InvalidSigma)) {
                return EnumerationScore { .Score = EvaluatorBase::ErrMax };
            }
            throw std::runtime_error("failed to compute Fisher diagonal");
        }

        auto const nllNats = static_cast<double>(Lik::ComputeLikelihood(yPred, yTrue, effectiveSigma));
        auto const paramNats = Operon::ParameterDescriptionLength(parameters, fisherDiagonal);

        constexpr double Ln2 = 0.6931471805599453094;
        auto const paramBits = paramNats / Ln2;
        auto score = (nllNats / Ln2) + paramBits + structureBits;
        if (!std::isfinite(score)) {
            score = static_cast<double>(EvaluatorBase::ErrMax);
        }

        return EnumerationScore {
            .Score = static_cast<Operon::Scalar>(score),
            .NegativeLogLikelihood = nllNats,
            .ParameterCodeBits = paramBits,
            .StructureCodeBits = structureBits,
        };
    };
}

// Builds a scalar objective scorer; multi-objective evaluators are rejected.
[[nodiscard]] OPERON_EXPORT auto MakeObjectiveScorer(gsl::not_null<Operon::EvaluatorBase const*> evaluator)
    -> EnumerationScorer;

// Ranked canonical representative.
struct EnumerationResult {
    Operon::Scalar Score {};
    double NegativeLogLikelihood { std::numeric_limits<double>::quiet_NaN() };
    double ParameterCodeBits { std::numeric_limits<double>::quiet_NaN() };
    double StructureCodeBits { std::numeric_limits<double>::quiet_NaN() };
    std::string CanonicalKey;
    Operon::Tree Tree;
};

// Builds, groups, fits, and ranks grammar-enumerated candidates.
class OPERON_EXPORT GrammarEnumerationAlgorithm : public StoppableAlgorithm {
public:
    GrammarEnumerationAlgorithm(EnumerationConfig config, Operon::Grammar grammar,
        gsl::not_null<Operon::OptimizerBase const*> optimizer, EnumerationScorer scorer, Operon::RandomGenerator& rng);

    void Run(tf::Executor& executor, Operon::RandomGenerator& rng, Operon::ReportCallback report = {});
    void Run(Operon::RandomGenerator& rng, Operon::ReportCallback report = {}, std::size_t threads = 0);

    // Results are sorted by score, then canonical key, and capped at TopK.
    [[nodiscard]] auto BestTrees() const -> std::span<EnumerationResult const> { return best_; }

    [[nodiscard]] auto GetEngine() const -> EnumerationEngine const& { return engine_; }

private:
    void ConsiderBest(EnumerationResult result);

    EnumerationConfig config_;
    EnumerationEngine engine_;
    gsl::not_null<Operon::OptimizerBase const*> optimizer_;
    EnumerationScorer scorer_;
    std::vector<EnumerationResult> best_;
};

} // namespace Operon

#endif
