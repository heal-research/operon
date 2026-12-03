// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <taskflow/algorithm/reduce.hpp>
#include <taskflow/taskflow.hpp>
#include <thread>
#include <unordered_map>

#include "operon/algorithms/nsga2.hpp"
#include "operon/core/contracts.hpp"
#include "operon/core/problem.hpp"
#include "operon/core/version.hpp"
#include "operon/formatter/formatter.hpp"
#include "operon/hash/hash.hpp"
#include "operon/hash/sha256.hpp"
#include "operon/cache/zobrist.hpp"
#include "operon/interpreter/interpreter.hpp"
#include "operon/operators/creator.hpp"
#include "operon/operators/crossover.hpp"
#include "operon/operators/evaluator.hpp"
#include "operon/operators/generator.hpp"
#include "operon/operators/initializer.hpp"
#include "operon/operators/linear_scaling.hpp"
#include "operon/operators/mutation.hpp"
#include "operon/operators/non_dominated_sorter.hpp"
#include "operon/operators/reinserter.hpp"
#include "operon/operators/selector.hpp"
#include "operon/operators/shape_constrained_evaluator.hpp"
#include "operon/optimizer/likelihood/gaussian_likelihood.hpp"
#include "operon/optimizer/likelihood/poisson_likelihood.hpp"
#include "operon/optimizer/optimizer.hpp"
#include "operon/optimizer/solvers/sgd.hpp"

#include "cli_error.hpp"
#include "final_record.hpp"
#include "jit_setup.hpp"
#include "operator_factory.hpp"
#include "pareto_front.hpp"
#include "probes_config.hpp"
#include "reporter.hpp"
#include "resolved_config.hpp"
#include "shape_constraints_config.hpp"
#include "stop_signal.hpp"
#include "util.hpp"

namespace {
template <typename EvaluatorType>
auto MakeCriterion(std::shared_ptr<EvaluatorType> eval) -> Operon::ModelCriterion
{
    auto const trainSize = eval->GetProblem()->TrainingRange().Size();
    return [eval = std::move(eval), rng = Operon::RandomGenerator(0), buf = std::vector<Operon::Scalar>(trainSize)](
               Operon::Individual const& ind) mutable -> Operon::Scalar {
        return (*eval)(rng, ind, Operon::Span<Operon::Scalar> { buf.data(), buf.size() })[0];
    };
}

// Per-generation progress report: the best member under `criterion` among the individuals whose stored Rank is 0
// (ranks refer to the last sorted population, so this is an inexpensive approximation of the retained front).
auto FrontSelect(Operon::ModelCriterion const& criterion, Operon::Span<Operon::Individual const> pop)
    -> Operon::Individual
{
    Operon::Individual const* best { nullptr };
    auto bestVal = std::numeric_limits<Operon::Scalar>::max();
    for (auto const& ind : pop) {
        if (ind.Rank != 0) {
            continue;
        }
        auto const r = criterion(ind);
        if (!best || r < bestVal) {
            bestVal = r;
            best = &ind;
        }
    }
    return best ? *best : pop.front();
}

auto RunNsgp(cxxopts::ParseResult const& result, Operon::Cli::FinalRun& finalRun, Operon::Span<char* const> argv) -> int
{
    // parse and set default values
    Operon::GeneticAlgorithmConfig config {};
    config.Generations = Operon::GetLimit(result, "generations");
    config.PopulationSize = result["population-size"].as<size_t>();
    config.PoolSize = result["pool-size"].as<size_t>();
    config.Epsilon = result["epsilon"].as<Operon::Scalar>();
    config.Evaluations = Operon::GetLimit(result, "evaluations");
    config.Iterations = result["iterations"].as<size_t>();
    config.CrossoverProbability = result["crossover-probability"].as<Operon::Scalar>();
    config.MutationProbability = result["mutation-probability"].as<Operon::Scalar>();
    config.LocalSearchProbability = result["local-search-probability"].as<Operon::Scalar>();
    config.LamarckianProbability = result["lamarckian-probability"].as<Operon::Scalar>();
    config.TimeLimit = result["timelimit"].as<size_t>();
    config.Seed = std::random_device {}();
    finalRun.SetConfig(config);
    finalRun.ExpectFront();

    // parse remaining config options
    Operon::Range trainingRange;
    Operon::Range testRange;
    std::unique_ptr<Operon::Dataset> dataset;
    std::string targetName;
    bool showPrimitiveSet = false;
    auto threads = std::thread::hardware_concurrency();
    auto primitiveSetConfig = Operon::PrimitiveSet::Arithmetic;

    auto maxLength = result["maxlength"].as<size_t>();
    auto maxDepth = result["maxdepth"].as<size_t>();
    auto crossoverInternalProbability = result["crossover-internal-probability"].as<Operon::Scalar>();
    Operon::ShapeBoundOptions shapeBoundOptions {};

    auto symbolic = result["symbolic"].as<bool>();
    try {
        shapeBoundOptions = Operon::ParseShapeBoundOptions(result["shape-bound-mode"].as<std::string>());
        // validated even without --transposition-cache, so a typo is not silently ignored
        auto const cacheOptions = Operon::ZobristOptions { .MaxAge = result["cache-max-age"].as<size_t>(),
            .Visibility = Operon::ParseCacheVisibility(result["cache-visibility"].as<std::string>()) };
        for (const auto& kv : result.arguments()) {
            const auto& key = kv.key();
            const auto& value = kv.value();

            if (key == "dataset") {
                dataset = std::make_unique<Operon::Dataset>(value, true);
            }
            if (key == "seed") {
                config.Seed = kv.as<size_t>();
            }
            if (key == "train") {
                trainingRange = Operon::ParseRange(value);
            }
            if (key == "test") {
                testRange = Operon::ParseRange(value);
            }
            if (key == "target") {
                targetName = value;
            }
            if (key == "maxlength") {
                maxLength = kv.as<size_t>();
            }
            if (key == "maxdepth") {
                maxDepth = kv.as<size_t>();
            }
            if (key == "enable-symbols") {
                auto mask = Operon::ParsePrimitiveSetConfig(value);
                primitiveSetConfig |= mask;
            }
            if (key == "disable-symbols") {
                auto mask = ~Operon::ParsePrimitiveSetConfig(value);
                primitiveSetConfig &= mask;
            }
            if (key == "threads") {
                threads = static_cast<decltype(threads)>(kv.as<size_t>());
            }
            if (key == "show-primitives") {
                showPrimitiveSet = true;
            }
        }

        if (showPrimitiveSet) {
            finalRun.Abandon(); // prints the primitive set and exits: nothing to record
            Operon::PrintPrimitives(primitiveSetConfig);
            return EXIT_SUCCESS;
        }

        // set the target
        auto const target = Operon::ResolveTarget(*dataset, targetName);
        auto const rows { dataset->Rows<std::size_t>() };
        Operon::SetupRanges(result, *dataset, trainingRange, testRange);
        // validate training range
        if (trainingRange.Start() >= rows || trainingRange.End() > rows) {
            fmt::print(stderr, "error: the training range {}:{} exceeds the available data range ({} rows)\n",
                trainingRange.Start(), trainingRange.End(), dataset->Rows());
            return EXIT_FAILURE;
        }

        if (trainingRange.Start() > trainingRange.End()) {
            fmt::print(stderr, "error: invalid training range {}:{}\n", trainingRange.Start(), trainingRange.End());
            return EXIT_FAILURE;
        }

        auto inputs = Operon::BuildInputs(result, *dataset, target.Hash);
        Operon::Problem problem(std::move(dataset));
        problem.SetTrainingRange(trainingRange);
        problem.SetTestRange(testRange);
        problem.SetTarget(target.Hash);
        problem.SetInputs(inputs);
        problem.SetLinearScalingEnabled(result["linear-scaling"].as<bool>());
        problem.SetLinearScalingOmitsNonFinite(result["skip-nonfinite"].as<bool>());
        problem.ConfigurePrimitiveSet(primitiveSetConfig);

        auto [creator, creatorMaxLength, creatorMinDepth, creatorMaxDepth]
            = ParseCreator(result["creator"].as<std::string>(), problem.GetPrimitiveSet(), problem.GetInputs(),
                maxLength, result["creator-mindepth"].as<std::size_t>(), result["creator-maxdepth"].as<std::size_t>());

        auto [amin, amax] = problem.GetPrimitiveSet().FunctionArityLimits();
        Operon::UniformTreeInitializer treeInitializer(creator.get());
        treeInitializer.ParameterizeDistribution(amin + 1, creatorMaxLength);
        treeInitializer.SetMinDepth(creatorMinDepth);
        treeInitializer.SetMaxDepth(creatorMaxDepth); // NOLINT

        std::unique_ptr<Operon::CoefficientInitializerBase> coeffInitializer;
        std::unique_ptr<Operon::MutatorBase> onePoint;
        std::unique_ptr<Operon::MutatorBase> multiPoint;
        if (symbolic) {
            using Dist = std::uniform_int_distribution<int>;
            coeffInitializer = std::make_unique<Operon::CoefficientInitializer<Dist>>();
            int constexpr range { 5 };
            dynamic_cast<Operon::CoefficientInitializer<Dist>*>(coeffInitializer.get())
                ->ParameterizeDistribution(-range, +range);
            onePoint = std::make_unique<Operon::OnePointMutation<Dist>>();
            dynamic_cast<Operon::OnePointMutation<Dist>*>(onePoint.get())->ParameterizeDistribution(-range, +range);
            multiPoint = std::make_unique<Operon::MultiPointMutation<Dist>>();
            dynamic_cast<Operon::MultiPointMutation<Dist>*>(multiPoint.get())->ParameterizeDistribution(-range, +range);
        } else {
            using Dist = std::normal_distribution<Operon::Scalar>;
            coeffInitializer = std::make_unique<Operon::CoefficientInitializer<Dist>>();
            dynamic_cast<Operon::NormalCoefficientInitializer*>(coeffInitializer.get())
                ->ParameterizeDistribution(Operon::Scalar { 0 }, Operon::Scalar { 1 });
            onePoint = std::make_unique<Operon::OnePointMutation<Dist>>();
            dynamic_cast<Operon::OnePointMutation<Dist>*>(onePoint.get())
                ->ParameterizeDistribution(Operon::Scalar { 0 }, Operon::Scalar { 1 });
            multiPoint = std::make_unique<Operon::MultiPointMutation<Dist>>();
            dynamic_cast<Operon::MultiPointMutation<Dist>*>(multiPoint.get())
                ->ParameterizeDistribution(Operon::Scalar { 0 }, Operon::Scalar { 1 });
        }

        Operon::SubtreeCrossover crossover { crossoverInternalProbability, maxDepth, maxLength };
        Operon::MultiMutation mutator {};

        Operon::ChangeVariableMutation changeVar { problem.GetInputs() };
        Operon::ChangeFunctionMutation changeFunc { problem.GetPrimitiveSet() };
        Operon::ReplaceSubtreeMutation replaceSubtree { creator.get(), coeffInitializer.get(), maxDepth, maxLength };
        Operon::InsertSubtreeMutation insertSubtree { creator.get(), coeffInitializer.get(), maxDepth, maxLength };
        Operon::RemoveChildMutation removeChild { problem.GetPrimitiveSet() };
        Operon::RemoveSubtreeMutation removeSubtree { creator.get(), coeffInitializer.get(), maxDepth };
        Operon::ShuffleSubtreesMutation shuffleSubtrees;
        Operon::DiscretePointMutation discretePoint;
        for (auto v : Operon::Math::Constants) {
            discretePoint.Add(static_cast<Operon::Scalar>(v), 1);
        }

        std::unordered_map<std::string, Operon::MutatorBase*> const availableMutators {
            { "onepoint", onePoint.get() },
            { "multipoint", multiPoint.get() },
            { "changevar", &changeVar },
            { "changefunc", &changeFunc },
            { "replacesubtree", &replaceSubtree },
            { "insertsubtree", &insertSubtree },
            { "removechild", &removeChild },
            { "removesubtree", &removeSubtree },
            { "discretepoint", &discretePoint },
            { "shuffle", &shuffleSubtrees },
        };
        std::vector<Operon::MutatorWeight> mutatorWeights;
        Operon::ParseMutators(result["mutators"].as<std::string>(), availableMutators, mutator, mutatorWeights);

        Operon::ScalarDispatch dtable;
        // DynamicPrimitives::Saxpy<Operon::Scalar, Operon::Backend::BatchSize<Operon::Scalar>> f{};
        // dtable.RegisterCallable(12345UL, f, f);

        auto const jitMode = result["jit"].as<std::string>(); // "all", "jac", or ""
        if (jitMode == "all" && result["skip-nonfinite"].as<bool>()) {
            throw std::invalid_argument("--skip-nonfinite is not supported with --jit=all");
        }

        Operon::TreePropertyEvaluator lengthEvaluator(
            &problem, [](Operon::Tree const& tree) { return static_cast<Operon::Scalar>(tree.Length()); },
            static_cast<Operon::Scalar>(maxLength));
        lengthEvaluator.SetObjectiveName("length");
        // Operon::EntropyEvaluator entropyEvaluator(&problem);

        auto loadedShapeConstraints = Operon::LoadShapeConstraints(result.contains("shape-constraints-config")
                ? result["shape-constraints-config"].as<std::string>()
                : std::string {});
        if (!loadedShapeConstraints) {
            return Operon::Cli::Report(loadedShapeConstraints.error());
        }
        auto shapeConstraints = std::move(*loadedShapeConstraints);
        if (!shapeConstraints && result.count("shape-enforcement") != 0) {
            throw std::invalid_argument("--shape-enforcement requires --shape-constraints-config");
        }
        // --shape-constraints-config domain bounds are raw feature-space values,
        // resolved into the constraint evaluators here (before --standardize runs
        // below). Combining the two would silently certify constraints against
        // the wrong coordinate system, so reject it rather than mis-certify.
        if (shapeConstraints && result["standardize"].as<bool>()) {
            throw std::invalid_argument("--shape-constraints-config domains are raw feature-space bounds and are not "
                                        "currently transformed for --standardize; use one or the other");
        }

        // The complete constrained objective vector [error (+ penalty), tree length, (violation)] is owned by one
        // ShapeConstrainedValueEvaluator, constructed by the evaluator factories over the concrete error evaluator
        // before type erasure: one prediction evaluation per call feeds the error score and the shape measurement,
        // so no enforcement mode adds a second pass.
        std::optional<Operon::ShapeConstraintSpec> shapeSpec;
        if (shapeConstraints) {
            auto const shapeEnforcement = result.count("shape-enforcement") != 0
                ? Operon::ParseShapeEnforcement(result["shape-enforcement"].as<std::string>())
                : Operon::ShapeConstraintEnforcement::HardReject;
            auto const unknownViolation = result["shape-unknown-violation"].as<double>();
            auto const penaltyWeight = result["shape-penalty-weight"].as<double>();
            auto const worstValue = result["shape-worst-value"].as<double>();
            if (!(std::isfinite(unknownViolation) && unknownViolation >= 0.0)) {
                throw std::invalid_argument(fmt::format(
                    "--shape-unknown-violation must be a finite, non-negative value (got {})", unknownViolation));
            }
            if (!(std::isfinite(penaltyWeight) && penaltyWeight >= 0.0)) {
                throw std::invalid_argument(
                    fmt::format("--shape-penalty-weight must be a finite, non-negative value (got {})", penaltyWeight));
            }
            if (!std::isfinite(worstValue)) {
                throw std::invalid_argument(fmt::format("--shape-worst-value must be finite (got {})", worstValue));
            }

            Operon::ShapeConstraintPolicy const policy {
                .Enforcement = shapeEnforcement,
                .UnknownViolation = static_cast<Operon::Scalar>(unknownViolation),
                .PenaltyWeight = static_cast<Operon::Scalar>(penaltyWeight),
            };
            if (auto error = Operon::ValidatePolicy(policy, /*isNsga2=*/true)) {
                throw std::invalid_argument(*error);
            }
            shapeSpec = Operon::ShapeConstraintSpec {
                .Constraints = std::move(*shapeConstraints),
                .Policy = policy,
                .Structural = std::vector<gsl::not_null<Operon::TreePropertyEvaluator const*>> { &lengthEvaluator },
                .WorstValue = worstValue,
                .Bound = shapeBoundOptions,
            };
        }

        std::unique_ptr<Operon::Zobrist> zobrist;
        std::unique_ptr<Operon::EvaluatorBase> errorEvaluator;
        std::unique_ptr<Operon::EvaluatorBase> jacEvalStorage;
        std::unique_ptr<Operon::OptimizerBase> optimizer;
        std::function<void()> jitReport = []() {};

        if (jitMode.empty()) {
            if (result["transposition-cache"].as<bool>()) {
                Operon::RandomGenerator cacheRng(config.Seed);
                zobrist = std::make_unique<Operon::Zobrist>(
                    cacheRng, static_cast<int>(maxLength), problem.GetInputs(), cacheOptions);
                config.Cache = zobrist.get();
            }
            errorEvaluator = Operon::ParseEvaluator(result["objective"].as<std::string>(), problem, dtable,
                result["skip-nonfinite"].as<bool>(), result["nonfinite-penalty-weight"].as<double>(), shapeSpec);
            optimizer
                = std::make_unique<Operon::LevenbergMarquardtOptimizer<decltype(dtable), Operon::OptimizerType::Eigen>>(
                    &dtable, &problem);
        } else {
            auto jobj = Operon::CLI::MakeJitObjects(jitMode, problem, dtable, result["objective"].as<std::string>(),
                result["jit-max-length"].as<int>(), result["jit-min-visits"].as<std::size_t>(),
                static_cast<int>(maxLength), config.Seed, cacheOptions, shapeSpec);
            if (jobj.Error) {
                return EXIT_FAILURE;
            }
            errorEvaluator = std::move(jobj.Evaluator);
            jacEvalStorage = std::move(jobj.OptimizerJacEval);
            optimizer = std::move(jobj.Optimizer);
            zobrist = std::move(jobj.Zobrist);
            jitReport = std::move(jobj.Report);
            if (result["transposition-cache"].as<bool>()) {
                config.Cache = zobrist.get();
            }
            // "jac" mode: factory leaves evaluator null; create interpreter evaluator here.
            if (!errorEvaluator) {
                errorEvaluator = Operon::ParseEvaluator(result["objective"].as<std::string>(), problem, dtable,
                    result["skip-nonfinite"].as<bool>(), result["nonfinite-penalty-weight"].as<double>(), shapeSpec);
            }
            // unknown mode: factory returned null optimizer; fall back to defaults.
            if (!optimizer) {
                optimizer = std::make_unique<
                    Operon::LevenbergMarquardtOptimizer<decltype(dtable), Operon::OptimizerType::Eigen>>(
                    &dtable, &problem);
            }
        }
        errorEvaluator->SetObjectiveName(result["objective"].as<std::string>());
        optimizer->SetIterations(config.Iterations);
        if (config.PopulationSize == 0 || config.PoolSize == 0 || problem.TrainingRange().Size() == 0) {
            throw std::invalid_argument("population, pool and training range must be non-empty");
        }

        // The plain composition supplies [error, length]. With shape constraints, `errorEvaluator` is the
        // shape-constrained evaluator: it already owns the whole objective vector (error, length, violation) and
        // cannot be a MultiEvaluator child, so the composition stays empty and unused.
        Operon::MultiEvaluator evaluator(&problem);
        if (!shapeSpec) {
            evaluator.Add(errorEvaluator.get());
            evaluator.Add(&lengthEvaluator);
            // evaluator.Add(&entropyEvaluator);
        }

        // With shape constraints the active evaluator is `errorEvaluator` itself.
        Operon::EvaluatorBase* activeEvaluator
            = shapeSpec ? errorEvaluator.get() : static_cast<Operon::EvaluatorBase*>(&evaluator);
        // Its shape-constraint state is reached through the non-evaluator detail::ShapeConstraintEnforcer base.
        auto const* shapeEvaluator = dynamic_cast<Operon::detail::ShapeConstraintEnforcer const*>(errorEvaluator.get());
        if (shapeSpec && shapeEvaluator == nullptr) {
            throw std::logic_error("shape constraints are configured but the evaluator is not shape-constrained");
        }

        EXPECT(problem.TrainingRange().Size() > 0);

        // The shape-constrained evaluator already rejects an infeasible individual on every NSGA2 objective at once.
        Operon::CrowdedComparison comp;

        auto femaleSelector = Operon::ParseSelector(result["female-selector"].as<std::string>(), comp);
        auto maleSelector = Operon::ParseSelector(result["male-selector"].as<std::string>(), comp);
        // --restarts: the optimizer is run from perturbed copies of the coefficients too, and the best fit is kept
        std::unique_ptr<Operon::RestartingOptimizer> restartingOptimizer;
        if (auto const restarts = result["restarts"].as<size_t>(); restarts > 0) {
            restartingOptimizer = std::make_unique<Operon::RestartingOptimizer>(
                optimizer.get(), restarts, result["restart-scale"].as<double>());
        }
        Operon::CoefficientOptimizer cOpt { restartingOptimizer
                ? static_cast<Operon::OptimizerBase const*>(restartingOptimizer.get())
                : optimizer.get() };

        auto generator = Operon::ParseGenerator(result["offspring-generator"].as<std::string>(), *activeEvaluator,
            crossover, mutator, *femaleSelector, *maleSelector, &cOpt);
        // Default 0: NSGA2 had no elitism before this option existed, so an
        // unspecified --elitism preserves that. Opt in explicitly to enable it.
        auto const eliteCount = result.count("elitism") ? result["elitism"].as<size_t>() : size_t { 0 };
        auto reinserter = Operon::ParseReinserter(result["reinserter"].as<std::string>(), comp, eliteCount);

        Operon::RandomGenerator random(config.Seed);
        if (result["shuffle"].as<bool>()) {
            problem.GetDataset()->Shuffle(random);
        }
        if (result["standardize"].as<bool>()) {
            problem.StandardizeData(problem.TrainingRange());
        }
        tf::Executor executor(threads);
        auto const sorterName = result["sorter"].as<std::string>();
        Operon::RankIntersectSorter rsSorter;
        Operon::MergeSorter msSorter;
        Operon::NondominatedSorterBase* sorterPtr = nullptr;
        if (sorterName == "rs") {
            sorterPtr = &rsSorter;
        } else if (sorterName == "ms") {
            sorterPtr = &msSorter;
        } else {
            throw std::runtime_error(fmt::format("unknown sorter: {}", sorterName));
        }
        Operon::NSGA2 gp { config, &problem, &treeInitializer, coeffInitializer.get(), generator.get(),
            reinserter.get(), sorterPtr };
        Operon::Cli::FinalRun::Watch const watch { finalRun, gp };

        Operon::ModelSelectorFn modelSelector;
        Operon::ModelCriterion criterion = [](Operon::Individual const& ind) -> Operon::Scalar { return ind[0]; };
        auto const modelSelection = result["model-selection"].as<std::string>();
        if (modelSelection != "obj0") {
            using DTable = decltype(dtable);
            if (modelSelection == "mdl") {
                auto const& lik = result["mdl-likelihood"].as<std::string>();
                if (lik == "gaussian") {
                    criterion = MakeCriterion(std::make_shared<
                        Operon::MinimumDescriptionLengthEvaluator<DTable, Operon::GaussianLikelihood<Operon::Scalar>>>(
                        &problem, &dtable));
                } else if (lik == "poisson") {
                    criterion = MakeCriterion(std::make_shared<
                        Operon::MinimumDescriptionLengthEvaluator<DTable, Operon::PoissonLikelihood<Operon::Scalar>>>(
                        &problem, &dtable));
                } else {
                    throw std::runtime_error(fmt::format("unknown mdl-likelihood: {}", lik));
                }
            } else if (modelSelection == "bic") {
                criterion = MakeCriterion(
                    std::make_shared<Operon::BayesianInformationCriterionEvaluator<DTable>>(&problem, &dtable));
            } else if (modelSelection == "aic") {
                criterion = MakeCriterion(
                    std::make_shared<Operon::AkaikeInformationCriterionEvaluator<DTable>>(&problem, &dtable));
            } else {
                throw std::runtime_error(fmt::format("unknown model-selection criterion: {}", modelSelection));
            }
            // per-generation report: cheap search-rank candidates (stored Rank 0); the final model is not chosen
            // from them
            modelSelector = [criterion](Operon::Span<Operon::Individual const> pop) -> Operon::Individual {
                return FrontSelect(criterion, pop);
            };
        }

        std::unique_ptr<Operon::Evaluator<decltype(dtable)>> reporterEvalStorage;
        Operon::Evaluator<decltype(dtable)> const* ptr = nullptr;
        if (jitMode == "all") {
            reporterEvalStorage
                = std::make_unique<Operon::Evaluator<decltype(dtable)>>(&problem, &dtable, Operon::MSE {});
            ptr = reporterEvalStorage.get();
        } else {
            ptr = dynamic_cast<Operon::Evaluator<decltype(dtable)> const*>(errorEvaluator.get());
        }
        Operon::Reporter<Operon::Evaluator<decltype(dtable)>> reporter(ptr, std::move(modelSelector));
        auto const fingerprint = Operon::MakeRunFingerprint(gp, shapeSpec ? &shapeSpec->Constraints : nullptr);
        auto const warmStart = Operon::ResumeFromCheckpoint(gp, random, result, fingerprint);
        if (warmStart && result.contains("probes-config")) {
            fmt::print(stderr,
                "warning: --probes-config sinks/traces truncate on start; resuming via --resume discards prior "
                "instrumentation history at any reused output path\n");
        }
        auto loadedProbes = Operon::LoadProbeConfig(
            result.contains("probes-config") ? result["probes-config"].as<std::string>() : std::string {});
        if (!loadedProbes) {
            return Operon::Cli::Report(loadedProbes.error());
        }
        auto probes = std::move(*loadedProbes);
        if (Operon::Cli::ExportResolvedConfig(result,
                { "operon_nsgp", config, problem, threads, *creator, creatorMaxLength, creatorMinDepth, creatorMaxDepth,
                    crossover, mutatorWeights, *femaleSelector, *maleSelector, *generator, *reinserter,
                    *activeEvaluator, *optimizer, shapeSpec, argv })) {
            finalRun.Abandon();
            return EXIT_SUCCESS;
        }
        reporter.SetGenerationRecorder(finalRun.StartGenerationLog(result, true, activeEvaluator->ObjectiveCount()));
        gp.Run(
            executor, random,
            [&]() -> bool {
                Operon::Cli::StopSignals::Forward(gp);
                reporter(executor, gp);
                if (probes) {
                    (*probes)(gp);
                }
                Operon::MaybeSaveCheckpoint(gp, random, result, fingerprint);
                return false;
            },
            warmStart);
        if (probes) {
            probes->Finish();
        }
        Operon::MaybeSaveCheckpoint(gp, random, result, fingerprint, /*force=*/true);
        jitReport();
        // The final model is selected once from the exact Pareto front of the retained parents (not from the
        // search-rank candidates of the per-generation report), by the same criterion as the report.
        auto const retainedParents = gp.Parents();
        auto const exactFront = Operon::ExactParetoFront(retainedParents, *sorterPtr);
        auto const* selected = Operon::SelectModel(exactFront, criterion);
        ENSURE(selected != nullptr);
        auto best = *selected;
        if (auto const scaling
            = Operon::FitLinearScaling(best.Genotype, problem, dtable, problem.TrainingRange())) {
            best.Genotype = scaling->Materialize(std::move(best.Genotype));
        }
        if (shapeEvaluator != nullptr) {
            // Same rationale as operon_gp.cpp: hard-reject (or a penalty/extra-
            // objective run that never drove violation to zero) can still
            // return a "best" individual that isn't actually certified feasible
            // over the domain box -- flag that explicitly. The stored genotype
            // is measured under its canonical transform.
            bool const feasible = shapeEvaluator->Certifier().MeasureCanonical(best.Genotype).Feasible;
            fmt::print(stderr, "shape-constraints: final model is {}\n",
                feasible ? "feasible" : "INFEASIBLE (not certified over the domain box)");
        }
        auto const model
            = fmt::format("{:infix:roundtrip}", Operon::Fmt::TreeFormatArgs { best.Genotype, *problem.GetDataset() });
        fmt::print("{}\n", model);
        if (!best.Genotype.Empty()) {
            finalRun.SetModel(modelSelection, best.Genotype, model);
        }
        if (result.contains("pareto-front") || result.contains("generation-log")) {
            auto const paretoPath = result.contains("pareto-front")
                ? result["pareto-front"].as<std::string>()
                : (std::filesystem::path(result["generation-log"].as<std::string>()) / "pareto-front.json.txt")
                      .string();
            try {
                Operon::WriteParetoFront(paretoPath,
                    Operon::ThinParetoFront(exactFront, selected, static_cast<Operon::Scalar>(config.Epsilon)), dtable,
                    problem);
                finalRun.SetFrontRef(Operon::Sha256FileHex(paretoPath));
            } catch (...) {
                finalRun.MarkInstrumentationError();
                throw;
            }
        }
    } catch (std::exception& e) {
        fmt::print(stderr, "error: {}\n", e.what());
        return EXIT_FAILURE;
    }

    return 0;
}
} // namespace

auto main(int argc, char** argv) -> int // NOLINT(bugprone-exception-escape)
{
    auto const processStart = Operon::GenerationRecorder::Clock::now();
    auto opts = Operon::InitOptions("operon_nsgp", "Genetic programming symbolic regression");
    opts.add_options()("sorter", "Non-dominated sorter: rs (RankIntersect) or ms (Merge)",
        cxxopts::value<std::string>()->default_value("rs"));
    auto result = Operon::ParseOptions(std::move(opts), argc, argv);

    std::optional<Operon::Cli::FinalRun> finalRun;
    try {
        finalRun.emplace(result, processStart);
    } catch (std::exception& e) {
        fmt::print(stderr, "error: {}\n", e.what());
        return EXIT_FAILURE;
    }

    auto exitCode = EXIT_FAILURE;
    try {
        exitCode = RunNsgp(result, *finalRun, { argv + 1, static_cast<std::size_t>(argc - 1) });
    } catch (std::exception& e) {
        fmt::print(stderr, "error: {}\n", e.what());
    } catch (...) {
        fmt::print(stderr, "error: unknown exception\n");
    }
    return finalRun->Finish(exitCode);
}
