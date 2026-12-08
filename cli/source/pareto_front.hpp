// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#ifndef OPERON_CLI_PARETO_FRONT_HPP
#define OPERON_CLI_PARETO_FRONT_HPP

#include "operon/core/dispatch.hpp"
#include "operon/core/individual.hpp"
#include "operon/core/problem.hpp"
#include "operon/core/types.hpp"
#include "operon/operators/non_dominated_sorter.hpp"
#include <functional>
#include <string>
#include <vector>

namespace Operon {

// Final-result contract of operon_nsgp, computed once after the run from the retained parents:
//   1. ExactParetoFront: every retained parent that no other retained parent strictly dominates, independent of the
//      stored Rank/Distance and of --epsilon. Individuals with identical fitness but different genotypes are all
//      members.
//   2. SelectModel: the front member that minimizes the requested criterion.
//   3. ThinParetoFront: optional epsilon thinning of the exported list that always keeps the selected model.

// Criterion value of an individual (lower is better), e.g. the first objective, MDL, BIC or AIC.
using ModelCriterion = std::function<Operon::Scalar(Individual const&)>;

// The individuals of `population` that are not strictly dominated by another member of `population`, computed from
// the fitness vectors (stored Rank is not consulted). Individuals sharing an identical fitness vector are either all
// non-dominated or all dominated, so identical vectors are collapsed for the `sorter` call (which ranks with epsilon
// 0, i.e. by exact dominance) and every member of a non-dominated group is returned. Result is ordered
// lexicographically by fitness, ties in population order. Unlike NSGA2::Best() (after a completed generation the
// front of parents plus offspring) it describes exactly the retained parents.
auto ExactParetoFront(Operon::Span<Individual const> population, NondominatedSorterBase const& sorter)
    -> std::vector<Individual const*>;

// The member of `front` with the lowest `criterion` value; a non-finite value only wins when no member has a finite
// one, and ties go to the member that comes first in memory (population order). nullptr for an empty `front`.
auto SelectModel(std::vector<Individual const*> const& front, ModelCriterion const& criterion) -> Individual const*;

// Epsilon thinning of `front` (typically ExactParetoFront): individuals whose fitness vectors are epsilon-equivalent
// (all objectives within `eps`; neighbours in lexicographic order, each compared with the first member of its
// group, as in NSGA2::Sort) are listed once. The lexicographically smallest member represents its group unless the
// group contains `keep`, which then represents it, so `keep` (the selected model) is never omitted. `eps <= 0`
// disables thinning and returns `front` unchanged. Result is ordered lexicographically by fitness.
auto ThinParetoFront(std::vector<Individual const*> const& front, Individual const* keep, Operon::Scalar eps)
    -> std::vector<Individual const*>;

// Write `front` to a JSON file at `path`. Each entry contains the infix expression, tree length, weighted complexity
// (k), raw objective values, R²/MSE/NMSE/MAE on train+test, MDL, and FBF.
// If problem.LinearScalingEnabled() is true, a least-squares (a, b) fit is applied to each individual's train
// predictions, and the expression is the fitted model (scale and offset included) that the metrics describe. Length,
// complexity, the MDL structure terms and FBF are computed from the raw tree. MDL is always the Gaussian one.
auto WriteParetoFront(std::string const& path, std::vector<Individual const*> const& front,
    ScalarDispatch const& dtable, Problem const& problem) -> void;

} // namespace Operon
#endif
