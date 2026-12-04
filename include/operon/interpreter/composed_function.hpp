// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright 2019-2025 Heal Research
// SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors

#ifndef OPERON_INTERPRETER_COMPOSED_FUNCTION_HPP
#define OPERON_INTERPRETER_COMPOSED_FUNCTION_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "operon/core/dispatch.hpp"
#include "operon/core/node.hpp"
#include "operon/core/postorder_evaluator.hpp"
#include "operon/core/pset.hpp"
#include "operon/core/symbol_library.hpp"
#include "operon/core/tree.hpp"
#include "operon/core/tree_diff.hpp"
#include "operon/hash/hash.hpp"
#include "operon/interpreter/affine_evaluator.hpp"
#include "operon/interpreter/interval_evaluator.hpp"
#include "operon/parser/infix.hpp"

// Derives DispatchTable Callable<T>/CallableDiff<T> entries for a composed function from its parsed body Tree by
// recursing into the already-registered built-ins. Bodies only reference built-ins, so every one resolves against `dt`.

namespace Operon {

namespace detail {
    // Resolves each built-in hash in `body` to its callable, by value: the derived callable must not point into `dt`.
    template <typename Fn, typename DTable, typename Getter>
    auto ResolveOps(DTable const& dt, Tree const& body, Getter&& get) -> Operon::Map<Operon::Hash, Fn>
    {
        Operon::Map<Operon::Hash, Fn> ops;
        for (auto const& n : body.Nodes()) {
            if (n.Type == Operon::NodeType::Function && !ops.contains(n.HashValue)) {
                ops.emplace(n.HashValue, get(dt, n.HashValue));
            }
        }
        return ops;
    }

    // The callable behind a Find* result, by value; a missing one is rejected when the function is built.
    template <typename Fn> auto RequireOp(Fn const* op, Operon::Hash hash) -> Fn
    {
        if (op == nullptr) {
            throw std::runtime_error(fmt::format("No usable callable is registered for hash {}\n", hash));
        }
        return *op;
    }

    // Looks up `hash` in `ops` (built by ResolveOps over the same body, so a miss should be unreachable).
    template <typename Fn> auto GetOp(Operon::Map<Operon::Hash, Fn> const& ops, Operon::Hash hash) -> Fn const&
    {
        auto it = ops.find(hash);
        if (it == ops.end()) {
            throw std::invalid_argument(
                fmt::format("composed function body references built-in (hash {}) not resolved by ResolveOps — "
                            "should be unreachable (ResolveOps walks the same body)",
                    hash));
        }
        return it->second;
    }

    // Maps the formal-parameter index to the call site's argument node. Tree::Indices yields children nearest-first,
    // so the order is reversed: params[0] is the farthest child (`a - b` over sub2(x, y) must give x - y).
    inline auto BindArgIndices(Operon::Vector<Node> const& outerNodes, std::size_t i, std::size_t arity)
        -> std::array<std::int64_t, kMaxComposedFunctionArity>
    {
        std::array<std::int64_t, kMaxComposedFunctionArity> childIdx {};
        std::size_t k = 0;
        for (auto j : Tree::Indices(outerNodes, i)) {
            if (k == arity) {
                break;
            }
            childIdx[k++] = static_cast<std::int64_t>(j);
        }
        std::reverse(childIdx.begin(), childIdx.begin() + static_cast<std::ptrdiff_t>(arity));
        return childIdx;
    }
} // namespace detail

// Bodies only reference built-ins, but tree_diff.cpp leaves Aq/Powabs/Fmin/Fmax and Abs/Sqrtabs/Floor/Ceil
// undifferentiated (a silent zero gradient), so a body using one is rejected at registration.
inline auto HasSymbolicDerivCoverage(Operon::Node const& n) -> bool
{
    if (n.IsLeaf()) {
        return true;
    } // param/constant leaves: trivial, always covered
    // Mirrors Deriv()'s hash-based dispatch order: Sub/Div have arity-1 rules that must be tested before the generic
    // arity-1 fallback.
    if (n.IsAddition() || n.IsMultiplication()) {
        return true;
    } // n-ary, always covered
    if (n.IsSubtraction()) {
        return true;
    } // arity 1 (unary minus), 2, and >2 all handled
    if (n.IsDivision()) {
        return n.Arity <= 2;
    } // arity>2 not yet supported, per Deriv()'s own comment
    if (n.IsPow()) {
        return true;
    } // binary-only from infix grammar
    if (n.IsAq() || n.IsPowabs() || n.IsOp<Operon::BuiltinOp::Fmin, Operon::BuiltinOp::Fmax>()) {
        return false;
    }
    if (n.Arity == 1) {
        return Operon::HasUnarySymbolicDeriv(n.HashValue);
    }
    return false; // matches Deriv()'s final fallthrough `return Zero;`
}

// Throws std::invalid_argument naming the first built-in in `body` that lacks a symbolic-diff rule.
inline void ValidateSymbolicDiffCoverage(Tree const& body)
{
    for (auto const& n : body.Nodes()) {
        if (!HasSymbolicDerivCoverage(n)) {
            throw std::invalid_argument(
                fmt::format("composed function body references a built-in (hash {}) with no symbolic-diff rule — "
                            "its JIT-path gradient would silently be zero",
                    n.HashValue));
        }
    }
}

// Rejects bodies the Diff* helpers cannot handle: arity above kMaxComposedFunctionArity, Ref nodes (the reverse-trace
// `*=` accumulation needs one parent per node), and Variable leaves that are not a valid ParamHash for `arity`.
// The grammar cannot produce them today; call once at registration.
inline void ValidateBodyStructuralInvariants(Tree const& body, std::size_t arity)
{
    for (auto const& n : body.Nodes()) {
        if (n.IsRef()) {
            throw std::invalid_argument(
                "composed function body must not contain Ref nodes (v1 grammar invariant violated)");
        }
        if (!n.IsLeaf() && n.Arity > kMaxComposedFunctionArity) {
            throw std::invalid_argument(fmt::format(
                "composed function body contains a node of arity {} (hash {}) — only arity <= {} is supported", n.Arity,
                n.HashValue, kMaxComposedFunctionArity));
        }
        if (n.IsVariable()) {
            bool const isValidParamHash
                = n.HashValue >= Operon::BuiltinOpCount && (n.HashValue - Operon::BuiltinOpCount) < arity;
            if (!isValidParamHash) {
                throw std::invalid_argument(
                    fmt::format("composed function body contains a Variable leaf (hash {}) that isn't a valid "
                                "parameter reference for an arity-{} function",
                        n.HashValue, arity));
            }
        }
    }
}

namespace detail {
    // The derivative rule extends the live dag/memo that Deriv() threads through the outer tree, using the public
    // GetSymbolicDerivConst/MakeSymbolicDerivUnary/MakeSymbolicDerivBinary builders.
    using DiffNodes = Operon::Vector<Node>;
    using DiffMemo = Operon::DerivMemo;
    inline constexpr std::size_t DiffZero = std::numeric_limits<std::size_t>::max();

    // Copies bodyNodes into the live dag once, memoized in `bodyToLive` (postfix order). A param leaf maps to the live
    // outer child already in `dag`.
    inline void DiffCopyBody(DiffNodes& dag, DiffMemo& memo, Operon::Vector<Node> const& bodyNodes,
        std::array<std::int64_t, kMaxComposedFunctionArity> const& liveChildIdx, std::vector<std::size_t>& bodyToLive)
    {
        for (std::size_t k = 0; k < bodyNodes.size(); ++k) {
            auto const& n = bodyNodes[k];
            if (n.IsVariable()) {
                auto const pIdx = static_cast<std::size_t>(n.HashValue - Operon::BuiltinOpCount);
                bodyToLive[k] = static_cast<std::size_t>(liveChildIdx[pIdx]);
            } else if (n.Type == Operon::NodeType::Constant) {
                bodyToLive[k] = Operon::GetSymbolicDerivConst(dag, memo, n.Value);
            } else {
                auto const op = static_cast<Operon::BuiltinOp>(n.HashValue);
                // children via Tree::Indices (see BindArgIndices), translated through bodyToLive
                Operon::Vector<std::size_t> children;
                for (auto c : Tree::Indices(bodyNodes, k)) {
                    children.push_back(bodyToLive[c]);
                }
                if (n.Arity == 1) {
                    bodyToLive[k] = Operon::MakeSymbolicDerivUnary(dag, memo, op, children[0]);
                } else {
                    // near=children[0], far=children[1]: MakeSymbolicDerivBinary's (a, b) order
                    bodyToLive[k] = Operon::MakeSymbolicDerivBinary(dag, memo, op, children[0], children[1]);
                }
            }
        }
    }

    // Mirrors Deriv() (Add/Mul/Sub/Div/Pow hardcoded, unary ops via GetUnarySymbolicDeriv) but differentiates with
    // respect to a parameter: d(param_k)/d(param_k) is a plain constant 1, not Deriv()'s variable-weight rule.
    inline auto DiffParam(DiffNodes& dag, DiffMemo& memo, Operon::Vector<Node> const& bodyNodes,
        std::vector<std::size_t> const& bodyToLive, std::size_t k, std::size_t targetParam) -> std::size_t
    {
        auto const& n = bodyNodes[k];

        if (n.IsVariable()) {
            auto const pIdx = static_cast<std::size_t>(n.HashValue - Operon::BuiltinOpCount);
            return pIdx == targetParam ? Operon::GetSymbolicDerivConst(dag, memo, Operon::Scalar { 1 }) : DiffZero;
        }
        if (n.Type == Operon::NodeType::Constant) {
            return DiffZero;
        }

        Operon::Vector<std::size_t> children;
        for (auto c : Tree::Indices(bodyNodes, k)) {
            children.push_back(c);
        }
        auto const arity = children.size();

        if (n.IsAddition()) {
            Operon::Vector<std::size_t> terms;
            for (auto c : children) {
                auto dc = DiffParam(dag, memo, bodyNodes, bodyToLive, c, targetParam);
                if (dc != DiffZero) {
                    terms.push_back(dc);
                }
            }
            if (terms.empty()) {
                return DiffZero;
            }
            auto result = terms[0];
            for (std::size_t m = 1; m < terms.size(); ++m) {
                result = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Add, result, terms[m]);
            }
            return result;
        }
        if (n.IsMultiplication()) {
            Operon::Vector<std::size_t> terms;
            for (std::size_t m = 0; m < arity; ++m) {
                auto dm = DiffParam(dag, memo, bodyNodes, bodyToLive, children[m], targetParam);
                if (dm == DiffZero) {
                    continue;
                }
                std::size_t prod = DiffZero;
                for (std::size_t l = 0; l < arity; ++l) {
                    if (l == m) {
                        continue;
                    }
                    prod = (prod == DiffZero) ? bodyToLive[children[l]]
                                              : Operon::MakeSymbolicDerivBinary(
                                                    dag, memo, Operon::BuiltinOp::Mul, prod, bodyToLive[children[l]]);
                }
                terms.push_back(prod == DiffZero
                        ? dm
                        : Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, dm, prod));
            }
            if (terms.empty()) {
                return DiffZero;
            }
            auto result = terms[0];
            for (std::size_t m = 1; m < terms.size(); ++m) {
                result = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Add, result, terms[m]);
            }
            return result;
        }
        if (n.IsSubtraction()) {
            auto dj = DiffParam(dag, memo, bodyNodes, bodyToLive, children[0], targetParam);
            if (arity == 1) {
                if (dj == DiffZero) {
                    return DiffZero;
                }
                auto neg1 = Operon::GetSymbolicDerivConst(dag, memo, Operon::Scalar { -1 });
                return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, neg1, dj);
            }
            // arity == 2 (v1 infix grammar never produces arity > 2 here)
            auto dk = DiffParam(dag, memo, bodyNodes, bodyToLive, children[1], targetParam);
            if (dj == DiffZero && dk == DiffZero) {
                return DiffZero;
            }
            if (dk == DiffZero) {
                return dj;
            }
            if (dj == DiffZero) {
                auto neg1 = Operon::GetSymbolicDerivConst(dag, memo, Operon::Scalar { -1 });
                return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, neg1, dk);
            }
            return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Sub, dj, dk);
        }
        if (n.IsDivision()) {
            if (arity == 1) {
                auto dj = DiffParam(dag, memo, bodyNodes, bodyToLive, children[0], targetParam);
                if (dj == DiffZero) {
                    return DiffZero;
                }
                auto j = bodyToLive[children[0]];
                auto j2 = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, j, j);
                auto neg1 = Operon::GetSymbolicDerivConst(dag, memo, Operon::Scalar { -1 });
                auto negDj = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, neg1, dj);
                return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Div, negDj, j2);
            }
            // a/b: d = (da*b - a*db) / b^2 — arity == 2 only (v1 grammar)
            auto j = bodyToLive[children[0]];
            auto k2 = bodyToLive[children[1]];
            auto dj = DiffParam(dag, memo, bodyNodes, bodyToLive, children[0], targetParam);
            auto dk = DiffParam(dag, memo, bodyNodes, bodyToLive, children[1], targetParam);
            if (dj == DiffZero && dk == DiffZero) {
                return DiffZero;
            }
            if (dk == DiffZero) {
                return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Div, dj, k2);
            }
            auto denom = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, k2, k2);
            std::size_t num = DiffZero;
            if (dj != DiffZero) {
                num = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, dj, k2);
            }
            {
                auto term = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, j, dk);
                if (num == DiffZero) {
                    auto neg1 = Operon::GetSymbolicDerivConst(dag, memo, Operon::Scalar { -1 });
                    num = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, neg1, term);
                } else {
                    num = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Sub, num, term);
                }
            }
            return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Div, num, denom);
        }
        if (n.IsPow()) {
            // bodyToLive[k] is DiffCopyBody's unweighted copy of this Pow, as in Deriv()'s hardcoded Pow case
            auto j = bodyToLive[children[0]];
            auto k2 = bodyToLive[children[1]];
            auto dj = DiffParam(dag, memo, bodyNodes, bodyToLive, children[0], targetParam);
            auto dk = DiffParam(dag, memo, bodyNodes, bodyToLive, children[1], targetParam);
            if (dj == DiffZero && dk == DiffZero) {
                return DiffZero;
            }
            Operon::Vector<std::size_t> terms;
            if (dj != DiffZero) {
                auto ki = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, k2, bodyToLive[k]);
                auto term = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Div, ki, j);
                terms.push_back(Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, dj, term));
            }
            if (dk != DiffZero) {
                auto logJ = Operon::MakeSymbolicDerivUnary(dag, memo, Operon::BuiltinOp::Log, j);
                auto t = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, bodyToLive[k], logJ);
                terms.push_back(Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, dk, t));
            }
            if (terms.empty()) {
                return DiffZero;
            }
            auto result = terms[0];
            for (std::size_t m = 1; m < terms.size(); ++m) {
                result = Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Add, result, terms[m]);
            }
            return result;
        }
        // unary built-in; ValidateSymbolicDiffCoverage ensures it has a rule
        auto dj = DiffParam(dag, memo, bodyNodes, bodyToLive, children[0], targetParam);
        if (dj == DiffZero) {
            return DiffZero;
        }
        auto const* rule = Operon::GetUnarySymbolicDeriv(n.HashValue);
        auto fp = (*rule)(dag, memo, bodyToLive[k], bodyToLive[children[0]]);
        if (fp == DiffZero) {
            return DiffZero;
        }
        return Operon::MakeSymbolicDerivBinary(dag, memo, Operon::BuiltinOp::Mul, fp, dj);
    }
} // namespace detail

// Symbolic-derivative rule for an arity-1 composed function, registered through RegisterUnarySymbolicDeriv. The body
// is re-differentiated per use at dag-construction time; the body is small, so no template-dag grafting.
inline auto MakeComposedUnarySymbolicDerivRule(Tree const& body) -> UnarySymbolicDerivRule
{
    auto const& bodyNodes = body.Nodes();
    return
        [bodyNodes](detail::DiffNodes& dag, detail::DiffMemo& memo, std::size_t /*i*/, std::size_t j) -> std::size_t {
            std::array<std::int64_t, kMaxComposedFunctionArity> liveChildIdx {};
            liveChildIdx[0] = static_cast<std::int64_t>(j);
            std::vector<std::size_t> bodyToLive(bodyNodes.size());
            detail::DiffCopyBody(dag, memo, bodyNodes, liveChildIdx, bodyToLive);
            return detail::DiffParam(dag, memo, bodyNodes, bodyToLive, bodyNodes.size() - 1, 0);
        };
}

// Binary counterpart, registered through RegisterBinarySymbolicDeriv. j is the near child, k the far child (Deriv()'s
// convention): param[0] binds to the far child, as in BindArgIndices. Swapping them would swap ∂f/∂param0 and ∂f/∂param1.
inline auto MakeComposedBinarySymbolicDerivRule(Tree const& body) -> BinarySymbolicDerivRule
{
    auto const& bodyNodes = body.Nodes();
    return [bodyNodes](detail::DiffNodes& dag, detail::DiffMemo& memo, std::size_t /*i*/, std::size_t j,
               std::size_t k) -> std::pair<std::size_t, std::size_t> {
        std::array<std::int64_t, kMaxComposedFunctionArity> liveChildIdx {};
        liveChildIdx[0] = static_cast<std::int64_t>(k); // param[0] = far child
        liveChildIdx[1] = static_cast<std::int64_t>(j); // param[1] = near child
        std::vector<std::size_t> bodyToLive(bodyNodes.size());
        detail::DiffCopyBody(dag, memo, bodyNodes, liveChildIdx, bodyToLive);
        auto const root = bodyNodes.size() - 1;
        auto fpk = detail::DiffParam(dag, memo, bodyNodes, bodyToLive, root, 0); // ∂body/∂param[0] = ∂f/∂k
        auto fpj = detail::DiffParam(dag, memo, bodyNodes, bodyToLive, root, 1); // ∂body/∂param[1] = ∂f/∂j
        return { fpj, fpk };
    };
}

template <typename DTable, typename T>
auto MakeComposedCallable(DTable const& dt, Tree const& body, std::size_t arity) ->
    typename DTable::template Callable<T>
{
    constexpr auto S = DTable::template BatchSize<T>;
    using Callable = typename DTable::template Callable<T>;

    auto ops = detail::ResolveOps<Callable>(
        dt, body, [](DTable const& t, Operon::Hash h) { return detail::RequireOp(t.template FindFunction<T>(h), h); });
    auto const& bodyNodes = body.Nodes();

    return [bodyNodes, ops = std::move(ops), arity](
               Operon::Vector<Node> const& outerNodes, Backend::View<T, S> outerData, std::size_t i, Operon::Range rg) {
        auto const nNodes = static_cast<std::int64_t>(bodyNodes.size());
        auto const childIdx = detail::BindArgIndices(outerNodes, i, arity);

        Backend::Buffer<T, S> buf(S, nNodes);
        Backend::View<T, S> view { buf };

        for (std::int64_t k = 0; k < nNodes; ++k) {
            auto const& n = bodyNodes[static_cast<std::size_t>(k)];
            auto* dst = Backend::Ptr<T, S>(view, k);

            if (n.IsRef()) {
                auto const* src = Backend::Ptr<T, S>(view, static_cast<std::int64_t>(n.RefTo));
                std::copy_n(src, S, dst);
                continue;
            }
            if (n.Type == Operon::NodeType::Constant) {
                std::fill_n(dst, S, static_cast<T>(n.Value));
                continue;
            }
            if (n.IsVariable()) {
                // param leaf: scale the outer argument's value by the leaf's weight
                auto const paramIdx = static_cast<std::size_t>(n.HashValue - Operon::BuiltinOpCount);
                auto const* src = Backend::Ptr<T, S>(outerData, childIdx[paramIdx]);
                auto const w = static_cast<T>(n.Value);
                for (std::size_t s = 0; s < S; ++s) {
                    dst[s] = w * src[s];
                }
                continue;
            }
            // Function node: a built-in, resolved into `ops` above.
            std::invoke(detail::GetOp(ops, n.HashValue), bodyNodes, view, static_cast<std::size_t>(k), rg);
        }

        auto* dst = Backend::Ptr<T, S>(outerData, static_cast<std::int64_t>(i));
        auto const* src = Backend::Ptr<T, S>(view, nNodes - 1);
        auto const w = static_cast<T>(outerNodes[i].Value);
        for (std::size_t s = 0; s < S; ++s) {
            dst[s] = w * src[s];
        }
    };
}

template <typename DTable, typename T>
auto MakeComposedCallableDiff(DTable const& dt, Tree const& body, std::size_t arity) ->
    typename DTable::template CallableDiff<T>
{
    constexpr auto S = DTable::template BatchSize<T>;
    using Callable = typename DTable::template Callable<T>;
    using CallableDiff = typename DTable::template CallableDiff<T>;

    auto fns = detail::ResolveOps<Callable>(
        dt, body, [](DTable const& t, Operon::Hash h) { return detail::RequireOp(t.template FindFunction<T>(h), h); });
    auto dfs = detail::ResolveOps<CallableDiff>(dt, body,
        [](DTable const& t, Operon::Hash h) { return detail::RequireOp(t.template FindDerivative<T>(h), h); });
    auto const& bodyNodes = body.Nodes();

    return [bodyNodes, fns = std::move(fns), dfs = std::move(dfs), arity](Operon::Vector<Node> const& outerNodes,
               Backend::View<T const, S> outerPrimal, Backend::View<T, S> outerTrace, int i, int j) {
        // Redeclared, not captured: capturing this constexpr is accepted by one of Clang/GCC and rejected by the other.
        constexpr auto S = DTable::template BatchSize<T>;
        auto const nNodes = static_cast<std::int64_t>(bodyNodes.size());
        auto const childIdx = detail::BindArgIndices(outerNodes, static_cast<std::size_t>(i), arity);

        std::size_t paramIdx = 0;
        for (std::size_t k = 0; k < arity; ++k) {
            if (childIdx[k] == j) {
                paramIdx = k;
                break;
            }
        }

        // Forward pass: recompute the body's primal values, seeded from the outer buffer's argument values.
        Backend::Buffer<T, S> primalBuf(S, nNodes);
        Backend::View<T, S> primalView { primalBuf };
        for (std::int64_t k = 0; k < nNodes; ++k) {
            auto const& n = bodyNodes[static_cast<std::size_t>(k)];
            auto* dst = Backend::Ptr<T, S>(primalView, k);
            if (n.IsRef()) {
                auto const* src = Backend::Ptr<T, S>(primalView, static_cast<std::int64_t>(n.RefTo));
                std::copy_n(src, S, dst);
            } else if (n.Type == Operon::NodeType::Constant) {
                std::fill_n(dst, S, static_cast<T>(n.Value));
            } else if (n.IsVariable()) {
                auto const pIdx = static_cast<std::size_t>(n.HashValue - Operon::BuiltinOpCount);
                auto const* src = Backend::Ptr<T const, S>(outerPrimal, childIdx[pIdx]);
                auto const w = static_cast<T>(n.Value);
                for (std::size_t s = 0; s < S; ++s) {
                    dst[s] = w * src[s];
                }
            } else {
                std::invoke(detail::GetOp(fns, n.HashValue), bodyNodes, primalView, static_cast<std::size_t>(k),
                    Operon::Range { 0, S });
            }
        }

        // Reverse pass: seed the root's trace with 1 and walk backward through each op's CallableDiff, applying each
        // node's weight once (as Interpreter::ReverseTraceGeneric does).
        Backend::Buffer<T, S> traceBuf(S, nNodes);
        Backend::View<T, S> traceView { traceBuf };
        std::fill_n(traceBuf.data(), static_cast<std::size_t>(S * nNodes), T { 0 });
        std::fill_n(Backend::Ptr<T, S>(traceView, nNodes - 1), S, T { 1 });

        for (std::int64_t k = nNodes - 1; k >= 0; --k) {
            auto const& n = bodyNodes[static_cast<std::size_t>(k)];
            if (n.IsRef()) {
                auto* dst = Backend::Ptr<T, S>(traceView, static_cast<std::int64_t>(n.RefTo));
                auto const* src = Backend::Ptr<T, S>(traceView, k);
                for (std::size_t s = 0; s < S; ++s) {
                    dst[s] += src[s];
                }
                continue;
            }
            if (n.IsLeaf()) {
                continue;
            }

            auto const w = static_cast<T>(n.Value);
            for (auto c : Tree::Indices(bodyNodes, static_cast<std::size_t>(k))) {
                std::invoke(detail::GetOp(dfs, n.HashValue), bodyNodes, primalView, traceView, static_cast<int>(k),
                    static_cast<int>(c));
            }
            for (auto c : Tree::Indices(bodyNodes, static_cast<std::size_t>(k))) {
                auto* dst = Backend::Ptr<T, S>(traceView, static_cast<std::int64_t>(c));
                auto const* upstream = Backend::Ptr<T, S>(traceView, k);
                for (std::size_t s = 0; s < S; ++s) {
                    dst[s] *= upstream[s] * w;
                }
            }
        }

        // Sum every occurrence of this param in the body (repeated textual
        // uses are separate leaf nodes, not deduplicated via Ref — see
        // ParseFunctionBody, reduce=false).
        std::array<T, S> sum {};
        std::fill(sum.begin(), sum.end(), T { 0 });
        for (std::int64_t k = 0; k < nNodes; ++k) {
            auto const& n = bodyNodes[static_cast<std::size_t>(k)];
            if (!n.IsVariable()) {
                continue;
            }
            if (static_cast<std::size_t>(n.HashValue - Operon::BuiltinOpCount) != paramIdx) {
                continue;
            }
            auto const* src = Backend::Ptr<T, S>(traceView, k);
            for (std::size_t s = 0; s < S; ++s) {
                sum[s] += src[s];
            }
        }

        auto* dst = Backend::Ptr<T, S>(outerTrace, j);
        std::copy(sum.begin(), sum.end(), dst);
    };
}

namespace detail {
    // Per-kind policy for the shared body evaluator below: leaf value type, optional affine context, and the
    // registry to consult. IntervalPolicy takes a dummy context so both kinds share one signature.
    struct NoAffineContext {};

    struct IntervalPolicy {
        using Scalar = Operon::Scalar;
        using Value = pappus::interval<Scalar>;
        using Context = NoAffineContext;
        static constexpr std::string_view Kind = "interval";

        static void RegisterBuiltins() { Operon::RegisterIntervalBuiltins<Scalar>(); }
        static auto UnaryRules() -> Operon::IntervalUnaryRegistry<Scalar> const&
        {
            return Operon::IntervalUnaryRules<Scalar>();
        }
        static auto BinaryRules() -> Operon::IntervalBinaryRegistry<Scalar> const&
        {
            return Operon::IntervalBinaryRules<Scalar>();
        }
        static auto EmptyTree() -> std::string { return "composed-function interval evaluation: empty body"; }
        static auto MissingNode(Node const& node) -> std::string
        {
            return fmt::format("composed-function {} evaluation: node kind `{}` not yet mapped", Kind, node.Name());
        }

        static auto MakeConstant(Context const& /*ctx*/, Scalar v) -> Value { return pappus::ops::constant<Scalar>(v); }
        static auto Add(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::add<Scalar>(a, b);
        }
        static auto Mul(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::mul<Scalar>(a, b);
        }
        static auto Sub(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::sub<Scalar>(a, b);
        }
        static auto Div(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::div<Scalar>(a, b);
        }
        static auto Min(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::min<Scalar>(a, b);
        }
        static auto Max(Context const& /*ctx*/, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::max<Scalar>(a, b);
        }
        static auto Neg(Context const& /*ctx*/, Value const& a) -> Value { return pappus::ops::neg<Scalar>(a); }
        static auto Inv(Context const& /*ctx*/, Value const& a) -> Value { return pappus::ops::inv<Scalar>(a); }
        static auto CallUnary(Context const& /*ctx*/, IntervalUnaryFn<Scalar> const& fn, Value const& a)
            -> tl::expected<Value, std::string>
        {
            return fn(a);
        }
        static auto CallBinary(Context const& /*ctx*/, IntervalBinaryFn<Scalar> const& fn, Value const& a,
            Value const& b) -> tl::expected<Value, std::string>
        {
            return fn(a, b);
        }
        // Skip the scale entirely when v == 1 (exact in IEEE) -- matches AffineEvaluator::emit's identical fast path.
        static auto Scale(Value value, Scalar s) -> Value { return s == Scalar { 1 } ? std::move(value) : value * s; }
    };

    struct AffinePolicy {
        using Scalar = Operon::Scalar;
        using Value = pappus::affine_form<Scalar>;
        using Context = pappus::ops::affine_context<Scalar>;
        static constexpr std::string_view Kind = "affine";

        static void RegisterBuiltins() { Operon::RegisterAffineBuiltins<Scalar>(); }
        static auto UnaryRules() -> Operon::AffineUnaryRegistry<Scalar> const&
        {
            return Operon::AffineUnaryRules<Scalar>();
        }
        static auto BinaryRules() -> Operon::AffineBinaryRegistry<Scalar> const&
        {
            return Operon::AffineBinaryRules<Scalar>();
        }
        static auto EmptyTree() -> std::string { return "composed-function affine evaluation: empty body"; }
        static auto MissingNode(Node const& node) -> std::string
        {
            return fmt::format("composed-function {} evaluation: node kind `{}` not yet mapped", Kind, node.Name());
        }

        // ops::constant needs a non-const context; Value's constructor from the inner state accepts a const one
        static auto MakeConstant(Context const& ctx, Scalar v) -> Value { return Value { ctx.state, v }; }
        static auto Add(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::add<Scalar>(ctx, a, b);
        }
        static auto Mul(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::mul<Scalar>(ctx, a, b);
        }
        static auto Sub(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::sub<Scalar>(ctx, a, b);
        }
        static auto Div(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::div<Scalar>(ctx, a, b);
        }
        static auto Min(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::min<Scalar>(ctx, a, b);
        }
        static auto Max(Context const& ctx, Value const& a, Value const& b) -> Value
        {
            return pappus::ops::max<Scalar>(ctx, a, b);
        }
        static auto Neg(Context const& /*ctx*/, Value const& a) -> Value { return pappus::ops::neg<Scalar>(a); }
        static auto Inv(Context const& ctx, Value const& a) -> Value { return pappus::ops::inv<Scalar>(ctx, a); }
        static auto CallUnary(Context const& ctx, AffineUnaryFn<Scalar> const& fn, Value const& a)
            -> tl::expected<Value, std::string>
        {
            return fn(ctx, a);
        }
        static auto CallBinary(Context const& ctx, AffineBinaryFn<Scalar> const& fn, Value const& a, Value const& b)
            -> tl::expected<Value, std::string>
        {
            return fn(ctx, a, b);
        }
        // Skip the scale when s == 1 (exact): Value::operator* would otherwise loop over every term.
        static auto Scale(Value value, Scalar s) -> Value { return s == Scalar { 1 } ? std::move(value) : value * s; }
    };

    // Evaluates a body on the generic EvaluatePostOrder engine. Param leaves take `args[paramIdx]`; the rest go
    // through the policy's folds and registry dispatch.
    template <typename Policy>
    auto EvaluateComposedBody(Operon::Vector<Node> const& bodyNodes, typename Policy::Context const& ctx,
        std::array<typename Policy::Value const*, kMaxComposedFunctionArity> const& args)
        -> tl::expected<typename Policy::Value, std::string>
    {
        using Value = typename Policy::Value;
        using Scalar = typename Policy::Scalar;

        auto const weight = [](Node const& node) { return static_cast<Scalar>(node.Value); };
        auto const bindLeaf
            = [&](Node const& node, std::size_t /*index*/, Scalar v) -> tl::expected<Value, std::string> {
            if (node.Type == Operon::NodeType::Constant) {
                return Policy::MakeConstant(ctx, v);
            }
            // the caller's argument itself, not a fresh domain lookup (keeps affine noise symbols shared)
            auto const pIdx = static_cast<std::size_t>(node.HashValue - Operon::BuiltinOpCount);
            return Policy::Scale(*args[pIdx], v);
        };

        std::vector<Value> primal;
        return detail::EvaluatePostOrder<Policy>(bodyNodes, primal, ctx, weight, bindLeaf);
    }
} // namespace detail

// IntervalUnaryFn for an arity-1 composed function, registered through RegisterUnaryInterval.
inline auto MakeComposedIntervalUnaryFn(Tree const& body) -> IntervalUnaryFn<Operon::Scalar>
{
    auto const& bodyNodes = body.Nodes();
    return [bodyNodes](pappus::interval<Operon::Scalar> const& arg)
               -> tl::expected<pappus::interval<Operon::Scalar>, std::string> {
        using Value = pappus::interval<Operon::Scalar>;
        std::array<Value const*, kMaxComposedFunctionArity> const args { &arg, nullptr };
        return detail::EvaluateComposedBody<detail::IntervalPolicy>(bodyNodes, detail::NoAffineContext {}, args);
    };
}

// Binary counterpart: argJ (near) binds to param[1], argK (far) to param[0], as in BindArgIndices.
inline auto MakeComposedIntervalBinaryFn(Tree const& body) -> IntervalBinaryFn<Operon::Scalar>
{
    auto const& bodyNodes = body.Nodes();
    return [bodyNodes](pappus::interval<Operon::Scalar> const& argJ, pappus::interval<Operon::Scalar> const& argK)
               -> tl::expected<pappus::interval<Operon::Scalar>, std::string> {
        using Value = pappus::interval<Operon::Scalar>;
        std::array<Value const*, kMaxComposedFunctionArity> const args { &argK, &argJ }; // args[paramIdx]
        return detail::EvaluateComposedBody<detail::IntervalPolicy>(bodyNodes, detail::NoAffineContext {}, args);
    };
}

// AffineUnaryFn for an arity-1 composed function, registered through RegisterUnaryAffine. It threads the caller's
// affine context so a parameter's noise symbols are shared: `x - f(x)` with f(x)=x encloses exactly 0.
inline auto MakeComposedAffineUnaryFn(Tree const& body) -> AffineUnaryFn<Operon::Scalar>
{
    auto const& bodyNodes = body.Nodes();
    return [bodyNodes](
               pappus::ops::affine_context<Operon::Scalar> const& ctx, pappus::affine_form<Operon::Scalar> const& arg)
               -> tl::expected<pappus::affine_form<Operon::Scalar>, std::string> {
        using Value = pappus::affine_form<Operon::Scalar>;
        std::array<Value const*, kMaxComposedFunctionArity> const args { &arg, nullptr };
        return detail::EvaluateComposedBody<detail::AffinePolicy>(bodyNodes, ctx, args);
    };
}

// Binary counterpart, with the same near/far parameter binding as MakeComposedIntervalBinaryFn.
inline auto MakeComposedAffineBinaryFn(Tree const& body) -> AffineBinaryFn<Operon::Scalar>
{
    auto const& bodyNodes = body.Nodes();
    return [bodyNodes](pappus::ops::affine_context<Operon::Scalar> const& ctx,
               pappus::affine_form<Operon::Scalar> const& argJ, pappus::affine_form<Operon::Scalar> const& argK)
               -> tl::expected<pappus::affine_form<Operon::Scalar>, std::string> {
        using Value = pappus::affine_form<Operon::Scalar>;
        std::array<Value const*, kMaxComposedFunctionArity> const args { &argK, &argJ }; // args[paramIdx]
        return detail::EvaluateComposedBody<detail::AffinePolicy>(bodyNodes, ctx, args);
    };
}

// Parses `bodyInfix` and registers every backend for the composed function: numeric evaluation and gradient, symbolic
// diff, interval and affine. JIT is not covered; a tree containing one is never compiled. Arity is params.size() and
// info.Arity must match. The duplicate check spans process-wide registries, so names must be unique across everything
// linked into the process.
template <typename DTable, typename T>
void RegisterComposedFunction(DTable& dt, PrimitiveSet& pset, FunctionInfo const& info,
    std::span<std::string const> params, std::string_view bodyInfix)
{
    if (params.size() > kMaxComposedFunctionArity) {
        throw std::invalid_argument(fmt::format("RegisterComposedFunction: {} parameters exceeds the v1 cap of {}",
            params.size(), kMaxComposedFunctionArity));
    }
    if (info.Arity != params.size()) {
        throw std::invalid_argument(
            fmt::format("RegisterComposedFunction: FunctionInfo::Arity ({}) does not match params.size() ({})",
                info.Arity, params.size()));
    }

    auto const hash = Operon::Hasher {}(info.Name);
    detail::ValidateUserHash(hash, info.Name);

    // Reject an already-registered hash before writing anything: RegisterFunction overwrites silently while the other
    // registries throw, which would leave the backends reading different bodies for one hash.
    if (dt.Contains(hash) || pset.Contains(hash) || HasUnarySymbolicDeriv(hash) || HasBinarySymbolicDeriv(hash)
        || HasUnaryInterval<Operon::Scalar>(hash) || HasBinaryInterval<Operon::Scalar>(hash)
        || HasUnaryAffine<Operon::Scalar>(hash) || HasBinaryAffine<Operon::Scalar>(hash)) {
        throw std::invalid_argument(fmt::format("RegisterComposedFunction: '{}' is already registered", info.Name));
    }

    auto bodyResult = InfixParser::ParseFunctionBody(bodyInfix, params);
    if (!bodyResult) {
        throw std::invalid_argument(bodyResult.error().Message);
    }
    auto body = std::move(*bodyResult);
    ValidateSymbolicDiffCoverage(body);
    ValidateBodyStructuralInvariants(body, params.size());

    auto const arity = params.size();
    dt.template RegisterFunction<T>(
        hash, MakeComposedCallable<DTable, T>(dt, body, arity), MakeComposedCallableDiff<DTable, T>(dt, body, arity));

    // Arity 0 needs no symbolic-diff rule, but interval/affine have no zero-argument mechanism: bounding a tree
    // containing one throws "not yet mapped".
    if (arity == 1) {
        RegisterUnarySymbolicDeriv(hash, MakeComposedUnarySymbolicDerivRule(body));
        RegisterUnaryInterval<Operon::Scalar>(hash, MakeComposedIntervalUnaryFn(body));
        RegisterUnaryAffine<Operon::Scalar>(hash, MakeComposedAffineUnaryFn(body));
    } else if (arity == 2) {
        RegisterBinarySymbolicDeriv(hash, MakeComposedBinarySymbolicDerivRule(body));
        RegisterBinaryInterval<Operon::Scalar>(hash, MakeComposedIntervalBinaryFn(body));
        RegisterBinaryAffine<Operon::Scalar>(hash, MakeComposedAffineBinaryFn(body));
    }

    pset.AddFunction(hash, static_cast<uint16_t>(arity), info.Frequency);
    Node::RegisterName(hash, info.Name, info.Desc);
}

} // namespace Operon

#endif
