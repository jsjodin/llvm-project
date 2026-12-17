//===-- unittests/Semantics/DesugarTest.cpp ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "merkurius/Common/idioms.h"
#include "merkurius/Parser/convert.h"
#include "merkurius/Parser/lexer.h"
#include "merkurius/Parser/message.h"
#include "merkurius/Parser/provenance.h"
#include "merkurius/Parser/source.h"
#include "merkurius/Semantics/desugar.h"
#include "llvm/Support/MemoryBuffer.h"
#include <set>
#include <string>
#include <vector>

using namespace merkurius;
using namespace merkurius::semantics;

namespace {

struct DesugarResult {
  std::string form; // DumpSemanticForm's output
  std::vector<std::string> messages;
  std::vector<std::set<unsigned>> numbers; // each clause's goal numbers
  std::vector<unsigned> goals; // each clause's count of goals
};

void Numbers(const Goal &goal, std::set<unsigned> &numbers) {
  std::visit(
      [&](const auto *g) {
        EXPECT_TRUE(numbers.insert(g->number).second) << g->number;
        using T =
            std::remove_cv_t<std::remove_pointer_t<std::decay_t<decltype(g)>>>;
        if constexpr (std::is_same_v<T, Conj> || std::is_same_v<T, Disj>) {
          for (const Goal &sub : g->goals) {
            Numbers(sub, numbers);
          }
        } else if constexpr (std::is_same_v<T, semantics::IfThenElse>) {
          Numbers(g->condition, numbers);
          Numbers(g->then, numbers);
          Numbers(g->otherwise, numbers);
        } else if constexpr (std::is_same_v<T, Not> ||
            std::is_same_v<T, Scope>) {
          Numbers(g->goal, numbers);
        }
      },
      goal);
}

DesugarResult DesugarText(llvm::StringRef text, bool nonlocals = false) {
  parser::AllSources all;
  parser::SourceFile *file{
      all.AddBuffer("test.m", llvm::MemoryBuffer::getMemBufferCopy(text))};
  parser::Messages messages;
  parser::TokenSequence tokens{
      parser::Lex(*file, parser::LexerOptions{}, messages)};
  parser::ParseTreeArena arena;
  const parser::ParseTree &tree{parser::ConvertFile(tokens, arena, messages)};
  SemanticArena semanticArena;
  const SemanticForm &form{Desugar(tree, tokens, semanticArena, messages)};
  DesugarResult result;
  llvm::raw_string_ostream os{result.form};
  DumpSemanticForm(os, form, nonlocals);
  for (const parser::Message &message : messages.messages()) {
    result.messages.push_back(message.ToString());
  }
  for (const ClauseForm *clause : form.clauses) {
    Numbers(clause->body, result.numbers.emplace_back());
    result.goals.push_back(clause->goals);
  }
  return result;
}

std::string Form(llvm::StringRef text, bool nonlocals = false) {
  DesugarResult result{DesugarText(text, nonlocals)};
  EXPECT_EQ(result.messages, std::vector<std::string>{}) << text.str();
  return result.form;
}

using V = std::vector<std::string>;

TEST(DesugarTest, Heads) {
  // A repeated head variable and a non-variable argument are unified in
  // the body; a fact's body is the empty conjunction.
  EXPECT_EQ(Form("p(X, X, f(Y)).\n"),
      "Predicate p(X, $1, $2)\n"
      "| Conj #2\n"
      "| | Unify #0 $1 = X\n"
      "| | Unify #1 $2 = f(Y)\n");
  EXPECT_EQ(Form("p.\n"), "Predicate p\n| Conj #0\n");
  EXPECT_EQ(Form("f(X) = X.\n"),
      "Function f(X) = $1\n| Unify #0 $1 = X\n");
  EXPECT_EQ(Form("f(_, _) = 1.\n"),
      "Function f(_$0, _$1) = $2\n| Unify #0 $2 = 1\n");
}

TEST(DesugarTest, Superhomogeneous) {
  // Nested functors become chains through fresh variables, outermost
  // first; a call's arguments are built before it.
  EXPECT_EQ(Form("p :- X = f(g(Y), 1), q(h(X)).\n"),
      "Predicate p\n"
      "| Conj #5\n"
      "| | Unify #2 X = f($1, $3)\n"
      "| | Unify #0 $1 = g(Y)\n"
      "| | Unify #1 $3 = 1\n"
      "| | Unify #3 $4 = h(X)\n"
      "| | Call #4 q($4)\n");
  // The variable side is kept when either side is one; otherwise the left
  // side gets a fresh variable.
  EXPECT_EQ(Form("p :- f(X) = Y, a = b.\n"), 
      "Predicate p\n"
      "| Conj #3\n"
      "| | Unify #0 Y = f(X)\n"
      "| | Unify #1 $2 = a\n"
      "| | Unify #2 $2 = b\n");
  EXPECT_EQ(Form("p :- X = [A, B | T], Y = [], Z = {A, \"s\"}.\n"),
      "Predicate p\n"
      "| Conj #5\n"
      "| | Unify #1 X = [A | $2]\n"
      "| | Unify #0 $2 = [B | T]\n"
      "| | Unify #2 Y = []\n"
      "| | Unify #4 Z = {A, $7}\n"
      "| | Unify #3 $7 = \"s\"\n");
  EXPECT_EQ(Form("p :- X = [A].\n"),
      "Predicate p\n"
      "| Conj #2\n"
      "| | Unify #1 X = [A | $2]\n"
      "| | Unify #0 $2 = []\n");
  EXPECT_EQ(Form("p :- X = Y @ f(Z), W = (X : list(int)), C = coerce(W), "
                 "L = $line.\n"),
      "Predicate p\n"
      "| type: W : list(int)\n"
      "| Conj #5\n"
      "| | Unify #0 X = Y\n"
      "| | Unify #1 X = f(Z)\n"
      "| | Unify #2 W = X\n"
      "| | Unify #3 C = coerce(W)\n"
      "| | Unify #4 L = $line\n");
}

TEST(DesugarTest, HigherOrder) {
  EXPECT_EQ(Form("p :- call(P, X), P(Y), Z = apply(F, X), W = F(1).\n"),
      "Predicate p\n"
      "| Conj #5\n"
      "| | HOCall #0 P(X)\n"
      "| | HOCall #1 P(Y)\n"
      "| | HOCall #2 Z = F(X)\n"
      "| | Unify #3 $6 = 1\n"
      "| | HOCall #4 W = F($6)\n");
  // A qualified call or apply is an ordinary name.
  EXPECT_EQ(Form("p :- m.call(P).\n"), "Predicate p\n| Call #0 m.call(P)\n");
}

TEST(DesugarTest, Goals) {
  // true is the empty conjunction and fail the empty disjunction; a
  // conjunction flattens, but a parallel one keeps its conjuncts.
  EXPECT_EQ(Form("p :- ( if q then true else fail ), (a & (b, c)).\n"),
      "Predicate p\n"
      "| Conj #9\n"
      "| | IfThenElse #3\n"
      "| | | Call #0 q\n"
      "| | | Conj #2\n"
      "| | | Disj #1\n"
      "| | ParConj #8\n"
      "| | | Call #4 a\n"
      "| | | Conj #7\n"
      "| | | | Call #5 b\n"
      "| | | | Call #6 c\n");
  EXPECT_EQ(Form("p :- a ; b ; not c.\n"),
      "Predicate p\n"
      "| Disj #4\n"
      "| | Call #0 a\n"
      "| | Call #1 b\n"
      "| | Not #3\n"
      "| | | Call #2 c\n");
}

TEST(DesugarTest, Negations) {
  // G1 => G2 is not (G1, not G2); G1 <= G2 is G2 => G1; G1 <=> G2 is both.
  EXPECT_EQ(Form("p :- a => b.\n"),
      "Predicate p\n"
      "| Not #4\n"
      "| | Conj #3\n"
      "| | | Call #0 a\n"
      "| | | Not #2\n"
      "| | | | Call #1 b\n");
  EXPECT_EQ(Form("p :- a <= b.\n"),
      "Predicate p\n"
      "| Not #4\n"
      "| | Conj #3\n"
      "| | | Call #0 b\n"
      "| | | Not #2\n"
      "| | | | Call #1 a\n");
  EXPECT_EQ(Form("p :- a <=> b.\n").substr(0, 22), "Predicate p\n| Conj #10");
  // all Vs G is not (some Vs (not G)), and X \\= Y is not (X = Y).
  EXPECT_EQ(Form("p :- all [X] q(X).\n"),
      "Predicate p\n"
      "| Not #3\n"
      "| | Scope #2 Some [X]\n"
      "| | | Not #1\n"
      "| | | | Call #0 q(X)\n");
  EXPECT_EQ(Form("p :- X \\= f(Y).\n"),
      "Predicate p\n| Not #1\n| | Unify #0 X = f(Y)\n");
  // As in mmc, the negation of a negation is its goal, and the negation of
  // a conjunction of negations the disjunction of their goals.
  EXPECT_EQ(Form("p :- \\+ \\+ q.\n"), "Predicate p\n| Call #0 q\n");
  EXPECT_EQ(Form("p :- \\+ (\\+ q, X \\= 1).\n"),
      "Predicate p\n"
      "| Disj #5\n"
      "| | Call #0 q\n"
      "| | Unify #2 X = 1\n");
  EXPECT_EQ(Form("p :- \\+ (\\+ q, r).\n"),
      "Predicate p\n"
      "| Not #4\n"
      "| | Conj #3\n"
      "| | | Not #1\n"
      "| | | | Call #0 q\n"
      "| | | Call #2 r\n");
}

TEST(DesugarTest, Scopes) {
  EXPECT_EQ(Form("p :- some [X] promise_pure (impure q(X)), "
                 "require_complete_switch [Y] r(Y), "
                 "promise_equivalent_solutions [Z] s(Z), "
                 "trace [compile_time(flag(\"f\"))] t, event e(1).\n"),
      "Predicate p\n"
      "| Conj #12\n"
      "| | Scope #3 Some [X]\n"
      "| | | Scope #2 PromisePurity\n"
      "| | | | Scope #1 Purity\n"
      "| | | | | Call #0 q(X)\n"
      "| | Scope #5 RequireSwitch [Y]\n"
      "| | | Call #4 r(Y)\n"
      "| | Scope #7 PromiseSolutions [Z]\n"
      "| | | Call #6 s(Z)\n"
      "| | Scope #9 Trace\n"
      "| | | Call #8 t\n"
      "| | Unify #10 $3 = 1\n"
      "| | Event #11 e($3)\n");
}

TEST(DesugarTest, Numbering) {
  // Goal numbers are distinct within each clause, and dense but for the
  // negations that the negation of negations drops, as here the inner one
  // of not (s(X) => t(h(X))).
  DesugarResult result{DesugarText("p(X, f(X)) :- ( q(g(X)) ; r(X, [1, 2]) ), "
                           "not (s(X) => t(h(X))), all [Y] u(Y, k(1)).\n"
                           "q(a).\n")};
  EXPECT_EQ(result.messages, V{});
  ASSERT_EQ(result.numbers.size(), 2u);
  for (std::size_t j{0}; j < result.numbers.size(); ++j) {
    EXPECT_EQ(result.numbers[j].size() + (j == 0 ? 1 : 0), result.goals[j]);
    EXPECT_EQ(*result.numbers[j].rbegin() + 1, result.goals[j]);
  }
}

TEST(DesugarTest, StateVariables) {
  // The reference manual's examples ("State variables"): !X in a call is
  // !.X, !:X, and each update makes a new version.
  EXPECT_EQ(Form("main(!IO) :- write(1, !IO), X = 2, write(X, !IO).\n"),
      "Predicate main(IO!0, IO!2)\n"
      "| Conj #4\n"
      "| | Unify #0 $1 = 1\n"
      "| | Call #1 write($1, IO!0, IO!1)\n"
      "| | Unify #2 X = 2\n"
      "| | Call #3 write(X, IO!1, IO!2)\n");
  // A body that does not update !X ends by unifying its last version with
  // the first, and the head's !.X and !:X are its first and last.
  EXPECT_EQ(Form("foldl2(_, [], !A, !B).\n"),
      "Predicate foldl2(_$2, $3, A!0, A!1, B!0, B!1)\n"
      "| Conj #3\n"
      "| | Unify #0 $3 = []\n"
      "| | Unify #1 A!1 = A!0\n"
      "| | Unify #2 B!1 = B!0\n");
  EXPECT_EQ(Form("p(!.S, !:S) :- q(!S), r(!.S).\n"),
      "Predicate p(S!0, S!1)\n"
      "| Conj #2\n"
      "| | Call #0 q(S!0, S!1)\n"
      "| | Call #1 r(S!1)\n");
  // !:X twice in one call is one version; !.X there is the one before.
  EXPECT_EQ(Form("p(!S) :- q(!.S, !:S, !:S), !:S = f(!.S).\n"),
      "Predicate p(S!0, S!2)\n"
      "| Conj #2\n"
      "| | Call #0 q(S!0, S!1, S!1)\n"
      "| | Unify #1 S!2 = f(S!1)\n");
  // Branches that leave !X at different versions end at a new one.
  EXPECT_EQ(Form("p(!S) :- ( q(!S) ; r ).\n"),
      "Predicate p(S!0, S!2)\n"
      "| Disj #6\n"
      "| | Conj #4\n"
      "| | | Call #0 q(S!0, S!1)\n"
      "| | | Unify #2 S!2 = S!1\n"
      "| | Conj #5\n"
      "| | | Call #1 r\n"
      "| | | Unify #3 S!2 = S!0\n");
  // The condition's update is seen in the then part, not the else part.
  EXPECT_EQ(Form("p(!S) :- ( if c(!S) then t(!S) else true ).\n"),
      "Predicate p(S!0, S!3)\n"
      "| IfThenElse #5\n"
      "| | Call #0 c(S!0, S!1)\n"
      "| | Conj #4\n"
      "| | | Call #1 t(S!1, S!2)\n"
      "| | | Unify #2 S!3 = S!2\n"
      "| | Unify #3 S!3 = S!0\n");
  // A negated goal's updates are not seen after it.
  EXPECT_EQ(Form("p(!S) :- not q(!S), r(!S).\n"),
      "Predicate p(S!0, S!2)\n"
      "| Conj #3\n"
      "| | Not #1\n"
      "| | | Call #0 q(S!0, S!1)\n"
      "| | Call #2 r(S!0, S!2)\n");
  // some [!X] makes a new state variable, with no version at first, which
  // hides one of the same name, with a warning.
  DesugarResult hidden{
      DesugarText("p(!S) :- some [!S] (i(!:S), q(!S)), r(!S).\n")};
  EXPECT_EQ(hidden.form,
      "Predicate p(S!0, S!3)\n"
      "| Conj #5\n"
      "| | Scope #3 Some\n"
      "| | | Conj #2\n"
      "| | | | Call #0 i(S!1)\n"
      "| | | | Call #1 q(S!1, S!2)\n"
      "| | Call #4 r(S!0, S!3)\n");
  EXPECT_EQ(hidden.messages,
      V{"the new state variable !S shadows the one outside"});
  // io(!IO) in a trace goal is a new state variable inside it, whose first
  // and last versions are the scope's variables.
  EXPECT_EQ(Form("p :- trace [io(!IO)] w(!IO).\n"),
      "Predicate p\n"
      "| Scope #1 Trace [IO!0, IO!1]\n"
      "| | Call #0 w(IO!0, IO!1)\n");
}

TEST(DesugarTest, StateVariableErrors) {
  auto messages{[](llvm::StringRef text) { return DesugarText(text).messages; }};
  EXPECT_EQ(messages("p :- q(!S).\n"),
      (V{"state variable !.S is not visible in this context",
          "state variable !:S is not visible in this context"}));
  EXPECT_EQ(messages("p(!S) :- !S = 1.\n"),
      V{"!S cannot be a side of a unification; you probably meant !.S or "
        "!:S"});
  EXPECT_EQ(messages("p(!S) :- q(f(!S)).\n"),
      V{"!S may be only an argument of a call or a clause head, since it "
        "stands for two arguments, !.S and !:S"});
  EXPECT_EQ(messages("f = !S.\n"),
      V{"!S cannot be a function's result, since it stands for two "
        "arguments, !.S and !:S"});
  EXPECT_EQ(messages("p(!S) :- some [!.T] q(!S).\n"),
      V{"only a variable or a state variable !X may be quantified by some"});
  EXPECT_EQ(messages("p :- all [!T] q.\n"),
      V{"only a variable may be quantified by all"});
  // As in mmc, reading a state variable before it has a value is only a
  // warning.
  EXPECT_EQ(messages("p(!:S) :- q(!.S).\n"),
      V{"reference to uninitialized state variable !.S"});
}

TEST(DesugarTest, DcgRules) {
  // The manual's DCG-transform ("DCG-goals"): the implicit arguments are
  // the versions of a hidden state variable, printed as dcg!N.
  EXPECT_EQ(Form("digits([D | Ds]) --> [D], { is_digit(D) }, digits(Ds).\n"),
      "Predicate digits($0, dcg!0, dcg!2)\n"
      "| Conj #4\n"
      "| | Unify #0 $0 = [D | Ds]\n"
      "| | Unify #1 dcg!0 = [D | dcg!1]\n"
      "| | Call #2 is_digit(D)\n"
      "| | Call #3 digits(Ds, dcg!1, dcg!2)\n");
  // [] is V_out = V_in.
  EXPECT_EQ(Form("p --> [].\n"),
      "Predicate p(dcg!0, dcg!1)\n| Unify #0 dcg!1 = dcg!0\n");
  // Disjuncts end at one version; a negation leaves V_in unchanged.
  EXPECT_EQ(Form("p --> ( [a] ; [] ), not [b], q.\n"),
      "Predicate p(dcg!0, dcg!4)\n"
      "| Conj #11\n"
      "| | Disj #5\n"
      "| | | Conj #4\n"
      "| | | | Unify #1 dcg!0 = [$2 | dcg!1]\n"
      "| | | | Unify #0 $2 = a\n"
      "| | | | Unify #2 dcg!2 = dcg!1\n"
      "| | | Unify #3 dcg!2 = dcg!0\n"
      "| | Not #9\n"
      "| | | Conj #8\n"
      "| | | | Unify #7 dcg!2 = [$5 | dcg!3]\n"
      "| | | | Unify #6 $5 = b\n"
      "| | Call #10 q(dcg!2, dcg!4)\n");
  // The condition's input match is seen in the then part only.
  EXPECT_EQ(Form("p(X) --> ( if [X] then [] else { X = 0 } ).\n"),
      "Predicate p(X, dcg!0, dcg!2)\n"
      "| IfThenElse #5\n"
      "| | Unify #0 dcg!0 = [X | dcg!1]\n"
      "| | Unify #2 dcg!2 = dcg!1\n"
      "| | Conj #4\n"
      "| | | Unify #1 X = 0\n"
      "| | | Unify #3 dcg!2 = dcg!0\n");
  // =(T) is T = V_in, and :=(T) is V_out = T.
  EXPECT_EQ(Form("p --> =(S), :=(S).\n"),
      "Predicate p(dcg!0, dcg!1)\n"
      "| Conj #2\n"
      "| | Unify #0 dcg!0 = S\n"
      "| | Unify #1 dcg!1 = S\n");
  // A variable as a DCG goal is call(Var); state variables are threaded
  // too.
  EXPECT_EQ(Form("p(P, !A) --> P, call(P, !A), P(1).\n"),
      "Predicate p(P, A!0, A!1, dcg!0, dcg!3)\n"
      "| Conj #4\n"
      "| | HOCall #0 P(dcg!0, dcg!1)\n"
      "| | HOCall #1 P(A!0, A!1, dcg!1, dcg!2)\n"
      "| | Unify #2 $6 = 1\n"
      "| | HOCall #3 P($6, dcg!2, dcg!3)\n");
  EXPECT_EQ(Form("p --> some [X] q(X).\n"),
      "Predicate p(dcg!0, dcg!1)\n"
      "| Scope #1 Some [X]\n"
      "| | Call #0 q(X, dcg!0, dcg!1)\n");
}

TEST(DesugarTest, FieldAccess) {
  // The manual's transformation ("Record syntax"): Term ^ f(A) is
  // f(A, Term), and Term ^ f := V is 'f :='(Term, V).
  EXPECT_EQ(Form("p(X, Y) :- Y = X ^ f(1) ^ g.\n"),
      "Predicate p(X, Y)\n"
      "| Conj #3\n"
      "| | Unify #2 Y = g($2)\n"
      "| | Unify #1 $2 = f($3, X)\n"
      "| | Unify #0 $3 = 1\n");
  EXPECT_EQ(Form("p(X, Y) :- Y = (X ^ f := 1).\n"),
      "Predicate p(X, Y)\n"
      "| Conj #2\n"
      "| | Unify #1 Y = 'f :='(X, $2)\n"
      "| | Unify #0 $2 = 1\n");
  // With more fields, the old value of the first is updated in turn; the
  // update function keeps the field's module qualifiers.
  EXPECT_EQ(Form("p(X, Y, V) :- Y = (X ^ f(A) ^ m.g := V).\n"),
      "Predicate p(X, Y, V)\n"
      "| Conj #3\n"
      "| | Unify #0 $4 = f(A, X)\n"
      "| | Unify #1 $5 = m.'g :='($4, V)\n"
      "| | Unify #2 Y = 'f :='(A, X, $5)\n");
  // !S ^ f := V is !:S = !.S ^ f := V.
  EXPECT_EQ(Form("p(!S) :- !S ^ f := !.S ^ g.\n"),
      "Predicate p(S!0, S!1)\n"
      "| Conj #2\n"
      "| | Unify #1 S!1 = 'f :='(S!0, $2)\n"
      "| | Unify #0 $2 = g(S!0)\n");
  // The DCG forms: X =^ f leaves the DCG argument as it is, and ^ f := X
  // updates it.
  EXPECT_EQ(Form("p --> X =^ f, ^ g := X.\n"),
      "Predicate p(dcg!0, dcg!1)\n"
      "| Conj #2\n"
      "| | Unify #0 X = f(dcg!0)\n"
      "| | Unify #1 dcg!1 = 'g :='(dcg!0, X)\n");
}

TEST(DesugarTest, Lambdas) {
  // A lambda is the functor of a unification, with its body under it. Its
  // arguments' variables are its own: X$2 is not the clause's X, which mmc
  // warns about.
  DesugarResult shadowed{DesugarText(
      "p(X, F) :- F = (pred(X::in, Y::out) is det :- Y = X), q(X).\n")};
  EXPECT_EQ(shadowed.form,
      "Predicate p(X, F)\n"
      "| Conj #3\n"
      "| | Unify #1 F = pred(X$2::in, Y::out) is det\n"
      "| | | Unify #0 Y = X$2\n"
      "| | Call #2 q(X)\n");
  EXPECT_EQ(shadowed.messages, V{"variable X has overlapping scopes"});
  // A function's result is its last argument; arguments that are not
  // variables are unified at the start of the body, as in a clause head.
  // So is a result that is a variable, which is not the lambda's own
  // (manual, "Lambda expressions").
  EXPECT_EQ(Form("p(F) :- F = (func([H | _]) = H).\n"),
      "Predicate p(F)\n"
      "| Unify #3 F = func($1) = ($4)\n"
      "| | Conj #2\n"
      "| | | Unify #0 $1 = [H | _$3]\n"
      "| | | Unify #1 $4 = H\n");
  // The state variables outside may be read; those that the head names
  // are the lambda's own.
  EXPECT_EQ(Form("p(!S, F) :- F = (pred(!.S::in, !:S::out) is det :- "
                 "q(!.S, !S)).\n"),
      "Predicate p(S!0, S!3, F)\n"
      "| Conj #3\n"
      "| | Unify #1 F = pred(S!1::in, S!2::out) is det\n"
      "| | | Call #0 q(S!1, S!1, S!2)\n"
      "| | Unify #2 S!3 = S!0\n");
  // A DCG lambda's last two arguments are its implicit ones.
  EXPECT_EQ(Form("p(F) :- F = (pred(in, out) is semidet --> [x]).\n"),
      "Predicate p(F)\n"
      "| Unify #3 F = pred(dcg!0::in, dcg!1::out) is semidet\n"
      "| | Conj #2\n"
      "| | | Unify #1 dcg!0 = [$3 | dcg!1]\n"
      "| | | Unify #0 $3 = x\n");
  auto messages{[](llvm::StringRef text) { return DesugarText(text).messages; }};
  EXPECT_EQ(messages("p(!S, F) :- F = (pred(X::out) is det :- q(X, !S)).\n"),
      V{"!:S cannot be used in a lambda expression, which may only read the "
        "state variables outside it, as !.S"});
  EXPECT_EQ(messages("p(F) :- F = (pred(!S) is det :- q(!S)).\n"),
      V{"!S cannot be an argument of a lambda expression; you probably "
        "meant !.S or !:S"});
  // some [!S] makes a state variable of the lambda's own, which hides the
  // one outside, with a warning.
  EXPECT_EQ(messages("p(!S, F) :- F = (pred(Y::out) is det :- "
                     "some [!S] (!:S = 1, Y = !.S)).\n"),
      V{"the new state variable !S shadows the one outside"});
}

TEST(DesugarTest, ConditionalExpressions) {
  // As in mmc, X = (if C then T else E) is the goal if C then X = T else
  // X = E, and the state variables are threaded as in it.
  EXPECT_EQ(Form("p(!S) :- Y = (if q(!S) then 10 else 20), !:S = !.S + Y.\n"),
      "Predicate p(S!0, S!3)\n"
      "| Conj #9\n"
      "| | IfThenElse #7\n"
      "| | | Call #0 q(S!0, S!1)\n"
      "| | | Conj #6\n"
      "| | | | Unify #1 Y = 10\n"
      "| | | | Unify #3 S!2 = S!1\n"
      "| | | Conj #5\n"
      "| | | | Unify #2 Y = 20\n"
      "| | | | Unify #4 S!2 = S!0\n"
      "| | Unify #8 S!3 = '+'(S!2, Y)\n");
  // Within a term, the expression is a variable that the if-then-else
  // binds.
  EXPECT_EQ(Form("p(X) :- X = f(if q then a else b).\n"),
      "Predicate p(X)\n"
      "| Conj #5\n"
      "| | Unify #4 X = f($1)\n"
      "| | IfThenElse #3\n"
      "| | | Call #0 q\n"
      "| | | Unify #1 $1 = a\n"
      "| | | Unify #2 $1 = b\n");
}

TEST(DesugarTest, Try) {
  // mmc's expansion: magic_exception_result stands for the call of
  // exception.try, which code generation makes; the goal's updates are seen
  // in the then part only, and a catch sees the version before the goal. A
  // catch that does not match rethrows.
  EXPECT_EQ(Form("p(!S) :- ( try [] q(!S) then r(!S) catch 42 -> true ).\n"),
      "Predicate p(S!0, S!3)\n"
      "| Scope #19 Try [TryResult]\n"
      "| | Conj #18\n"
      "| | | Call #16 exception.magic_exception_result(TryResult)\n"
      "| | | Disj #17\n"
      "| | | | Conj #14\n"
      "| | | | | Unify #9 TryResult = exception.succeeded($7)\n"
      "| | | | | Unify #10 $7 = {}\n"
      "| | | | | Scope #1 TryGoal\n"
      "| | | | | | Call #0 q(S!0, S!1)\n"
      "| | | | | Conj #8\n"
      "| | | | | | Call #2 r(S!1, S!2)\n"
      "| | | | | | Unify #6 S!3 = S!2\n"
      "| | | | Conj #15\n"
      "| | | | | Unify #13 TryResult = exception.exception($4)\n"
      "| | | | | IfThenElse #12\n"
      "| | | | | | Conj #5\n"
      "| | | | | | | Call #3 exception.exc_univ_to_type($4, $5)\n"
      "| | | | | | | Unify #4 $5 = 42\n"
      "| | | | | | Unify #7 S!3 = S!0\n"
      "| | | | | | Call #11 exception.rethrow(TryResult)\n");
  // An io(!IO) parameter's version before and after the goal are the
  // scope's, after the result; a catch_any's value is exc_univ_value's.
  EXPECT_EQ(Form("p(!IO) :- ( try [io(!IO)] q(!IO) then true "
                 "catch_any E -> r(E, !IO) ).\n"),
      "Predicate p(IO!0, IO!3)\n"
      "| Scope #16 Try [TryResult, IO!0, IO!1]\n"
      "| | Conj #15\n"
      "| | | Call #13 exception.magic_exception_result(TryResult)\n"
      "| | | Disj #14\n"
      "| | | | Conj #11\n"
      "| | | | | Unify #6 TryResult = exception.succeeded($7)\n"
      "| | | | | Unify #7 $7 = {}\n"
      "| | | | | Scope #1 TryGoal [IO!0]\n"
      "| | | | | | Call #0 q(IO!0, IO!1)\n"
      "| | | | | Unify #4 IO!3 = IO!1\n"
      "| | | | Conj #12\n"
      "| | | | | Unify #10 TryResult = exception.exception($3)\n"
      "| | | | | Conj #9\n"
      "| | | | | | Unify #2 E = exception.exc_univ_value($3)\n"
      "| | | | | | Conj #8\n"
      "| | | | | | | Call #3 r(E, IO!0, IO!2)\n"
      "| | | | | | | Unify #5 IO!3 = IO!2\n");
}

TEST(DesugarTest, Atomic) {
  // The outer state is hidden inside; each alternative has inner state of
  // its own, whose last version is its first if it does not change.
  EXPECT_EQ(Form("p(V, Y, !IO) :- atomic [outer(!IO), inner(!S), vars([Y])] "
                 "( read(V, Y, !S) or_else Y = 0 ).\n"),
      "Predicate p(V, Y, IO!0, IO!1)\n"
      "| Atomic #4 outer [IO!0, IO!1] vars [Y]\n"
      "| | inner [S!0, S!1]\n"
      "| | | Call #0 read(V, Y, S!0, S!1)\n"
      "| | or_else inner [S!2, S!3]\n"
      "| | | Conj #3\n"
      "| | | | Unify #1 Y = 0\n"
      "| | | | Unify #2 S!3 = S!2\n");
  auto messages{[](llvm::StringRef text) { return DesugarText(text).messages; }};
  EXPECT_EQ(messages("p(!IO) :- atomic [outer(!IO), inner(!S)] q(!IO).\n"),
      (V{"state variable !.IO is not visible in this context",
          "state variable !:IO is not visible in this context"}));
}

TEST(DesugarTest, ScopeLists) {
  // As in mmc, !.S in the list is the version before the goal, !:S the one
  // after it, and !S both.
  auto vars{[](llvm::StringRef list) {
    std::string form{Form("p(!S) :- promise_equivalent_solutions " +
        list.str() + " q(!S).\n")};
    std::size_t at{form.find("PromiseSolutions")};
    return form.substr(at, form.find('\n', at) - at);
  }};
  EXPECT_EQ(vars("[!.S]"), "PromiseSolutions [S!0]");
  EXPECT_EQ(vars("[!:S]"), "PromiseSolutions [S!1]");
  EXPECT_EQ(vars("[X, !S]"), "PromiseSolutions [X, S!0, S!1]");
}

TEST(DesugarTest, Quantification) {
  // A variable local to each of two disjuncts is two variables; a
  // variable shared with a conjunct is one. A variable is a nonlocal of a
  // goal only if it also occurs outside it.
  EXPECT_EQ(Form("p(N) :- ( X = N ; q(X) ).\n", true),
      "Predicate p(N)\n"
      "| Disj #2 ~ [N]\n"
      "| | Unify #0 X = N ~ [N]\n"
      "| | Call #1 q(X$2) ~ []\n");
  EXPECT_EQ(Form("p(N) :- ( X = N ; q(X) ), r(X).\n", true),
      "Predicate p(N)\n"
      "| Conj #4 ~ [N]\n"
      "| | Disj #2 ~ [N, X]\n"
      "| | | Unify #0 X = N ~ [N, X]\n"
      "| | | Call #1 q(X) ~ [X]\n"
      "| | Call #3 r(X) ~ [X]\n");
  // The condition and the then part share their variables, apart from the
  // else part's.
  EXPECT_EQ(Form("p :- ( if q(X) then r(X) else s(X) ).\n", true),
      "Predicate p\n"
      "| IfThenElse #3 ~ []\n"
      "| | Call #0 q(X) ~ [X]\n"
      "| | Call #1 r(X) ~ [X]\n"
      "| | Call #2 s(X$1) ~ []\n");
  // A negation's local variables are its own, but two negations are not
  // parallel, so they share theirs.
  EXPECT_EQ(Form("p :- \\+ (q(X), r(X)).\n", true),
      "Predicate p\n"
      "| Not #3 ~ []\n"
      "| | Conj #2 ~ []\n"
      "| | | Call #0 q(X) ~ [X]\n"
      "| | | Call #1 r(X) ~ [X]\n");
  EXPECT_EQ(Form("p :- \\+ q(X), \\+ r(X).\n", true),
      "Predicate p\n"
      "| Conj #4 ~ []\n"
      "| | Not #1 ~ [X]\n"
      "| | | Call #0 q(X) ~ [X]\n"
      "| | Not #3 ~ [X]\n"
      "| | | Call #2 r(X) ~ [X]\n");
  // Two lambda expressions are parallel, but a variable outside both is
  // captured by each, and is a nonlocal of the goals beside them.
  EXPECT_EQ(Form("p(P, Q) :- P = (pred(A::out) is det :- A = X), "
                 "Q = (pred(B::out) is det :- B = X).\n",
                true),
      "Predicate p(P, Q)\n"
      "| Conj #4 ~ [P, Q]\n"
      "| | Unify #1 P = pred(A::out) is det ~ [P]\n"
      "| | | Unify #0 A = X ~ [A]\n"
      "| | Unify #3 Q = pred(B::out) is det ~ [Q]\n"
      "| | | Unify #2 B = X$5 ~ [B]\n");
  EXPECT_EQ(Form("p(P, X) :- P = (pred(A::out) is det :- A = X).\n", true),
      "Predicate p(P, X)\n"
      "| Unify #1 P = pred(A::out) is det ~ [P, X]\n"
      "| | Unify #0 A = X ~ [X, A]\n");
  // some quantifies a new variable; at the top of a condition, over the
  // condition and the then part.
  DesugarResult some{DesugarText(
      "p(X) :- X = 1, some [X] q(X), ( if some [Y] r(Y) then s(Y) else t(Y) ).\n",
      true)};
  EXPECT_EQ(some.form,
      "Predicate p(X)\n"
      "| Conj #8 ~ [X]\n"
      "| | Unify #0 X = 1 ~ [X]\n"
      "| | Scope #2 Some [X$2] ~ []\n"
      "| | | Call #1 q(X$2) ~ []\n"
      "| | IfThenElse #7 ~ []\n"
      "| | | Scope #4 Some [Y] ~ [Y]\n"
      "| | | | Call #3 r(Y) ~ [Y]\n"
      "| | | Call #5 s(Y) ~ [Y]\n"
      "| | | Call #6 t(Y$3) ~ []\n");
  EXPECT_EQ(some.messages, V{"variable X has overlapping scopes"});
}

TEST(DesugarTest, NotYetImplemented) {
  DesugarResult result{DesugarText(":- mutable(c, int, 0, ground, []).\nq.\n")};
  EXPECT_EQ(result.messages, V{"desugaring mutable declarations"});
  EXPECT_EQ(result.form, "Predicate q\n| Conj #0\n");
}

} // namespace
