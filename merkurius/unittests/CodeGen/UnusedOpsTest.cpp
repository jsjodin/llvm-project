//===-- unittests/CodeGen/UnusedOpsTest.cpp -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "merkurius/CodeGen/Lowering.h"
#include "merkurius/Dialect/Merk/IR/MerkDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

namespace {

// Unused pure values, which go, and tests that bind nothing, which stay: a
// negation of a goal that always succeeds, a switch with can_fail whose
// cases bind nothing, and an if-then-else, unused, whose then part holds
// such a switch.
constexpr const char *kProc{R"mlir(
module {
  merk.proc private @u.p_1_0(%x: i64) -> i64 attributes {determinism = #merk.determinism<semidet>} {
    %c = arith.constant 7 : i64
    %s = arith.addi %x, %c : i64
    %w = merk.to_word %s : i64
    merk.not {
      merk.yield
    }
    merk.switch %x : i64 cases [[1], [2]] can_fail {
      merk.yield
    }, {
      merk.yield
    }
    %r = merk.switch %x : i64 -> i64 cases [[1], [2]] {
      merk.yield %x : i64
    }, {
      merk.yield %c : i64
    }
    %y = merk.ite -> i64 {
      merk.yield
    } then {
      merk.switch %x : i64 cases [[3]] can_fail {
        merk.yield
      }
      merk.yield %x : i64
    } else {
      merk.yield %x : i64
    }
    merk.succeed %x : i64
  }
}
)mlir"};

// Tests in merk.fail and merk.guard: an if-then-else whose condition is a
// guard, and one whose else part fails, neither's result used.
constexpr const char *kGuards{R"mlir(
module {
  merk.proc private @u.q_1_0(%x: i64) attributes {determinism = #merk.determinism<semidet>} {
    %zero = arith.constant 0 : i64
    %y = merk.ite -> i64 {
      %lt = arith.cmpi slt, %x, %zero : i64
      merk.guard %lt
      merk.yield
    } then {
      merk.yield %x : i64
    } else {
      merk.yield %zero : i64
    }
    %z = merk.ite -> i64 {
      merk.yield
    } then {
      merk.yield %x : i64
    } else {
      merk.fail
    }
    merk.succeed
  }
}
)mlir"};

class UnusedOpsTest : public testing::Test {
protected:
  UnusedOpsTest() {
    context_.loadDialect<merkurius::merk::MerkDialect, mlir::arith::ArithDialect>();
  }

  mlir::OwningOpRef<mlir::ModuleOp> Parse(const char *source = kProc) {
    return mlir::parseSourceString<mlir::ModuleOp>(source, &context_);
  }

  static int Count(mlir::ModuleOp module, llvm::StringRef name) {
    int count{0};
    module.walk([&](mlir::Operation *op) {
      count += op->getName().getStringRef() == name;
    });
    return count;
  }

  mlir::MLIRContext context_;
};

// MLIR's own query: a test is not trivially dead; a switch that cannot
// fail is, and so is the unused coercion. (The addition it reads is dead
// only once the coercion is gone.)
TEST_F(UnusedOpsTest, TestsAreNotTriviallyDead) {
  mlir::OwningOpRef<mlir::ModuleOp> module{Parse()};
  ASSERT_TRUE(module);
  int tests{0}, dead{0};
  module->walk([&](mlir::Operation *op) {
    llvm::StringRef name{op->getName().getStringRef()};
    if (name == "merk.not" || name == "merk.ite" ||
        (name == "merk.switch" && op->hasAttr("can_fail"))) {
      EXPECT_FALSE(mlir::isOpTriviallyDead(op)) << name.str();
      ++tests;
    } else if (name == "merk.switch" || name == "merk.to_word") {
      EXPECT_TRUE(mlir::isOpTriviallyDead(op)) << name.str();
      ++dead;
    }
  });
  EXPECT_EQ(tests, 4);
  EXPECT_EQ(dead, 2);
}

// The sweep erases the unused pure values, and what only they used, but
// none of the tests.
TEST_F(UnusedOpsTest, SweepKeepsTests) {
  mlir::OwningOpRef<mlir::ModuleOp> module{Parse()};
  ASSERT_TRUE(module);
  merkurius::codegen::EraseUnusedOps(module->getOperation());
  EXPECT_EQ(Count(*module, "merk.to_word"), 0);
  EXPECT_EQ(Count(*module, "arith.addi"), 0);
  EXPECT_EQ(Count(*module, "arith.constant"), 0);
  EXPECT_EQ(Count(*module, "merk.not"), 1);
  EXPECT_EQ(Count(*module, "merk.ite"), 1);
  EXPECT_EQ(Count(*module, "merk.switch"), 2);
}

// merk.fail and merk.guard declare their effect, failure, and nothing else:
// an op that holds them has known effects, all on the failure resource, and
// is not trivially dead, though nothing uses it.
TEST_F(UnusedOpsTest, FailureIsDeclared) {
  mlir::OwningOpRef<mlir::ModuleOp> module{Parse(kGuards)};
  ASSERT_TRUE(module);
  int checked{0};
  module->walk([&](mlir::Operation *op) {
    llvm::StringRef name{op->getName().getStringRef()};
    if (name != "merk.guard" && name != "merk.fail" && name != "merk.ite") {
      return;
    }
    ++checked;
    std::optional<llvm::SmallVector<mlir::MemoryEffects::EffectInstance>>
        effects{mlir::getEffectsRecursively(op)};
    ASSERT_TRUE(effects.has_value()) << name.str();
    EXPECT_FALSE(effects->empty()) << name.str();
    for (const mlir::MemoryEffects::EffectInstance &effect : *effects) {
      EXPECT_TRUE(mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect()));
      EXPECT_TRUE(
          mlir::isa<merkurius::merk::FailureResource>(effect.getResource()))
          << name.str();
    }
    if (name == "merk.ite") {
      EXPECT_FALSE(mlir::isOpTriviallyDead(op));
    }
  });
  EXPECT_EQ(checked, 4);
  merkurius::codegen::EraseUnusedOps(module->getOperation());
  EXPECT_EQ(Count(*module, "merk.ite"), 2);
}

} // namespace
