// The merk verifiers. Each module is checked on its own.
//
// RUN: split-file --leading-lines %s %t
// RUN: not merkc -fc1 -emit-merk %t/outputs.mlir 2>&1 | FileCheck %s --check-prefix=OUTPUTS
// RUN: not merkc -fc1 -emit-merk %t/output-type.mlir 2>&1 | FileCheck %s --check-prefix=OUTPUT-TYPE
// RUN: not merkc -fc1 -emit-merk %t/callee.mlir 2>&1 | FileCheck %s --check-prefix=CALLEE
// RUN: not merkc -fc1 -emit-merk %t/call-type.mlir 2>&1 | FileCheck %s --check-prefix=CALL-TYPE
// RUN: not merkc -fc1 -emit-merk %t/entry.mlir 2>&1 | FileCheck %s --check-prefix=ENTRY
// RUN: not merkc -fc1 -emit-merk %t/entry-arguments.mlir 2>&1 | FileCheck %s --check-prefix=ENTRY-ARGUMENTS
// RUN: not merkc -fc1 -emit-merk %t/determinism.mlir 2>&1 | FileCheck %s --check-prefix=DETERMINISM
// RUN: not merkc -fc1 -emit-merk %t/constant.mlir 2>&1 | FileCheck %s --check-prefix=CONSTANT
// RUN: not merkc -fc1 -emit-llvm %t/foreign.mlir 2>&1 | FileCheck %s --check-prefix=FOREIGN
// RUN: not merkc -fc1 -emit-merk %t/switch-regions.mlir 2>&1 | FileCheck %s --check-prefix=SWITCH-REGIONS
// RUN: not merkc -fc1 -emit-merk %t/switch-case.mlir 2>&1 | FileCheck %s --check-prefix=SWITCH-CASE
// RUN: not merkc -fc1 -emit-merk %t/switch-constant.mlir 2>&1 | FileCheck %s --check-prefix=SWITCH-CONSTANT
// RUN: not merkc -fc1 -emit-merk %t/yield.mlir 2>&1 | FileCheck %s --check-prefix=YIELD
// RUN: not merkc -fc1 -emit-merk %t/array-get.mlir 2>&1 | FileCheck %s --check-prefix=ARRAY-GET
// RUN: not merkc -fc1 -emit-merk %t/array-set.mlir 2>&1 | FileCheck %s --check-prefix=ARRAY-SET
// RUN: not merkc -fc1 -emit-merk %t/construct.mlir 2>&1 | FileCheck %s --check-prefix=CONSTRUCT
// RUN: not merkc -fc1 -emit-merk %t/deconstruct.mlir 2>&1 | FileCheck %s --check-prefix=DECONSTRUCT
// RUN: not merkc -fc1 -emit-merk %t/switch-functor.mlir 2>&1 | FileCheck %s --check-prefix=SWITCH-FUNCTOR
// RUN: not merkc -fc1 -emit-llvm %t/type-def.mlir 2>&1 | FileCheck %s --check-prefix=TYPE-DEF
// RUN: not merkc -fc1 -emit-llvm %t/functor.mlir 2>&1 | FileCheck %s --check-prefix=FUNCTOR
// RUN: not merkc -fc1 -emit-merk %t/instance.mlir 2>&1 | FileCheck %s --check-prefix=INSTANCE
// RUN: not merkc -fc1 -emit-merk %t/nondet-callee.mlir 2>&1 | FileCheck %s --check-prefix=NONDET-CALLEE
// RUN: not merkc -fc1 -emit-merk %t/nondet-call-type.mlir 2>&1 | FileCheck %s --check-prefix=NONDET-CALL-TYPE
// RUN: not merkc -fc1 -emit-merk %t/solution.mlir 2>&1 | FileCheck %s --check-prefix=SOLUTION
// RUN: not merkc -fc1 -emit-merk %t/aggregate-results.mlir 2>&1 | FileCheck %s --check-prefix=AGGREGATE-RESULTS
// RUN: not merkc -fc1 -emit-merk %t/aggregate-step.mlir 2>&1 | FileCheck %s --check-prefix=AGGREGATE-STEP
// RUN: not merkc -fc1 -emit-merk %t/aggregate-yield.mlir 2>&1 | FileCheck %s --check-prefix=AGGREGATE-YIELD
// RUN: not merkc -fc1 -emit-merk %t/aggregate-solution.mlir 2>&1 | FileCheck %s --check-prefix=AGGREGATE-SOLUTION
// RUN: not merkc -fc1 -emit-merk %t/solution-type.mlir 2>&1 | FileCheck %s --check-prefix=SOLUTION-TYPE
// RUN: not merkc -fc1 -emit-merk %t/soft-ite-type.mlir 2>&1 | FileCheck %s --check-prefix=SOFT-ITE-TYPE
// RUN: not merkc -fc1 -emit-merk %t/nondet-call-closure.mlir 2>&1 | FileCheck %s --check-prefix=NONDET-CALL-CLOSURE
// RUN: not merkc -fc1 -emit-merk %t/moves.mlir 2>&1 | FileCheck %s --check-prefix=MOVES
// RUN: not merkc -fc1 -emit-merk %t/receive-cases.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-CASES
// RUN: not merkc -fc1 -emit-merk %t/receive-counts.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-COUNTS
// RUN: not merkc -fc1 -emit-merk %t/receive-matcher.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-MATCHER
// RUN: not merkc -fc1 -emit-merk %t/receive-captured.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-CAPTURED
// RUN: not merkc -fc1 -emit-merk %t/receive-unit-count.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-UNIT-COUNT
// RUN: not merkc -fc1 -emit-merk %t/receive-unit-closure.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-UNIT-CLOSURE
// RUN: not merkc -fc1 -emit-merk %t/receive-plain-cases.mlir 2>&1 | FileCheck %s --check-prefix=RECEIVE-PLAIN-CASES
// RUN: not merkc -fc1 -emit-merk %t/send-key.mlir 2>&1 | FileCheck %s --check-prefix=SEND-KEY
// RUN: not merkc -fc1 -emit-merk %t/send-kind.mlir 2>&1 | FileCheck %s --check-prefix=SEND-KIND
// RUN: not merkc -fc1 -emit-merk %t/send-info.mlir 2>&1 | FileCheck %s --check-prefix=SEND-INFO
// RUN: not merkc -fc1 -emit-merk %t/send-no-info.mlir 2>&1 | FileCheck %s --check-prefix=SEND-NO-INFO
// RUN: not merkc -fc1 -emit-merk %t/spawn-body.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-BODY
// RUN: not merkc -fc1 -emit-merk %t/spawn-unit.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-UNIT
// RUN: not merkc -fc1 -emit-merk %t/spawn-info.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-INFO
// RUN: not merkc -fc1 -emit-merk %t/spawn-kind-info.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-KIND-INFO
// RUN: not merkc -fc1 -emit-merk %t/spawn-gpu.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-GPU
// RUN: not merkc -fc1 -emit-merk %t/spawn-place-stack.mlir 2>&1 | FileCheck %s --check-prefix=SPAWN-PLACE-STACK

//--- outputs.mlir
// OUTPUTS: outputs.mlir:[[@LINE+3]]:5: error: 'merk.succeed' op has 0 outputs, but its procedure has 1
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<det>} {
    merk.succeed
  }
}

//--- output-type.mlir
// OUTPUT-TYPE: output-type.mlir:[[@LINE+3]]:5: error: 'merk.succeed' op output of type 'i64' does not match the procedure's 'f64'
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%x: i64) -> f64 attributes {determinism = #merk.determinism<det>} {
    merk.succeed %x : i64
  }
}

//--- callee.mlir
// CALLEE: callee.mlir:[[@LINE+3]]:5: error: 'merk.call' op calls @nowhere, which is no procedure
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() attributes {determinism = #merk.determinism<det>} {
    merk.call @nowhere() : () -> ()
    merk.succeed
  }
}

//--- call-type.mlir
// CALL-TYPE: call-type.mlir:[[@LINE+4]]:5: error: 'merk.call' op does not match the type of @q
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @q(i64) attributes {determinism = #merk.determinism<det>}
  merk.proc @p() attributes {determinism = #merk.determinism<det>} {
    merk.call @q() : () -> ()
    merk.succeed
  }
}

//--- entry.mlir
// ENTRY: entry.mlir:[[@LINE+2]]:3: error: 'merk.entry' op names @nowhere, which is no procedure
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.entry @nowhere
}

//--- entry-arguments.mlir
// ENTRY-ARGUMENTS: entry-arguments.mlir:[[@LINE+5]]:3: error: 'merk.entry' op names @p, which has inputs or outputs
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%x: i64) attributes {determinism = #merk.determinism<det>} {
    merk.succeed
  }
  merk.entry @p
}

//--- determinism.mlir
// DETERMINISM: determinism.mlir:[[@LINE+2]]:62: error: expected ::merkurius::merk::Determinism to be one of: det, semidet, multi, nondet, cc_multi, cc_nondet, erroneous, failure
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() attributes {determinism = #merk.determinism<sometimes>} {
    merk.succeed
  }
}

//--- constant.mlir
// CONSTANT: constant.mlir:[[@LINE+3]]:10: error: 'merk.constant' op is not an integer, float or string constant
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() attributes {determinism = #merk.determinism<det>} {
    %0 = merk.constant "text" : i64
    merk.succeed
  }
}

//--- foreign.mlir
// Without #line directives, clang's errors are in the temporary C file.
// FOREIGN: merk-foreign-{{.*}}.c:1:1: error: unknown type name 'not_a_type'
// FOREIGN: merkc: error: clang could not compile the module's foreign code
module attributes {merk.foreign_code = "not_a_type f(void);\0A", llvm.target_triple = "x86_64-unknown-linux-gnu"} {
}

//--- switch-regions.mlir
// SWITCH-REGIONS: switch-regions.mlir:[[@LINE+3]]:5: error: 'merk.switch' op has 2 cases but 1 regions
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%x: i64) attributes {determinism = #merk.determinism<semidet>} {
    merk.switch %x : i64 cases [[1], [2]] can_fail {
      merk.yield
    }
    merk.succeed
  }
}

//--- switch-case.mlir
// SWITCH-CASE: switch-case.mlir:[[@LINE+3]]:5: error: 'merk.switch' op has a case that is not a list of constants
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%x: i64) attributes {determinism = #merk.determinism<det>} {
    merk.switch %x : i64 cases [[]] {
      merk.yield
    }
    merk.succeed
  }
}

//--- switch-constant.mlir
// SWITCH-CONSTANT: switch-constant.mlir:[[@LINE+3]]:5: error: 'merk.switch' op has a case constant that is not of type 'i64'
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%x: i64) attributes {determinism = #merk.determinism<det>} {
    merk.switch %x : i64 cases [[1 : i32]] {
      merk.yield
    }
    merk.succeed
  }
}

//--- yield.mlir
// YIELD: yield.mlir:[[@LINE+3]]:5: error: 'merk.yield' op expects parent op to be one of 'merk.ite, merk.switch, merk.not, merk.aggregate, merk.try'
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() attributes {determinism = #merk.determinism<det>} {
    merk.yield
  }
}

//--- array-get.mlir
// ARRAY-GET: array-get.mlir:[[@LINE+3]]:10: error: 'merk.array_get' op result of type 'f64' is not of the array's element type 'i64'
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%a: !merk.array<i64>, %i: i64) -> f64 attributes {determinism = #merk.determinism<det>} {
    %x = merk.array_get %a[%i] : !merk.array<i64> -> f64
    merk.succeed %x : f64
  }
}

//--- array-set.mlir
// ARRAY-SET: array-set.mlir:[[@LINE+3]]:10: error: 'merk.array_set' op element of type '!merk.string' is not of the array's element type 'i64'
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%a: !merk.array<i64>, %i: i64, %s: !merk.string) -> !merk.array<i64> attributes {determinism = #merk.determinism<det>} {
    %b = merk.array_set %a[%i], %s : !merk.array<i64>, !merk.string
    merk.succeed %b : !merk.array<i64>
  }
}

//--- construct.mlir
// CONSTRUCT: construct.mlir:[[@LINE+4]]:10: error: 'merk.construct' op has 1 arguments for a functor of arity 2
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.type_def "t" [#merk.constructor<"f"(i64, i64)>]
  merk.proc @p(%x: i64) -> !merk.term<"t"> attributes {determinism = #merk.determinism<det>} {
    %t = merk.construct #merk.functor<"f", 2>(%x : i64) -> !merk.term<"t">
    merk.succeed %t : !merk.term<"t">
  }
}

//--- deconstruct.mlir
// DECONSTRUCT: deconstruct.mlir:[[@LINE+4]]:10: error: 'merk.deconstruct' op has 1 results for a functor of arity 2
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.type_def "t" [#merk.constructor<"f"(i64, i64)>]
  merk.proc @p(%t: !merk.term<"t">) -> i64 attributes {determinism = #merk.determinism<det>} {
    %x = merk.deconstruct #merk.functor<"f", 2> %t : !merk.term<"t"> -> i64
    merk.succeed %x : i64
  }
}

//--- switch-functor.mlir
// SWITCH-FUNCTOR: switch-functor.mlir:[[@LINE+4]]:5: error: 'merk.switch' op has a case constant that is not a functor
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.type_def "t" [#merk.constructor<"f">, #merk.constructor<"g">]
  merk.proc @p(%t: !merk.term<"t">) attributes {determinism = #merk.determinism<semidet>} {
    merk.switch %t : !merk.term<"t"> cases [[0]] can_fail {
      merk.yield
    }
    merk.succeed
  }
}

//--- type-def.mlir
// TYPE-DEF: type-def.mlir:[[@LINE+3]]:10: error: 'merk.construct' op is on a type with no merk.type_def
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p() -> !merk.term<"t"> attributes {determinism = #merk.determinism<det>} {
    %t = merk.construct #merk.functor<"f", 0> -> !merk.term<"t">
    merk.succeed %t : !merk.term<"t">
  }
}

//--- functor.mlir
// FUNCTOR: functor.mlir:[[@LINE+4]]:11: error: 'merk.has_functor' op has a functor its type does not have
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.type_def "t" [#merk.constructor<"f">, #merk.constructor<"g">]
  merk.proc @p(%t: !merk.term<"t">) attributes {determinism = #merk.determinism<semidet>} {
    %is = merk.has_functor #merk.functor<"f", 1> %t : !merk.term<"t">
    merk.guard %is
    merk.succeed
  }
}

//--- instance.mlir
// INSTANCE: instance.mlir:[[@LINE+3]]:10: error: 'merk.typeclass_info' op names @nothing, which is no instance
module {
  merk.proc @p() -> !merk.typeclass_info attributes {determinism = #merk.determinism<det>} {
    %d = merk.typeclass_info @nothing
    merk.succeed %d : !merk.typeclass_info
  }
}

//--- nondet-callee.mlir
// NONDET-CALLEE: nondet-callee.mlir:[[@LINE+7]]:5: error: 'merk.nondet_call' op calls @q, which is not nondet or multi
module {
  merk.proc @q() -> i64 attributes {determinism = #merk.determinism<det>} {
    %one = merk.constant 1 : i64
    merk.succeed %one : i64
  }
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<nondet>} {
    merk.nondet_call @q() {
    ^bb0(%x: i64):
      merk.succeed %x : i64
    }
  }
}

//--- nondet-call-type.mlir
// NONDET-CALL-TYPE: nondet-call-type.mlir:[[@LINE+6]]:5: error: 'merk.nondet_call' op does not match the type of @q
module {
  merk.proc @q() -> i64 attributes {determinism = #merk.determinism<nondet>} {
    merk.fail
  }
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<nondet>} {
    merk.nondet_call @q() {
    ^bb0(%x: i32):
      %y = arith.extsi %x : i32 to i64
      merk.succeed %y : i64
    }
  }
}

//--- solution.mlir
// SOLUTION: solution.mlir:[[@LINE+3]]:5: error: 'merk.solution' op is not in the generator of merk.each, merk.commit or merk.aggregate, or the condition of merk.soft_ite
module {
  merk.proc @p() attributes {determinism = #merk.determinism<det>} {
    merk.solution
  }
}

//--- solution-type.mlir
// SOLUTION-TYPE: solution-type.mlir:[[@LINE+5]]:7: error: 'merk.solution' op does not match the results of merk.commit
module {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<cc_multi>} {
    %r = merk.commit -> i64 {
      %one = merk.constant 1 : i32
      merk.solution %one : i32
    }
    merk.succeed %r : i64
  }
}

//--- soft-ite-type.mlir
// SOFT-ITE-TYPE: soft-ite-type.mlir:[[@LINE+6]]:9: error: 'merk.solution' op does not match the arguments of the then part
module {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<multi>} {
    merk.each {
      merk.soft_ite {
        %one = merk.constant 1 : i32
        merk.solution %one : i32
      } then {
      ^bb0(%x: i64):
        merk.solution %x : i64
      } else {
        %two = merk.constant 2 : i64
        merk.solution %two : i64
      }
    } then {
    ^bb0(%y: i64):
      merk.succeed %y : i64
    }
  }
}

//--- nondet-call-closure.mlir
// NONDET-CALL-CLOSURE: nondet-call-closure.mlir:[[@LINE+3]]:5: error: 'merk.nondet_call_closure' op has a continuation that does not take words
module {
  merk.proc @p(%c: !merk.closure) -> i64 attributes {determinism = #merk.determinism<nondet>} {
    merk.nondet_call_closure %c() {
    ^bb0(%x: i64):
      merk.succeed %x : i64
    }
  }
}

//--- aggregate-results.mlir
// AGGREGATE-RESULTS: aggregate-results.mlir:[[@LINE+4]]:10: error: 'merk.aggregate' op results do not match its operands
module {
  merk.proc @p() -> i32 attributes {determinism = #merk.determinism<det>} {
    %zero = merk.constant 0 : i64
    %r = merk.aggregate(%zero : i64) -> i32 {
      merk.fail
    } step {
    ^bb0(%x: i64, %a: i32):
      %go = arith.constant true
      merk.yield %go, %a : i1, i32
    }
    merk.succeed %r : i32
  }
}

//--- aggregate-step.mlir
// AGGREGATE-STEP: aggregate-step.mlir:[[@LINE+4]]:10: error: 'merk.aggregate' op step's last arguments do not match its results
module {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<det>} {
    %zero = merk.constant 0 : i64
    %r = merk.aggregate(%zero : i64) -> i64 {
      merk.fail
    } step {
    ^bb0(%x: i64, %a: i32):
      %go = arith.constant true
      %b = arith.extsi %a : i32 to i64
      merk.yield %go, %b : i1, i64
    }
    merk.succeed %r : i64
  }
}

//--- aggregate-yield.mlir
// AGGREGATE-YIELD: aggregate-yield.mlir:[[@LINE+4]]:10: error: 'merk.aggregate' op step does not yield an i1 and then values of its results' types
module {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<det>} {
    %zero = merk.constant 0 : i64
    %r = merk.aggregate(%zero : i64) -> i64 {
      merk.fail
    } step {
    ^bb0(%x: i64, %a: i64):
      merk.yield %a : i64
    }
    merk.succeed %r : i64
  }
}

//--- aggregate-solution.mlir
// AGGREGATE-SOLUTION: aggregate-solution.mlir:[[@LINE+7]]:9: error: 'merk.solution' op does not match the arguments of the step
module {
  merk.proc @p() -> i64 attributes {determinism = #merk.determinism<det>} {
    %zero = merk.constant 0 : i64
    %r = merk.aggregate(%zero : i64) -> i64 {
      merk.disj {
        %one = merk.constant 1 : i32
        merk.solution %one : i32
      }
    } step {
    ^bb0(%x: i64, %a: i64):
      %go = arith.constant true
      merk.yield %go, %a : i1, i64
    }
    merk.succeed %r : i64
  }
}

//--- moves.mlir
// MOVES: moves.mlir:[[@LINE+3]]:5: error: 'merk.foreign_call' op moves its inputs, which only a send of an array or a term does, not a call of @merk_device_send
module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  merk.proc @p(%m: !merk.term<"process.mailbox(int)">, %k: i64) attributes {determinism = #merk.determinism<det>} {
    merk.foreign_call @merk_device_send(%m, %k, %k) moves : (!merk.term<"process.mailbox(int)">, i64, i64) -> ()
    merk.succeed
  }
}

//--- receive-cases.mlir
// RECEIVE-CASES: receive-cases.mlir:[[@LINE+6]]:10: error: 'merk.receive' op needs a mailbox, a message type_info and a count of captured values for each matcher
module {
  merk.proc private @m(%w: !merk.word) -> !merk.word attributes {determinism = #merk.determinism<semidet>} {
    merk.succeed %w : !merk.word
  }
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) -> !merk.term<"process.receive_result(T0)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i matchers [@m, @m] counts [0, 0] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) : !merk.term<"process.timeout"> -> !merk.term<"process.receive_result(T0)">
    merk.succeed %0 : !merk.term<"process.receive_result(T0)">
  }
}

//--- receive-counts.mlir
// RECEIVE-COUNTS: receive-counts.mlir:[[@LINE+6]]:10: error: 'merk.receive' op counts 1 captured values, but has 0
module {
  merk.proc private @m(%w: !merk.word) -> !merk.word attributes {determinism = #merk.determinism<semidet>} {
    merk.succeed %w : !merk.word
  }
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) -> !merk.term<"process.receive_result(T0)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i matchers [@m] counts [1] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) : !merk.term<"process.timeout"> -> !merk.term<"process.receive_result(T0)">
    merk.succeed %0 : !merk.term<"process.receive_result(T0)">
  }
}

//--- receive-matcher.mlir
// RECEIVE-MATCHER: receive-matcher.mlir:[[@LINE+6]]:10: error: 'merk.receive' op names @m, which does not take its captured values and a message, giving one value, semidet, a word for a receive goal
module {
  merk.proc private @m(%w: !merk.word) -> !merk.word attributes {determinism = #merk.determinism<det>} {
    merk.succeed %w : !merk.word
  }
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) -> !merk.term<"process.receive_result(T0)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i matchers [@m] counts [0] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) : !merk.term<"process.timeout"> -> !merk.term<"process.receive_result(T0)">
    merk.succeed %0 : !merk.term<"process.receive_result(T0)">
  }
}

//--- receive-captured.mlir
// RECEIVE-CAPTURED: receive-captured.mlir:[[@LINE+6]]:10: error: 'merk.receive' op passes @m a captured value of type 'i64' for one of type '!merk.word'
module {
  merk.proc private @m(%x: !merk.word, %w: !merk.word) -> !merk.word attributes {determinism = #merk.determinism<semidet>} {
    merk.succeed %w : !merk.word
  }
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">, %c: i64) -> !merk.term<"process.receive_result(T0)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i matchers [@m] counts [1] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) captured(%c : i64) : !merk.term<"process.timeout"> -> !merk.term<"process.receive_result(T0)">
    merk.succeed %0 : !merk.term<"process.receive_result(T0)">
  }
}

//--- receive-unit-count.mlir
// RECEIVE-UNIT-COUNT: receive-unit-count.mlir:[[@LINE+3]]:10: error: 'merk.receive' op needs a closure, its one captured value, for each matcher that is a unit
module {
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) -> !merk.term<"process.received(int)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i plain matchers [unit] counts [0] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) : !merk.term<"process.timeout"> -> !merk.term<"process.received(int)">
    merk.succeed %0 : !merk.term<"process.received(int)">
  }
}

//--- receive-unit-closure.mlir
// RECEIVE-UNIT-CLOSURE: receive-unit-closure.mlir:[[@LINE+3]]:10: error: 'merk.receive' op needs a closure for a matcher that is a unit, not a value of type 'i64'
module {
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">, %c: i64) -> !merk.term<"process.received(int)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i plain matchers [unit] counts [1] on(%b : !merk.term<"process.mailbox(int)">) infos(%i) captured(%c : i64) : !merk.term<"process.timeout"> -> !merk.term<"process.received(int)">
    merk.succeed %0 : !merk.term<"process.received(int)">
  }
}

//--- receive-plain-cases.mlir
// RECEIVE-PLAIN-CASES: receive-plain-cases.mlir:[[@LINE+3]]:10: error: 'merk.receive' op is plain, of one mailbox, but has 2 cases
module {
  merk.proc @p(%t: !merk.term<"process.timeout">, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">, %c: !merk.closure) -> !merk.term<"process.received(int)"> attributes {determinism = #merk.determinism<det>} {
    %0 = merk.receive %t with %i plain matchers [unit, unit] counts [1, 1] on(%b, %b : !merk.term<"process.mailbox(int)">, !merk.term<"process.mailbox(int)">) infos(%i, %i) captured(%c, %c : !merk.closure, !merk.closure) : !merk.term<"process.timeout"> -> !merk.term<"process.received(int)">
    merk.succeed %0 : !merk.term<"process.received(int)">
  }
}

//--- send-key.mlir
// SEND-KEY: send-key.mlir:[[@LINE+3]]:5: error: 'merk.send' op needs a ring kind with a message type, and neither without
module {
  merk.proc @p(%m: i64, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) attributes {determinism = #merk.determinism<det>} {
    merk.send %m to %b as "int" : i64, !merk.term<"process.mailbox(int)">
    merk.succeed
  }
}

//--- send-kind.mlir
// SEND-KIND: send-kind.mlir:[[@LINE+3]]:5: error: 'merk.send' op has ring kind 3, not a word (0), an array (1) or a copied term (2)
module {
  merk.proc @p(%m: i64, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) attributes {determinism = #merk.determinism<det>} {
    merk.send %m to %b as "int" ring_kind 3 : i64, !merk.term<"process.mailbox(int)">
    merk.succeed
  }
}

//--- send-info.mlir
// SEND-INFO: send-info.mlir:[[@LINE+3]]:5: error: 'merk.send' op needs the message's type_info if, and only if, it is not the device runtime's send of a word or an array
module {
  merk.proc @p(%m: i64, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) attributes {determinism = #merk.determinism<det>} {
    merk.send %m to %b with %i as "int" ring_kind 0 : i64, !merk.term<"process.mailbox(int)">
    merk.succeed
  }
}

//--- send-no-info.mlir
// SEND-NO-INFO: send-no-info.mlir:[[@LINE+3]]:5: error: 'merk.send' op needs the message's type_info if, and only if, it is not the device runtime's send of a word or an array
module {
  merk.proc @p(%m: i64, %i: !merk.type_info, %b: !merk.term<"process.mailbox(int)">) attributes {determinism = #merk.determinism<det>} {
    merk.send %m to %b : i64, !merk.term<"process.mailbox(int)">
    merk.succeed
  }
}

//--- spawn-body.mlir
// SPAWN-BODY: spawn-body.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op needs its body to be a symbol, or a unit for a closure
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body "b"(%n : i64) with %i : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}

//--- spawn-unit.mlir
// SPAWN-UNIT: spawn-unit.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op needs a closure, its one captured value, for a body that is a unit
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body unit(%n : i64) with %i : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}

//--- spawn-info.mlir
// SPAWN-INFO: spawn-info.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op needs the type_info of its messages if, and only if, it spawns no declared kind
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body unit(%c : !merk.closure) : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}

//--- spawn-kind-info.mlir
// SPAWN-KIND-INFO: spawn-kind-info.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op needs the type_info of its messages if, and only if, it spawns no declared kind
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body @k(%n : i64) at %p : !merk.term<"process.place"> with %i kind "k" : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}

//--- spawn-gpu.mlir
// SPAWN-GPU: spawn-gpu.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op may run on a GPU only as a declared kind
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body unit(%c : !merk.closure) with %i on_gpu : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}

//--- spawn-place-stack.mlir
// SPAWN-PLACE-STACK: spawn-place-stack.mlir:[[@LINE+3]]:10: error: 'merk.spawn' op has both a place and a stack's size
module {
  merk.proc @p(%n: i64, %c: !merk.closure, %p: !merk.term<"process.place">, %i: !merk.type_info) attributes {determinism = #merk.determinism<det>} {
    %0 = merk.spawn body unit(%c : !merk.closure) at %p : !merk.term<"process.place"> stack %n with %i : !merk.term<"process.mailbox(T0)">
    merk.succeed
  }
}
