// merk.try prints as it is parsed. Lowering outlines its goal as a
// procedure of an environment in the frame, whose first slot is the goal's
// code, and calls the runtime's entry, merk_try_semidet for one that can
// fail, which calls the goal. A try whose goal cannot throw is an
// if-then-else of the goal and the succeeded and failed parts.
//
// RUN: merkc -fc1 -emit-merk %s -o %t.1.mlir
// RUN: FileCheck %s < %t.1.mlir
// RUN: merkc -fc1 -emit-merk %t.1.mlir -o %t.2.mlir
// RUN: diff %t.1.mlir %t.2.mlir
// RUN: merkc -fc1 -emit-llvm %s | FileCheck %s --check-prefix=LLVM

module @try attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  // CHECK-LABEL: merk.proc private @try.half_2_0(
  // CHECK: merk.try can_fail -> i64 {
  // CHECK:   merk.yield %{{.*}} : i64
  // CHECK: } succeeded {
  // CHECK: ^bb0(%{{.*}}: i64):
  // CHECK: } exception {
  // CHECK: ^bb0(%{{.*}}: !merk.term<"univ.univ">):
  // CHECK: } failed {
  merk.proc private @try.half_2_0(%x: i64) -> i64 attributes {determinism = #merk.determinism<det>} {
    %r = merk.try can_fail -> i64 {
      %zero = merk.constant 0 : i64
      %pos = arith.cmpi sgt, %x, %zero : i64
      merk.guard %pos
      %two = merk.constant 2 : i64
      %big = arith.cmpi sgt, %x, %two : i64
      merk.throw_if %big, "too big"
      %h = arith.divsi %x, %two : i64
      merk.yield %h : i64
    } succeeded {
    ^bb0(%h: i64):
      merk.yield %h : i64
    } exception {
    ^bb0(%u: !merk.term<"univ.univ">):
      %m = merk.constant -1 : i64
      merk.yield %m : i64
    } failed {
      %z = merk.constant 0 : i64
      merk.yield %z : i64
    }
    merk.succeed %r : i64
  }

  // CHECK-LABEL: merk.proc private @try.double_2_0(
  // CHECK: merk.try -> i64 {
  merk.proc private @try.double_2_0(%x: i64) -> i64 attributes {determinism = #merk.determinism<det>} {
    %r = merk.try -> i64 {
      %d = arith.addi %x, %x : i64
      merk.yield %d : i64
    } succeeded {
    ^bb0(%d: i64):
      merk.yield %d : i64
    } exception {
    ^bb0(%u: !merk.term<"univ.univ">):
      %m = merk.constant -1 : i64
      merk.yield %m : i64
    } failed {
    }
    merk.succeed %r : i64
  }
}
// LLVM-LABEL: define internal tailcc i64 @try.half_2_0(
// LLVM: alloca { ptr, i64, i64 }
// LLVM: store ptr @try.half_2_0.cont.0
// LLVM: call tailcc { ptr addrspace(1), ptr addrspace(1), ptr addrspace(1) } @merk_try_semidet(
// LLVM-LABEL: define internal tailcc i1 @try.half_2_0.cont.0(ptr %0)
// LLVM-LABEL: define internal tailcc i64 @try.double_2_0(
// LLVM-NOT: merk_try
// LLVM: add i64
// LLVM-NOT: merk_try
// LLVM: ret i64
// LLVM: declare tailcc { ptr addrspace(1), ptr addrspace(1), ptr addrspace(1) } @merk_try_semidet(ptr addrspace(1), ptr)
