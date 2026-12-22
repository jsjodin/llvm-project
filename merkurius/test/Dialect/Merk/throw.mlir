// merk.throw prints as it is parsed, and lowers to the call of the
// library's throw/1, declared here as the module does not define it.
//
// RUN: merkc -fc1 -emit-merk %s -o %t.1.mlir
// RUN: FileCheck %s < %t.1.mlir
// RUN: merkc -fc1 -emit-merk %t.1.mlir -o %t.2.mlir
// RUN: diff %t.1.mlir %t.2.mlir
// RUN: merkc -fc1 -emit-llvm %s | FileCheck %s --check-prefix=LLVM

module @throw attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  // CHECK-LABEL: merk.proc private @throw.raise_1_0(%arg0: !merk.word, %arg1: !merk.type_info)
  // CHECK-NEXT: merk.throw %arg0 : !merk.word type %arg1
  // CHECK-NEXT: merk.fail
  merk.proc private @throw.raise_1_0(%x: !merk.word, %t: !merk.type_info) attributes {determinism = #merk.determinism<erroneous>} {
    merk.throw %x : !merk.word type %t
    merk.fail
  }
}
// LLVM: define internal tailcc void @throw.raise_1_0(ptr addrspace(1) %0, ptr addrspace(1) %1)
// LLVM: call tailcc void @exception.throw_1_0(ptr addrspace(1) %1, ptr addrspace(1) %0)
// LLVM: declare tailcc void @exception.throw_1_0(ptr addrspace(1), ptr addrspace(1))
