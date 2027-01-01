set(LLVM_LINK_COMPONENTS
  FrontendOpenMP
  Support
  )

add_merkurius_unittest(MerkuriusCodeGenTests
  OpenMPClausesTest.cpp
  UnusedOpsTest.cpp
  )

target_link_libraries(MerkuriusCodeGenTests
  PRIVATE
  MerkuriusCodeGen
  MerkuriusMerkDialect
  MLIRArithDialect
  MLIRIR
  MLIRParser
  )
