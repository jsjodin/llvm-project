add_merkurius_unittest(MerkuriusRuntimeTests
  EncodeTest.cpp
  Float16Test.cpp
  MachineTest.cpp
  NodeRoutesTest.cpp
  MailboxTest.cpp
  OpenTest.cpp
  ProcessTest.cpp
  StackTest.cpp
  )

target_include_directories(MerkuriusRuntimeTests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime
  )

target_link_libraries(MerkuriusRuntimeTests
  PRIVATE
  merkrt
  )
