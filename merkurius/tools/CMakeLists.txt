add_subdirectory(merkc)
add_subdirectory(merkurius-term-fuzzer)

# merkrun, the launcher of a job of several nodes (utils/merkrun), beside
# merkc in the build's bin and in the install's. The lit tests run it from
# the source tree.
set(merkrun_source ${CMAKE_CURRENT_SOURCE_DIR}/../utils/merkrun)
set(merkrun_output ${LLVM_RUNTIME_OUTPUT_INTDIR}/merkrun)
add_custom_command(OUTPUT ${merkrun_output}
  COMMAND ${CMAKE_COMMAND} -E copy ${merkrun_source} ${merkrun_output}
  DEPENDS ${merkrun_source}
  COMMENT "Copying merkrun")
add_custom_target(merkrun ALL DEPENDS ${merkrun_output})
install(PROGRAMS ${merkrun_source} DESTINATION ${CMAKE_INSTALL_BINDIR}
  COMPONENT merkrun)
