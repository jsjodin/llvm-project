# libmerkrt, the runtime library linked into every program (design
# document, "Runtime system"). It is built as a static library in the build
# directory's lib, where the driver looks for it beside bin/merkc, and
# installed there too.
add_library(merkrt STATIC
  array.cpp
  compute-units.cpp
  devices.cpp
  encode.cpp
  exception.cpp
  faults.cpp
  frame-info.cpp
  gpu-processes.cpp
  heap.cpp
  machine.cpp
  roots.cpp
  mailbox.cpp
  process.cpp
  main.cpp
  node.cpp
  offload.cpp
  open.cpp
  process-images.cpp
  read.cpp
  sha256.cpp
  start.cpp
  stack.cpp
  string.cpp
  trace.cpp
  type-info.cpp
  write.cpp
  )
set_target_properties(merkrt PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY ${LLVM_LIBRARY_OUTPUT_INTDIR}
  POSITION_INDEPENDENT_CODE ON
  FOLDER "Merkurius/Runtime")
install(TARGETS merkrt
  ARCHIVE DESTINATION lib${LLVM_LIBDIR_SUFFIX}
  COMPONENT merkrt)
# Programs link the runtime without libstdc++, whose headers alone it uses.
# LLVM's assertions define _GLIBCXX_ASSERTIONS, under which the headers of
# libstdc++ 12 and later call std::__glibcxx_assert_fail, which only the
# shared library defines; GCC 11's assert inline.
target_compile_options(merkrt PRIVATE -U_GLIBCXX_ASSERTIONS)

# The host's side of target regions (offload.cpp) uses the offload plugin's
# RPC protocol, LLVM libc's header-only one.
target_include_directories(merkrt PRIVATE ${LLVM_MAIN_SRC_DIR}/../libc)

# libmerkdevice-amdgcn.a, the device's runtime (device/device.cpp), as
# bitcode for any AMD GPU, which the driver links into the device image
# beside the OpenMP device runtime, and into GPU processes' images. It is
# compiled by this build's Clang, as the OpenMP device runtime is.
if (TARGET clang AND TARGET llvm-ar AND TARGET llvm-as AND
    "AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
  set(merk_device_bc ${CMAKE_CURRENT_BINARY_DIR}/device-amdgcn.bc)
  set(merk_device_array_bc ${CMAKE_CURRENT_BINARY_DIR}/device-array-amdgcn.bc)
  set(merk_device_wave_bc ${CMAKE_CURRENT_BINARY_DIR}/device-wave-amdgcn.bc)
  set(merk_device_lib ${LLVM_LIBRARY_OUTPUT_INTDIR}/libmerkdevice-amdgcn.a)
  add_custom_command(OUTPUT ${merk_device_bc}
    COMMAND $<TARGET_FILE:clang> --target=amdgcn-amd-amdhsa -nogpulib -O2
      -flto -fvisibility=hidden -fno-exceptions -fno-rtti -std=c++17
      -I${LLVM_MAIN_SRC_DIR}/../libc
      -c ${CMAKE_CURRENT_SOURCE_DIR}/device/device.cpp -o ${merk_device_bc}
    DEPENDS clang ${CMAKE_CURRENT_SOURCE_DIR}/device/device.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/rpc-opcodes.h
      ${CMAKE_CURRENT_SOURCE_DIR}/device-ring.h
      ${CMAKE_CURRENT_SOURCE_DIR}/place.h
      ${CMAKE_CURRENT_SOURCE_DIR}/copy.h
      ${CMAKE_CURRENT_SOURCE_DIR}/array.h
      ${CMAKE_CURRENT_SOURCE_DIR}/walk.h
      ${CMAKE_CURRENT_SOURCE_DIR}/descriptor.h
    COMMENT "Building the Merkurius device runtime for AMD GPUs")
  add_custom_command(OUTPUT ${merk_device_array_bc}
    COMMAND $<TARGET_FILE:clang> --target=amdgcn-amd-amdhsa -nogpulib -O2
      -flto -fvisibility=hidden -fno-exceptions -fno-rtti -std=c++17
      -c ${CMAKE_CURRENT_SOURCE_DIR}/array.cpp -o ${merk_device_array_bc}
    DEPENDS clang ${CMAKE_CURRENT_SOURCE_DIR}/array.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/array.h ${CMAKE_CURRENT_SOURCE_DIR}/walk.h
      ${CMAKE_CURRENT_SOURCE_DIR}/descriptor.h
    COMMENT "Building the Merkurius device runtime's arrays for AMD GPUs")
  # Copies and fills by every lane of a wave, whole-wave functions, which
  # Clang cannot write (device/wave.ll).
  add_custom_command(OUTPUT ${merk_device_wave_bc}
    COMMAND $<TARGET_FILE:llvm-as> ${CMAKE_CURRENT_SOURCE_DIR}/device/wave.ll
      -o ${merk_device_wave_bc}
    DEPENDS llvm-as ${CMAKE_CURRENT_SOURCE_DIR}/device/wave.ll
    COMMENT "Assembling the Merkurius device runtime's wave copies")
  add_custom_command(OUTPUT ${merk_device_lib}
    COMMAND ${CMAKE_COMMAND} -E remove -f ${merk_device_lib}
    COMMAND $<TARGET_FILE:llvm-ar> rcs ${merk_device_lib} ${merk_device_bc}
      ${merk_device_array_bc} ${merk_device_wave_bc}
    DEPENDS llvm-ar ${merk_device_bc} ${merk_device_array_bc}
      ${merk_device_wave_bc})
  # merk-process-start-amdgcn.o, the object that each image of GPU process
  # kinds starts with (device/process-start.cpp): not in the archive, so
  # that LTO exports what it defines. It is bitcode, named as an object so
  # that Clang gives it to the linker as it is.
  set(merk_process_start_bc
    ${LLVM_LIBRARY_OUTPUT_INTDIR}/merk-process-start-amdgcn.o)
  add_custom_command(OUTPUT ${merk_process_start_bc}
    COMMAND $<TARGET_FILE:clang> --target=amdgcn-amd-amdhsa -nogpulib -O2
      -flto -fvisibility=hidden -fno-exceptions -fno-rtti -std=c++17
      -I${LLVM_MAIN_SRC_DIR}/../libc
      -c ${CMAKE_CURRENT_SOURCE_DIR}/device/process-start.cpp
      -o ${merk_process_start_bc}
    DEPENDS clang ${CMAKE_CURRENT_SOURCE_DIR}/device/process-start.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/place.h
    COMMENT "Building the start of GPU process images for AMD GPUs")
  add_custom_target(merkdevice ALL
    DEPENDS ${merk_device_lib} ${merk_process_start_bc})
  set_target_properties(merkdevice PROPERTIES FOLDER "Merkurius/Runtime")
  # The device runtime includes libc's headers for AMD GPUs (time.h,
  # stdint.h), which the amdgcn-amd-amdhsa runtimes build installs where
  # Clang finds them. Without them it compiles against the host's headers,
  # and fails. The runtimes' targets are made after this directory, so test
  # the list of runtime targets rather than the target.
  if ("amdgcn-amd-amdhsa" IN_LIST LLVM_RUNTIME_TARGETS)
    add_dependencies(merkdevice runtimes-amdgcn-amd-amdhsa)
  endif()
  install(FILES ${merk_device_lib} ${merk_process_start_bc}
    DESTINATION lib${LLVM_LIBDIR_SUFFIX}
    COMPONENT merkrt)
endif()
