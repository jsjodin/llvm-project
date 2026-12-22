# The standard library's modules, copied to lib/merkurius in the build
# directory, beside bin/merkc, where merkc looks for them, and installed
# there too.
file(GLOB library_sources CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/*.m)
set(library_dir ${CMAKE_BINARY_DIR}/lib/merkurius)
set(library_outputs)
foreach(source ${library_sources})
  get_filename_component(name ${source} NAME)
  add_custom_command(OUTPUT ${library_dir}/${name}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${source}
      ${library_dir}/${name}
    DEPENDS ${source}
    COMMENT "Copying the library module ${name}")
  list(APPEND library_outputs ${library_dir}/${name})
endforeach()
# The sound array stub, which merkc loads before array.m unless
# -fmmc-uniqueness is given.
set(sound_array ${library_dir}/sound/array.m)
add_custom_command(OUTPUT ${sound_array}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${library_dir}/sound
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/make-sound-array.py
    ${CMAKE_CURRENT_SOURCE_DIR}/array.m ${sound_array}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/array.m
    ${CMAKE_CURRENT_SOURCE_DIR}/make-sound-array.py
  COMMENT "Making the sound array stub")
list(APPEND library_outputs ${sound_array})
add_custom_target(merkurius-library ALL DEPENDS ${library_outputs})
set_target_properties(merkurius-library PROPERTIES FOLDER "Merkurius")
install(FILES ${library_sources} DESTINATION lib/merkurius
  COMPONENT merkc)
install(FILES ${sound_array} DESTINATION lib/merkurius/sound
  COMPONENT merkc)

# libmerkstd: the modules that have an implementation so far, compiled by
# merkc for the host, as the driver links them into every program. Their
# foreign_procs are compiled by clang, so it is built first when it is part
# of the build.
set(compiled_modules io float float32 float16 bfloat16 math math_float32 time
  math_float16 math_bfloat16 require pair maybe bool list solutions
  process string char array open univ exception)
# Open types are for the host only (design document, "Open terms as built"), and
# their module needs the flag. Temporary (docs/INPROGRESS.md, Exceptions, step
# 3): exceptions are for the host until the device runtime has a try's
# entries.
set(host_only_modules open univ exception)
set(compiled_objects)
foreach(module ${compiled_modules})
  set(object ${CMAKE_CURRENT_BINARY_DIR}/${module}.o)
  set(depends merkc ${library_outputs})
  if(TARGET clang)
    list(APPEND depends clang)
  endif()
  # array's procedures are numbered by the sound stub's modes, which
  # programs see.
  set(source ${library_dir}/${module}.m)
  if(module STREQUAL "array")
    set(source ${sound_array})
  endif()
  set(flags)
  if(module STREQUAL "open")
    set(flags -fopen-types)
  endif()
  add_custom_command(OUTPUT ${object}
    COMMAND merkc -c -O2 -fstub-unimplemented -fno-throw-summaries
      -throw-summary ${library_dir}/${module}.merkthrow ${flags} ${source}
      -o ${object}
    BYPRODUCTS ${library_dir}/${module}.merkthrow
    DEPENDS ${depends}
    COMMENT "Compiling the library module ${module}.m")
  list(APPEND compiled_objects ${object})
  list(APPEND throw_summaries ${library_dir}/${module}.merkthrow)
endforeach()
set_source_files_properties(${compiled_objects} PROPERTIES
  EXTERNAL_OBJECT TRUE GENERATED TRUE)
# Which library procedures may throw, which programs' compiles read
# (-throw-summary-dir), beside the modules.
install(FILES ${throw_summaries} DESTINATION lib/merkurius COMPONENT merkc)

# The same modules in the merk dialect, compiled as for an OpenMP device, as
# MLIR bytecode in lib/merkurius/device: a device's compile copies the
# procedures its target regions reach from them (design document, Library
# code on the device). Their foreign code is still C text, which each
# target's compile gives to clang. Only AMD GPUs are offloaded to so far.
if("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
  set(device_dir ${library_dir}/device)
  set(device_outputs)
  set(device_modules ${compiled_modules})
  list(REMOVE_ITEM device_modules ${host_only_modules})
  foreach(module ${device_modules})
    set(output ${device_dir}/${module}.merkbc)
    set(source ${library_dir}/${module}.m)
    if(module STREQUAL "array")
      set(source ${sound_array})
    endif()
    # A module's compile copies what its code reaches from the bytecode of
    # the modules it imports, so theirs are written first; one not yet
    # written would be left out, and one being written would be read half.
    # The imports are read from the module's source here, whose changes
    # configure again; array's stub imports what array.m does.
    set(module_source ${CMAKE_CURRENT_SOURCE_DIR}/${module}.m)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      ${module_source})
    file(READ ${module_source} text)
    string(REGEX MATCHALL ":-[ \t\n]*(import|use)_module[^.]*" imports
      "${text}")
    set(imported_outputs)
    foreach(declaration ${imports})
      string(REGEX REPLACE ":-[ \t\n]*(import|use)_module" "" declaration
        "${declaration}")
      string(REGEX MATCHALL "[a-z_]+" names "${declaration}")
      foreach(name ${names})
        if(NOT name STREQUAL module AND name IN_LIST device_modules)
          list(APPEND imported_outputs ${device_dir}/${name}.merkbc)
        endif()
      endforeach()
    endforeach()
    add_custom_command(OUTPUT ${output}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${device_dir}
      COMMAND merkc -fc1 -fopenmp -fopenmp-is-target-device
        -triple amdgcn-amd-amdhsa -fstub-unimplemented -emit-merk-bc
        ${source} -o ${output}
      DEPENDS merkc ${library_outputs} ${imported_outputs}
      COMMENT "Compiling the library module ${module}.m for a device")
    list(APPEND device_outputs ${output})
  endforeach()
  add_custom_target(merkurius-device-library ALL DEPENDS ${device_outputs})
  set_target_properties(merkurius-device-library PROPERTIES
    FOLDER "Merkurius/Library")
  install(FILES ${device_outputs} DESTINATION lib/merkurius/device
    COMPONENT merkc)
endif()
add_library(merkstd STATIC ${compiled_objects})
set_target_properties(merkstd PROPERTIES
  LINKER_LANGUAGE C
  ARCHIVE_OUTPUT_DIRECTORY ${LLVM_LIBRARY_OUTPUT_INTDIR}
  FOLDER "Merkurius/Library")
install(TARGETS merkstd
  ARCHIVE DESTINATION lib${LLVM_LIBDIR_SUFFIX}
  COMPONENT merkc)
