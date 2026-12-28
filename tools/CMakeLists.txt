# Command-line tools (-DJEPA_BUILD_TOOLS=ON, the default at top level).
# Binaries land in the root of the build tree (build/jepa-embed), which is where the docs, the
# Dockerfiles and the scripts look for them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

set(JEPA_TOOLS jepa-embed jepa-classify jepa-quantize jepa-bench jepa-info jepa-worldmodel jepa-plan jepa-server)
foreach(tool ${JEPA_TOOLS})
  set(_tool_src ${tool}.cpp)
  # --video: ffmpeg is a *run-time* dependency of these two tools, never a build-time one, so
  # the decoder is plain C++ compiled into them and a checkout without ffmpeg still builds
  # (and still runs, minus that one flag).
  if(tool STREQUAL "jepa-embed" OR tool STREQUAL "jepa-classify")
    list(APPEND _tool_src video-decode.cpp)
  endif()
  add_executable(${tool} ${_tool_src})
  if(tool STREQUAL "jepa-info")
    target_link_libraries(${tool} PRIVATE jepa_internal)   # prints every hyperparameter, not only the public ones
  else()
    target_link_libraries(${tool} PRIVATE jepa)
  endif()
  target_include_directories(${tool} PRIVATE ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/src)
  target_compile_options(${tool} PRIVATE ${JEPA_WARN_FLAGS})
  # cpp-httplib runs the accept loop on its own threads and wants an explicit pthreads link on
  # the toolchains that do not imply one; the server also needs ws2_32 on Windows.
  if(tool STREQUAL "jepa-server")
    target_include_directories(${tool} PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
    find_package(Threads REQUIRED)
    target_link_libraries(${tool} PRIVATE Threads::Threads)
    if(WIN32)
      target_link_libraries(${tool} PRIVATE ws2_32)
    endif()
  endif()
endforeach()

# An installed tool finds the shared libraries next to it whatever the prefix is.
if(APPLE)
  set_target_properties(${JEPA_TOOLS} PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
  set_target_properties(${JEPA_TOOLS} PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()
install(TARGETS ${JEPA_TOOLS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
