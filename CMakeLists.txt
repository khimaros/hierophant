cmake_minimum_required(VERSION 3.21)
project(hierophant C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# keep binaries relocatable and free of local build paths in rpath and debug/assert strings.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_MACOSX_RPATH ON)
if(APPLE)
    # CMAKE_BUILD_RPATH_USE_ORIGIN is elf-only; use install rpath and strip N_OSO debug paths at link time.
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    set(CMAKE_INSTALL_RPATH "@loader_path")
    add_link_options("LINKER:-S")
else()
    set(CMAKE_BUILD_RPATH "$ORIGIN")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(
        "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=/src"
        "-ffile-prefix-map=${CMAKE_BINARY_DIR}=/build")
endif()

# the llama.cpp build every adapter is validated against. override the source
# with -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=<checkout> to reuse a local tree.
set(LLAMA_CPP_REPO   "https://github.com/ggml-org/llama.cpp")
set(LLAMA_CPP_COMMIT "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e")

set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
# https for -hf downloads, from the boringssl version llama.cpp pins rather than
# whatever openssl the host has
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_BORINGSSL ON CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(llama_cpp GIT_REPOSITORY ${LLAMA_CPP_REPO} GIT_TAG ${LLAMA_CPP_COMMIT})
FetchContent_MakeAvailable(llama_cpp)

execute_process(
    COMMAND git -C ${llama_cpp_SOURCE_DIR} rev-parse HEAD
    OUTPUT_VARIABLE LLAMA_CPP_BUILT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT LLAMA_CPP_BUILT_COMMIT STREQUAL LLAMA_CPP_COMMIT)
    message(WARNING "llama.cpp source is at '${LLAMA_CPP_BUILT_COMMIT}', pinned commit is ${LLAMA_CPP_COMMIT}")
endif()

add_executable(hierophant-core
    src/main.cpp
    src/hf_cache.cpp
    src/model_file.cpp
    src/sites.cpp
    src/directions.cpp
    src/capture.cpp
    src/kl.cpp
    src/project.cpp
    src/adapter.cpp)
target_link_libraries(hierophant-core PRIVATE llama llama-common ggml)
target_compile_definitions(hierophant-core PRIVATE LLAMA_CPP_COMMIT="${LLAMA_CPP_BUILT_COMMIT}")
