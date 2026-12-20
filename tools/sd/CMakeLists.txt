# Builds the unslothai stable-diffusion.cpp fork as a separate `sd-server`
# executable that llama-server spawns on demand (image / video generation). It is
# built with ExternalProject because it ships its own patched ggml, which cannot
# be linked into llama.cpp (duplicate ggml symbols).

include(ExternalProject)

# ---- backend selection ------------------------------------------------------
if (NOT LLAMA_SD_BACKEND)
    if (GGML_CUDA)
        set(_sd_backend_default CUDA)
    elseif (GGML_HIP)
        set(_sd_backend_default HIPBLAS)
    elseif (GGML_VULKAN)
        set(_sd_backend_default VULKAN)
    elseif (GGML_METAL)
        set(_sd_backend_default METAL)
    else()
        set(_sd_backend_default CPU)
    endif()
    set(LLAMA_SD_BACKEND "${_sd_backend_default}" CACHE STRING "stable-diffusion.cpp backend (CPU|CUDA|VULKAN|HIPBLAS|METAL)" FORCE)
endif()
string(TOUPPER "${LLAMA_SD_BACKEND}" _sd_backend)
set_property(CACHE LLAMA_SD_BACKEND PROPERTY STRINGS CPU CUDA VULKAN HIPBLAS METAL)

set(_sd_backend_args "")
if (NOT _sd_backend STREQUAL "CPU")
    list(APPEND _sd_backend_args -DSD_${_sd_backend}=ON)
endif()
if (_sd_backend STREQUAL "CUDA" AND CMAKE_CUDA_ARCHITECTURES)
    # a list such as "75-real;86-real" travels through CMAKE_ARGS with LIST_SEPARATOR
    string(REPLACE ";" "|" _sd_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
    list(APPEND _sd_backend_args "-DCMAKE_CUDA_ARCHITECTURES=${_sd_cuda_archs}")
endif()
if (_sd_backend STREQUAL "HIPBLAS" AND AMDGPU_TARGETS)
    string(REPLACE ";" "|" _sd_amdgpu_targets "${AMDGPU_TARGETS}")
    list(APPEND _sd_backend_args "-DAMDGPU_TARGETS=${_sd_amdgpu_targets}")
endif()

# stable-diffusion.cpp translation units are memory hungry; keep the nested
# build modest to avoid OOM on small machines.
set(LLAMA_SD_JOBS 2 CACHE STRING "llama: parallel jobs for each nested stable-diffusion.cpp build")

# ---- output location -------------------------------------------------------
if (CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(_sd_out_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
else()
    set(_sd_out_dir "${CMAKE_BINARY_DIR}/bin")
endif()

# ---- forwarded toolchain ---------------------------------------------------
set(_sd_common_args
    -DSD_BUILD_EXAMPLES=ON
    -DSD_BUILD_SHARED_LIBS=OFF
    -DSD_SERVER_BUILD_FRONTEND=OFF   # do not require pnpm/node (no embedded web UI)
    -DSD_WEBP=ON    # animated webp output for /v1/videos
    -DSD_WEBM=ON    # webm output for /v1/videos (sd-server has no mp4 encoder)
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
)
if (CMAKE_C_COMPILER)
    list(APPEND _sd_common_args -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
endif()
if (CMAKE_CXX_COMPILER)
    list(APPEND _sd_common_args -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER})
endif()
if (CMAKE_CUDA_COMPILER AND _sd_backend STREQUAL "CUDA")
    list(APPEND _sd_common_args -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER})
endif()
if (CMAKE_TOOLCHAIN_FILE)
    list(APPEND _sd_common_args -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE})
endif()
if (CMAKE_OSX_ARCHITECTURES)
    string(REPLACE ";" "|" _sd_osx_archs "${CMAKE_OSX_ARCHITECTURES}")
    list(APPEND _sd_common_args "-DCMAKE_OSX_ARCHITECTURES=${_sd_osx_archs}")
endif()
# without this the nested ggml defaults to -march=native and, for CUDA, the arch of the build machine's GPU
if (DEFINED GGML_NATIVE)
    list(APPEND _sd_common_args -DGGML_NATIVE=${GGML_NATIVE})
endif()
if (CMAKE_MSVC_RUNTIME_LIBRARY)
    list(APPEND _sd_common_args "-DCMAKE_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY}")
endif()

# multi-config generators (Visual Studio, Xcode, Ninja Multi-Config) put the
# executable in <bindir>/bin/<Config>/; single-config in <bindir>/bin/.
get_property(_sd_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(_sd_exe_suffix "${CMAKE_EXECUTABLE_SUFFIX}")

set(_sd_src "${CMAKE_CURRENT_SOURCE_DIR}/stable-diffusion.cpp")
if (NOT EXISTS "${_sd_src}/CMakeLists.txt")
    message(FATAL_ERROR "LLAMA_SD: submodule missing. Run: git submodule update --init --recursive tools/sd/stable-diffusion.cpp")
endif()
set(_sd_bin "${CMAKE_CURRENT_BINARY_DIR}/sd")

if (_sd_multi)
    set(_sd_build_cfg "$<CONFIG>")
    set(_sd_exe_dir "${_sd_bin}/bin/$<CONFIG>")
else()
    set(_sd_build_cfg "${CMAKE_BUILD_TYPE}")
    set(_sd_exe_dir "${_sd_bin}/bin")
endif()

ExternalProject_Add(sd-server
    SOURCE_DIR       "${_sd_src}"
    BINARY_DIR       "${_sd_bin}"
    CMAKE_GENERATOR  "${CMAKE_GENERATOR}"
    CMAKE_GENERATOR_PLATFORM "${CMAKE_GENERATOR_PLATFORM}"
    CMAKE_GENERATOR_TOOLSET  "${CMAKE_GENERATOR_TOOLSET}"
    LIST_SEPARATOR   |
    CMAKE_ARGS       ${_sd_common_args} ${_sd_backend_args}
    BUILD_COMMAND    ${CMAKE_COMMAND} --build <BINARY_DIR> --config ${_sd_build_cfg} --target sd-server --parallel ${LLAMA_SD_JOBS}
    INSTALL_COMMAND  ""
    BUILD_ALWAYS     OFF
    USES_TERMINAL_CONFIGURE ON
    USES_TERMINAL_BUILD     ON
    BUILD_BYPRODUCTS "${_sd_exe_dir}/sd-server${_sd_exe_suffix}"
)

# copy the executable (+ any DLLs next to it) into llama.cpp's bin dir
ExternalProject_Add_Step(sd-server deploy
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_sd_out_dir}"
    COMMAND ${CMAKE_COMMAND} -E copy "${_sd_exe_dir}/sd-server${_sd_exe_suffix}" "${_sd_out_dir}/sd-server${_sd_exe_suffix}"
    COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=${_sd_exe_dir} -DDST_DIR=${_sd_out_dir}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/copy_dlls.cmake"
    DEPENDEES build
    ALWAYS ON
    COMMENT "Deploying sd-server"
)

message(STATUS "stable-diffusion.cpp: unslothai fork (backend ${_sd_backend})")

if (LLAMA_TOOLS_INSTALL)
    install(PROGRAMS "${_sd_out_dir}/sd-server${_sd_exe_suffix}" TYPE BIN OPTIONAL)
endif()
