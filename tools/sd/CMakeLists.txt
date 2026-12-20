# Builds stable-diffusion.cpp variants as separate `sd-server` executables that
# llama-server spawns on demand (image / video generation). They are built with
# ExternalProject because each variant ships its own patched ggml, which cannot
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
    list(APPEND _sd_backend_args "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
endif()
if (_sd_backend STREQUAL "HIPBLAS" AND AMDGPU_TARGETS)
    list(APPEND _sd_backend_args "-DAMDGPU_TARGETS=${AMDGPU_TARGETS}")
endif()

# stable-diffusion.cpp translation units are memory hungry; keep the nested
# builds modest (and serial between variants) to avoid OOM on small machines.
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
    list(APPEND _sd_common_args "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}")
endif()
if (CMAKE_MSVC_RUNTIME_LIBRARY)
    list(APPEND _sd_common_args "-DCMAKE_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY}")
endif()

# multi-config generators (Visual Studio, Xcode, Ninja Multi-Config) put the
# executable in <bindir>/bin/<Config>/; single-config in <bindir>/bin/.
get_property(_sd_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(_sd_exe_suffix "${CMAKE_EXECUTABLE_SUFFIX}")

function(llama_sd_add_variant variant)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/stable-diffusion.cpp-${variant}")
    if (NOT EXISTS "${src}/CMakeLists.txt")
        message(FATAL_ERROR "LLAMA_SD_${variant}: submodule missing. Run: git submodule update --init --recursive tools/sd/stable-diffusion.cpp-${variant}")
    endif()
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/${variant}")
    set(target "sd-server-${variant}")

    set(config_args "")
    if (_sd_multi)
        set(build_cfg "$<CONFIG>")
        set(exe_dir "${bin}/bin/$<CONFIG>")
    else()
        set(build_cfg "${CMAKE_BUILD_TYPE}")
        set(exe_dir "${bin}/bin")
    endif()

    ExternalProject_Add(${target}
        SOURCE_DIR       "${src}"
        BINARY_DIR       "${bin}"
        CMAKE_GENERATOR  "${CMAKE_GENERATOR}"
        CMAKE_GENERATOR_PLATFORM "${CMAKE_GENERATOR_PLATFORM}"
        CMAKE_GENERATOR_TOOLSET  "${CMAKE_GENERATOR_TOOLSET}"
        CMAKE_ARGS       ${_sd_common_args} ${_sd_backend_args}
        BUILD_COMMAND    ${CMAKE_COMMAND} --build <BINARY_DIR> --config ${build_cfg} --target sd-server --parallel ${LLAMA_SD_JOBS}
        INSTALL_COMMAND  ""
        BUILD_ALWAYS     OFF
        USES_TERMINAL_CONFIGURE ON
        USES_TERMINAL_BUILD     ON
        BUILD_BYPRODUCTS "${exe_dir}/sd-server${_sd_exe_suffix}"
    )

    # copy the executable (+ any DLLs next to it) into llama.cpp's bin dir
    ExternalProject_Add_Step(${target} deploy
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_sd_out_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy "${exe_dir}/sd-server${_sd_exe_suffix}" "${_sd_out_dir}/sd-server-${variant}${_sd_exe_suffix}"
        COMMAND ${CMAKE_COMMAND}
                -DSRC_DIR=${exe_dir} -DDST_DIR=${_sd_out_dir}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/copy_dlls.cmake"
        DEPENDEES build
        ALWAYS ON
        COMMENT "Deploying sd-server-${variant}"
    )
endfunction()

set(_sd_variants "")
if (LLAMA_SD_UNSLOTH)
    llama_sd_add_variant(unsloth)
    list(APPEND _sd_variants unsloth)
endif()
if (LLAMA_SD_LEEJET)
    llama_sd_add_variant(leejet)
    list(APPEND _sd_variants leejet)
endif()

# plain `sd-server`: unsloth if enabled (preferred), otherwise leejet
if (LLAMA_SD_UNSLOTH)
    set(_sd_default unsloth)
else()
    set(_sd_default leejet)
endif()
add_custom_target(sd-server-default ALL
    COMMAND ${CMAKE_COMMAND} -E copy
        "${_sd_out_dir}/sd-server-${_sd_default}${_sd_exe_suffix}"
        "${_sd_out_dir}/sd-server${_sd_exe_suffix}"
    DEPENDS sd-server-${_sd_default}
    COMMENT "sd-server -> ${_sd_default} variant"
)
foreach(v IN LISTS _sd_variants)
    add_dependencies(sd-server-default sd-server-${v})
endforeach()
if (LLAMA_SD_UNSLOTH AND LLAMA_SD_LEEJET)
    add_dependencies(sd-server-leejet sd-server-unsloth)  # serialize the two nested builds
endif()

if (NOT LLAMA_SD_UNSLOTH AND NOT LLAMA_SD_LEEJET)
    message(FATAL_ERROR "tools/sd included but no variant enabled")
endif()
message(STATUS "stable-diffusion.cpp variants: ${_sd_variants} (backend ${_sd_backend}, default sd-server = ${_sd_default})")

if (LLAMA_TOOLS_INSTALL)
    foreach(v IN LISTS _sd_variants)
        install(PROGRAMS "${_sd_out_dir}/sd-server-${v}${_sd_exe_suffix}" TYPE BIN OPTIONAL)
    endforeach()
    install(PROGRAMS "${_sd_out_dir}/sd-server${_sd_exe_suffix}" TYPE BIN OPTIONAL)
endif()
