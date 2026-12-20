# copies any shared libraries produced next to sd-server into the llama.cpp bin dir
file(GLOB _libs "${SRC_DIR}/*.dll" "${SRC_DIR}/*.so" "${SRC_DIR}/*.so.*" "${SRC_DIR}/*.dylib")
foreach(_l IN LISTS _libs)
    file(COPY "${_l}" DESTINATION "${DST_DIR}")
endforeach()
