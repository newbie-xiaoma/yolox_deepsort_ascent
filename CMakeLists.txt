cmake_minimum_required(VERSION 3.16)
project(YoloxDeepSortAscend)

# *** 修正点: 设置 C++17 标准 ***
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# --- 1. 查找依赖包 ---
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# --- 2. 查找昇腾 ACL 库 ---
set(ASCEND_TOOLKIT_PATH /usr/local/Ascend/ascend-toolkit/latest)
set(ASCEND_INCLUDE_DIR ${ASCEND_TOOLKIT_PATH}/runtime/include)
set(ASCEND_LIB_DIR ${ASCEND_TOOLKIT_PATH}/runtime/lib64/stub)
message(STATUS "Using Ascend Path: ${ASCEND_TOOLKIT_PATH}")
find_library(ACL_LIB ascendcl PATHS ${ASCEND_LIB_DIR} NO_DEFAULT_PATH)
if(NOT ACL_LIB)
    message(FATAL_ERROR "Ascend ACL library (ascendcl) not found at ${ASCEND_LIB_DIR}")
endif()
message(STATUS "Found Ascend ACL library: ${ACL_LIB}")

# --- 3. 定义源文件列表 ---
file(GLOB DETECTOR_SOURCES src/detector/*.cpp)
file(GLOB TRACKER_SOURCES src/tracker/*.cpp)
file(GLOB UTILS_SOURCES src/utils/*.cpp)

# --- 4. 定义包含目录 ---
set(PROJECT_INCLUDES ${PROJECT_SOURCE_DIR}/includes)

# --- 5. 添加可执行文件 ---
add_executable(run_test
    src/test_val.cpp
    #src/main.cpp
    ${DETECTOR_SOURCES}
    ${TRACKER_SOURCES}
    ${UTILS_SOURCES}
)

# --- 6. 设置目标包含目录 ---
target_include_directories(run_test PRIVATE
    ${PROJECT_INCLUDES}
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    ${ASCEND_INCLUDE_DIR}
)

# --- 7. 链接依赖库 ---
target_link_libraries(run_test PRIVATE
    ${OpenCV_LIBS}
    ${ACL_LIB}
    Eigen3::Eigen
    stdc++fs
)

# --- 8. 设置可执行文件输出目录 ---
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/run)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${EXECUTABLE_OUTPUT_PATH})

