cmake_minimum_required(VERSION 3.10)
project(YoloxDeepSortAscend)

# 设置 C++14 标准来支持 std::make_unique
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# --- 1. 找到 OpenCV ---
find_package(OpenCV REQUIRED)

# --- 2. 找到 昇腾 ACL 库 (使用硬编码路径) ---
set(ASCEND_TOOLKIT_PATH /usr/local/Ascend/ascend-toolkit/latest)
set(ASCEND_INCLUDE_DIR ${ASCEND_TOOLKIT_PATH}/runtime/include)
set(ASCEND_LIB_DIR ${ASCEND_TOOLKIT_PATH}/runtime/lib64/stub)

message(STATUS "Using Ascend Path: ${ASCEND_TOOLKIT_PATH}")

# 查找 ACL 库
find_library(ACL_LIB ascendcl PATHS ${ASCEND_LIB_DIR} NO_DEFAULT_PATH)

if(NOT ACL_LIB)
    message(FATAL_ERROR "Ascend ACL library (ascendcl) not found at ${ASCEND_LIB_DIR}")
endif()

message(STATUS "Found Ascend ACL library: ${ACL_LIB}")

# --- 3. 添加 Include 目录 ---
include_directories(
    ${PROJECT_SOURCE_DIR}/includes
    ${OpenCV_INCLUDE_DIRS}
    ${ASCEND_INCLUDE_DIR}  # 添加 ACL 头文件
)

# --- 4. 添加可执行文件 ---
add_executable(run_test
    src/main.cpp
    src/detector/yolox_detector.cpp
    src/utils/ascend_runner.cpp
)

# --- 5. 链接所有库 ---
target_link_libraries(run_test
    PRIVATE
    ${OpenCV_LIBS}
    ${ACL_LIB} # 链接 libascendcl.so
)

# 设置输出目录
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/run)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${EXECUTABLE_OUTPUT_PATH})