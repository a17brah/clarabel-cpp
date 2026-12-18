cmake_minimum_required(VERSION 3.28)
project(clarabel_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CLARABEL_BUILD_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})
option(CLARABEL_BUILD_BENCHMARKS "Build the benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(CLARABEL_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})

add_library(clarabel_internal_warnings INTERFACE)
if(MSVC)
    target_compile_options(clarabel_internal_warnings INTERFACE
        /W4 /WX /permissive- /EHsc /utf-8 /wd4324
    )
else()
    target_compile_options(clarabel_internal_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Werror
    )
endif()

find_package(Threads REQUIRED)

add_library(clarabel STATIC
    src/algebra/csc.cpp
    src/algebra/dense.cpp
    src/algebra/kernels.cpp
    src/qdldl/amd.cpp
    src/qdldl/qdldl.cpp
    src/core/cones_unity.cpp
    src/kkt/direct_ldl.cpp
    src/solver/equilibration.cpp
    src/solver/presolve.cpp
    src/solver/problem_data.cpp
    src/solver/variables.cpp
    src/solver/residuals.cpp
    src/solver/kkt_system.cpp
    src/solver/info.cpp
    src/solver/default_solver.cpp
)
add_library(clarabel::clarabel ALIAS clarabel)

set_target_properties(clarabel PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    EXPORT_NAME clarabel
)

target_include_directories(clarabel
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_compile_definitions(clarabel
    PUBLIC
        $<$<AND:$<PLATFORM_ID:Windows>,$<CXX_COMPILER_ID:Clang>>:_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH>
    PRIVATE
        $<$<PLATFORM_ID:Linux>:_GNU_SOURCE>
        CLARABEL_VERSION="${PROJECT_VERSION}"
)
if(NOT MSVC)
    # Match Clang/Rust/IEEE-754 rounding on ill-conditioned conic scaling (GCC defaults to fast).
    target_compile_options(clarabel PRIVATE -ffp-contract=off)
endif()
target_link_libraries(clarabel PUBLIC Threads::Threads)
target_link_libraries(clarabel PRIVATE $<BUILD_INTERFACE:clarabel_internal_warnings>)
target_compile_features(clarabel PUBLIC cxx_std_23)

install(TARGETS clarabel EXPORT clarabelTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/clarabel DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT clarabelTargets
    FILE clarabelTargets.cmake
    NAMESPACE clarabel::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/clarabel
)

configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/clarabelConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/clarabelConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/clarabel
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/clarabelConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/clarabelConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/clarabelConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/clarabel
)

if(CLARABEL_BUILD_TESTS)
    enable_testing()
    add_executable(clarabel_tests
        tests/test_main.cpp
        tests/test_csc.cpp
        tests/test_qdldl.cpp
        tests/test_cones.cpp
        tests/test_solver_lp.cpp
        tests/test_solver_qp.cpp
        tests/test_solver_conic.cpp
        tests/test_solver_sdp.cpp
        tests/test_solver_misc.cpp
        tests/test_parallel.cpp
    )
    target_include_directories(clarabel_tests PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
    )
    target_include_directories(clarabel_tests SYSTEM PRIVATE
        ${PROJECT_SOURCE_DIR}/third_party/doctest
    )
    target_link_libraries(clarabel_tests PRIVATE clarabel)
    target_link_libraries(clarabel_tests PRIVATE clarabel_internal_warnings)
    if(MSVC)
        target_compile_options(clarabel_tests PRIVATE /wd5285 /external:anglebrackets /external:W0)
    endif()
    add_test(NAME clarabel_tests COMMAND clarabel_tests)
endif()

if(CLARABEL_BUILD_BENCHMARKS)
    add_executable(clarabel_bench
        bench/bench_solver.cpp
        bench/bench_linalg.cpp
    )
    target_include_directories(clarabel_bench PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
    )
    target_include_directories(clarabel_bench SYSTEM PRIVATE
        ${PROJECT_SOURCE_DIR}/third_party/nanobench
    )
    target_link_libraries(clarabel_bench PRIVATE clarabel)
    target_link_libraries(clarabel_bench PRIVATE clarabel_internal_warnings)
    if(MSVC)
        target_compile_options(clarabel_bench PRIVATE /wd5285 /external:anglebrackets /external:W0)
    endif()
endif()

if(CLARABEL_BUILD_EXAMPLES)
    add_executable(clarabel_example examples/example_conic.cpp)
    target_link_libraries(clarabel_example PRIVATE clarabel)
    target_link_libraries(clarabel_example PRIVATE clarabel_internal_warnings)
endif()
