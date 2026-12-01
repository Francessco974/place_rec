cmake_minimum_required(VERSION 3.16)
project(place_rec LANGUAGES CXX)

execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE PLACE_REC_GIT_HASH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
execute_process(
  COMMAND git diff --quiet
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  RESULT_VARIABLE PLACE_REC_GIT_DIRTY
  ERROR_QUIET)
if(NOT PLACE_REC_GIT_HASH)
  set(PLACE_REC_GIT_HASH "unknown")
elseif(PLACE_REC_GIT_DIRTY)
  set(PLACE_REC_GIT_HASH "${PLACE_REC_GIT_HASH}-dirty")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# ROS-free core library: only OpenCV + Eigen.
add_library(place_rec
  src/binary_descriptor.cpp
  src/vocabulary_tree.cpp
  src/bow_recognizer.cpp
  src/tiny_image_recognizer.cpp
  src/temporal_filter.cpp
  src/feature_extractor.cpp
  src/geometric_verifier.cpp
  src/tum_sequence.cpp
  src/bow_vector.cpp
  src/inverted_index.cpp
  src/recognizer_factory.cpp
  src/euroc_sequence.cpp
  src/matcher.cpp
  src/pnp.cpp
  src/keyframe_store.cpp
  src/geometric_verification.cpp)
target_include_directories(place_rec PUBLIC include)
target_link_libraries(place_rec PUBLIC ${OpenCV_LIBS} Eigen3::Eigen)
target_compile_options(place_rec PRIVATE -Wall -Wextra)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  target_compile_options(place_rec PRIVATE -mpopcnt)  # 1 instruction per 64-bit Hamming word
endif()  # aarch64 (Orin): popcount maps to NEON CNT without extra flags

add_executable(train_vocab apps/train_vocab.cpp)
target_link_libraries(train_vocab PRIVATE place_rec)
target_compile_definitions(train_vocab PRIVATE PLACE_REC_GIT_HASH="${PLACE_REC_GIT_HASH}")
add_executable(run_eval apps/run_eval.cpp)
target_link_libraries(run_eval PRIVATE place_rec)
target_compile_definitions(run_eval PRIVATE
  PLACE_REC_GIT_HASH="${PLACE_REC_GIT_HASH}"
  PLACE_REC_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

enable_testing()
find_package(GTest REQUIRED)
add_executable(unit_tests tests/test_bow.cpp tests/test_verifier.cpp tests/test_vocabulary_tree.cpp tests/test_inverted_index.cpp tests/test_recognizer_factory.cpp tests/test_euroc.cpp
  tests/test_matcher.cpp
  tests/test_match_filters.cpp
  tests/test_pnp.cpp
  tests/test_types.cpp
  tests/test_feature_extractor.cpp
  tests/test_tum_sequence.cpp
  tests/test_keyframe_store.cpp
  tests/test_geometric_verification.cpp)
target_link_libraries(unit_tests PRIVATE place_rec GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(unit_tests)