#
# Copyright 2020-2026 NXP
#
# SPDX-License-Identifier: Apache-2.0
#

cmake_minimum_required(VERSION 3.16)

project(tflite_ethosu_delegate)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_MODULE_PATH
  "${CMAKE_CURRENT_LIST_DIR}/cmake/modules"
  ${CMAKE_MODULE_PATH}
)
option(BUILD_FOR_LITERT "Configure ethos-u delegate build for LiteRT" OFF)

if(${BUILD_FOR_LITERT})
  set(LITERT_GIT_REPOSITORY "https://github.com/nxp-imx/litert-imx" CACHE STRING "")
  set(LITERT_GIT_TAG "lf-6.18.20_2.0.0" CACHE STRING "")
  set(ETHOSU_DELEGATE_TARGET "litert_ethosu_delegate")
  list(APPEND ETHOSU_DELEGATE_OPTIONS "-DBUILD_FOR_LITERT")
  find_package(LiteRT REQUIRED)
else()
  set(TFLITE_GIT_REPOSITORY "https://github.com/nxp-imx/tensorflow-imx" CACHE STRING "")
  set(TFLITE_GIT_TAG "lf-6.18.20_2.0.0" CACHE STRING "")
  set(ETHOSU_DELEGATE_TARGET "ethosu_delegate")
  find_package(tensorflow REQUIRED)
endif()

list(APPEND ETHOSU_DELEGATES_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/ethosu_drv.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/ethosu_delegate.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/simple_delegate.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/external_delegate_adaptor.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/ethosu_delegate_utils.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/ethosu_supported_ops.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/ethosu_regor_converter.cc
)

find_package (Python COMPONENTS Interpreter Development)
get_filename_component(PYTHON_LIB_NAME ${Python_LIBRARIES} NAME)
include_directories(${Python_INCLUDE_DIRS})
list(APPEND ETHOSU_DELEGATE_DEPENDENCIES ${Python_LIBRARIES})
list(APPEND ETHOSU_DELEGATE_OPTIONS "-DPYTHON_LIB=${PYTHON_LIB_NAME}")
list(APPEND ETHOSU_DELEGATE_DEPENDENCIES regor)

add_library(${ETHOSU_DELEGATE_TARGET} SHARED ${ETHOSU_DELEGATES_SRCS})
target_include_directories(${ETHOSU_DELEGATE_TARGET}
    PUBLIC
    $<TARGET_PROPERTY:TensorFlow::tensorflow-lite,INCLUDE_DIRECTORIES>
)
target_link_libraries(${ETHOSU_DELEGATE_TARGET} ${ETHOSU_DELEGATE_DEPENDENCIES})
target_compile_options(${ETHOSU_DELEGATE_TARGET} PUBLIC ${ETHOSU_DELEGATE_OPTIONS})
