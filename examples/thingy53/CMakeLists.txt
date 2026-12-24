# Copyright (c) 2025-2026 Detect Labs
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(detect_edge_thingy53_starter)

set(RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime")

target_include_directories(app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${RUNTIME_DIR}
)

target_sources(app PRIVATE
    src/main.c
    ${RUNTIME_DIR}/model_infer.c
)
