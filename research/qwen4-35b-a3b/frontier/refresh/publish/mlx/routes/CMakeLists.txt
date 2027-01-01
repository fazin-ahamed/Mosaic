cmake_minimum_required(VERSION 3.27)
project(mosaic_route LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
    OUTPUT_VARIABLE MLX_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(MLX CONFIG REQUIRED)
find_package(nanobind CONFIG REQUIRED)
nanobind_add_module(mosaic_route NB_STATIC FREE_THREADED NB_DOMAIN mlx route.cpp ../fill.c)
target_link_libraries(mosaic_route PRIVATE mlx)
