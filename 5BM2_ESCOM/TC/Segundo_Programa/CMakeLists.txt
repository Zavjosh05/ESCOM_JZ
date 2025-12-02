cmake_minimum_required(VERSION 3.10)

project(Segundo_Programa)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Encontrar OpenCV
find_package(OpenCV REQUIRED)

# Ejecutable
add_executable(Segundo_Programa main.cpp
)

# Enlazar OpenCV
target_link_libraries(Segundo_Programa ${OpenCV_LIBS})
