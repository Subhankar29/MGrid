cmake_minimum_required(VERSION 3.26)
project(MGrid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

set(MGRID_CORE_SOURCES
    MetricStructs/MetricObject.h
    Query/ThreadPool.h
    Query/Query.h
    Query/QueryParameter.h
    Query/MGridQuery.h
    Query/MGridQuery.cpp
    MGrid/Pivot/PivotIncrementalSelection.cpp
    MGrid/Pivot/PivotIncrementalSelection.h
    MGrid/Cluster/Cluster.cpp
    MGrid/Cluster/Cluster.h
    MGrid/Pivot/Pivot.cpp
    MGrid/Pivot/Pivot.h
    MGrid/MGrid/MGrid.cpp
    MGrid/MGrid/MGrid.h
    GenerateData/DataSetGenerator.cpp
    GenerateData/DataSetGenerator.h
)

add_executable(MGrid main.cpp ${MGRID_CORE_SOURCES})
target_link_libraries(MGrid PRIVATE Threads::Threads)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/MGridTests.cpp")
    enable_testing()
    add_executable(MGridTests Tests/MGridTests.cpp ${MGRID_CORE_SOURCES})
    target_link_libraries(MGridTests PRIVATE Threads::Threads)
    add_test(NAME MGridTests COMMAND MGridTests)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Benchmarks/MGridBench.cpp")
    add_executable(MGridBench Benchmarks/MGridBench.cpp ${MGRID_CORE_SOURCES})
    target_link_libraries(MGridBench PRIVATE Threads::Threads)
endif()
