cmake_policy(SET CMP0057 NEW)

set(ION_BB_INCLUDE_DIRS)
set(ION_BB_LINK_DIRS)
set(ION_BB_LIBRARIES)
set(ION_BB_SRCS)
file(GLOB childs ${CMAKE_CURRENT_SOURCE_DIR}/*)
set(BB_NAMES base dnn fpga image-io image-processing opencv sgm llm)
foreach(BB_NAME IN LISTS BB_NAMES)
    if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${BB_NAME})
        set(INCLUDE_DIRS)
        set(LINK_DIRS)
        set(LIBRARIES)
        set(EXTRA_SRCS)
        include(${CMAKE_CURRENT_SOURCE_DIR}/${BB_NAME}/config.cmake)
        if (${ION_BB_BUILD_${BB_NAME}})
            list(APPEND ION_BB_INCLUDE_DIRS ${INCLUDE_DIRS})
            list(APPEND ION_BB_LINK_DIRS    ${LINK_DIRS})
            list(APPEND ION_BB_LIBRARIES    ${LIBRARIES})
            string(TOUPPER ${BB_NAME} POSTFIX)
            string(REPLACE "-" "_" POSTFIX ${POSTFIX})
            add_definitions("-DION_ENABLE_BB_${POSTFIX}")
            set(ION_BB_BUILD_${BB_NAME} TRUE PARENT_SCOPE)

            foreach(SRC IN LISTS EXTRA_SRCS)
                list(APPEND ION_BB_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/${BB_NAME}/${SRC})
            endforeach()

        else()
            set(ION_BB_BUILD_${BB_NAME} FALSE PARENT_SCOPE)
            message("Skip building \"${BB_NAME}\"")
        endif()
    endif()
endforeach()

add_library(ion-bb SHARED bb.cc ${ION_BB_SRCS})
# Usage requirements of the third-party libraries used by building blocks are
# only propagated inside this build tree. The installed ion-bb is a shared
# library whose headers are not installed, so consumers of the exported
# ion-kit::ion-bb target only need to link against it.
target_include_directories(ion-bb PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include;${PROJECT_SOURCE_DIR}/src;${CMAKE_CURRENT_SOURCE_DIR};${ION_BB_INCLUDE_DIRS}>"
    $<INSTALL_INTERFACE:include>)
target_link_directories(ion-bb PUBLIC "$<BUILD_INTERFACE:${ION_BB_LINK_DIRS}>")
target_link_libraries(ion-bb PUBLIC ion-core)
set(LIB_CONFIG_COND "")
foreach(LIB IN LISTS ION_BB_LIBRARIES)
    # Translate debug/optimized/general keywords (e.g. from Find modules) into
    # generator expressions, as they cannot be nested in $<BUILD_INTERFACE>.
    if(LIB STREQUAL "debug")
        set(LIB_CONFIG_COND "$<CONFIG:Debug>")
    elseif(LIB STREQUAL "optimized")
        set(LIB_CONFIG_COND "$<NOT:$<CONFIG:Debug>>")
    elseif(LIB STREQUAL "general")
        set(LIB_CONFIG_COND "")
    else()
        if(LIB_CONFIG_COND)
            set(LIB "$<${LIB_CONFIG_COND}:${LIB}>")
        endif()
        target_link_libraries(ion-bb PUBLIC "$<BUILD_INTERFACE:${LIB}>")
        set(LIB_CONFIG_COND "")
    endif()
endforeach()
if(UNIX)
    # target_compile_options(ion-bb PUBLIC -fno-rtti)  # For Halide::Generator
    if(NOT APPLE)
        target_link_options(ion-bb PUBLIC -Wl,--export-dynamic) # For JIT compiling
    endif()
elseif(MSVC)
    target_compile_options(ion-bb PUBLIC /bigobj)
endif()

#
# Install
#
install(TARGETS ion-bb
    EXPORT ion-kit-targets
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib)
