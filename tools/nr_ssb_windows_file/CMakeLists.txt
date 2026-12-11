# SPDX-License-Identifier: AGPL-3.0-or-later
# tools/nr_ssb_windows_file -- many-window NR SSB search + MIB unpack (M29, D73).
#
# Links the static srsRAN_4G PHY libraries scripts/build_srsran.sh already
# produced; it does not rebuild srsRAN and modifies nothing under external/.
# Build with scripts/build_nr_ssb_windows_file.sh (docs/ARCHITECTURE.md D73).
cmake_minimum_required(VERSION 3.16)
project(nr_ssb_windows_file C)

set(SRSRAN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../external/srsRAN_4G"
    CACHE PATH "srsRAN_4G source tree (built in ./build)")
set(SRSRAN_BUILD "${SRSRAN_DIR}/build")

foreach(lib phy/libsrsran_phy.a common/libsrsran_common.a support/libsupport.a)
  if(NOT EXISTS "${SRSRAN_BUILD}/lib/src/${lib}")
    message(FATAL_ERROR "missing ${SRSRAN_BUILD}/lib/src/${lib} -- run scripts/build_srsran.sh first")
  endif()
endforeach()

find_library(FFTW3F_LIB fftw3f REQUIRED)
find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(nr_ssb_windows_file nr_ssb_windows_file.c)
set_property(TARGET nr_ssb_windows_file PROPERTY C_STANDARD 99)
target_include_directories(nr_ssb_windows_file PRIVATE
  "${SRSRAN_DIR}/lib/include"
  "${SRSRAN_BUILD}/lib/include")
target_link_libraries(nr_ssb_windows_file PRIVATE
  "${SRSRAN_BUILD}/lib/src/phy/libsrsran_phy.a"
  "${SRSRAN_BUILD}/lib/src/common/libsrsran_common.a"
  "${SRSRAN_BUILD}/lib/src/support/libsupport.a"
  ${FFTW3F_LIB}
  Threads::Threads
  m
  stdc++)  # libsrsran_phy.a contains C++ objects (phy/utils/random.cpp)
