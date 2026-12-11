# SPDX-License-Identifier: AGPL-3.0-or-later
# tools/lte_sib1_file -- file-based LTE MIB + SIB1 decoder (M21.1, docs/ARCHITECTURE.md D61).
#
# Links the static srsRAN_4G PHY and RRC/ASN.1 libraries scripts/build_srsran.sh already
# produced; it does not rebuild srsRAN and modifies nothing under external/.
# Build with scripts/build_lte_sib1_file.sh. The compile flags and link order below are those of
# srsRAN's own rrc_asn1_decoder target (external/srsRAN_4G/build/lib/test/asn1/CMakeFiles/
# rrc_asn1_decoder.dir/{flags.make,link.txt}), which the study probe used; they are kept identical
# because the decode is floating-point and the study's byte-identical-repeat evidence was taken
# with them. -march=native ties the binary to the CPU it is built on, exactly as srsRAN's own are.
cmake_minimum_required(VERSION 3.16)
project(lte_sib1_file CXX)

set(SRSRAN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../external/srsRAN_4G"
    CACHE PATH "srsRAN_4G source tree (built in ./build)")
set(SRSRAN_BUILD "${SRSRAN_DIR}/build")

foreach(lib
    asn1/librrc_asn1.a asn1/libasn1_utils.a common/libsrsran_common.a
    phy/libsrsran_phy.a support/libsupport.a srslog/libsrslog.a)
  if(NOT EXISTS "${SRSRAN_BUILD}/lib/src/${lib}")
    message(FATAL_ERROR "missing ${SRSRAN_BUILD}/lib/src/${lib} -- run scripts/build_srsran.sh first")
  endif()
endforeach()

find_library(FFTW3F_LIB fftw3f REQUIRED)
find_library(MBEDCRYPTO_LIB mbedcrypto REQUIRED)
find_library(SCTP_LIB sctp REQUIRED)
find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(lte_sib1_file lte_sib1_file.cc)
set_property(TARGET lte_sib1_file PROPERTY CXX_STANDARD 14)
set_property(TARGET lte_sib1_file PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET lte_sib1_file PROPERTY CXX_EXTENSIONS OFF)
target_compile_options(lte_sib1_file PRIVATE
  -O3 -march=native -mfpmath=sse -mavx2
  -fno-strict-aliasing -fno-trapping-math -fno-math-errno
  -Wall -Wno-comment -Wno-reorder -Wno-unused-variable)
target_compile_definitions(lte_sib1_file PRIVATE
  NDEBUG LV_HAVE_AVX2 LV_HAVE_AVX LV_HAVE_SSE ASSERTS_ENABLED ENABLE_TIMEPROF)
target_include_directories(lte_sib1_file PRIVATE
  "${SRSRAN_BUILD}/lib/include"
  "${SRSRAN_DIR}/lib/include"
  "${SRSRAN_DIR}")
# Static-library order matters (rrc_asn1 -> asn1_utils -> common -> phy -> ... -> srslog).
target_link_libraries(lte_sib1_file PRIVATE
  "${SRSRAN_BUILD}/lib/src/asn1/librrc_asn1.a"
  "${SRSRAN_BUILD}/lib/src/asn1/libasn1_utils.a"
  "${SRSRAN_BUILD}/lib/src/common/libsrsran_common.a"
  "${SRSRAN_BUILD}/lib/src/phy/libsrsran_phy.a"
  Threads::Threads
  m
  ${FFTW3F_LIB}
  "${SRSRAN_BUILD}/lib/src/support/libsupport.a"
  "${SRSRAN_BUILD}/lib/src/srslog/libsrslog.a"
  ${MBEDCRYPTO_LIB}
  ${SCTP_LIB})

# Test-only fixture generator (public-release tests). Not built by default; scripts/build_gen_lte_sib1_synth.sh.
add_executable(gen_lte_sib1_synth EXCLUDE_FROM_ALL gen_lte_sib1_synth.cc)
set_property(TARGET gen_lte_sib1_synth PROPERTY CXX_STANDARD 14)
set_property(TARGET gen_lte_sib1_synth PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET gen_lte_sib1_synth PROPERTY CXX_EXTENSIONS OFF)
target_compile_options(gen_lte_sib1_synth PRIVATE -O2 -fno-strict-aliasing -Wall -Wno-comment -Wno-reorder -Wno-unused-variable)
target_compile_definitions(gen_lte_sib1_synth PRIVATE NDEBUG ASSERTS_ENABLED)
target_include_directories(gen_lte_sib1_synth PRIVATE
  "${SRSRAN_BUILD}/lib/include"
  "${SRSRAN_DIR}/lib/include"
  "${SRSRAN_DIR}")
target_link_libraries(gen_lte_sib1_synth PRIVATE
  "${SRSRAN_BUILD}/lib/src/asn1/librrc_asn1.a"
  "${SRSRAN_BUILD}/lib/src/asn1/libasn1_utils.a"
  "${SRSRAN_BUILD}/lib/src/common/libsrsran_common.a"
  "${SRSRAN_BUILD}/lib/src/support/libsupport.a"
  "${SRSRAN_BUILD}/lib/src/srslog/libsrslog.a"
  Threads::Threads)
