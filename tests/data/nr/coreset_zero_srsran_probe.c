// SPDX-License-Identifier: AGPL-3.0-or-later
/* Probe srsRAN_4G's CORESET#0 coverage, as an M11 Stage E blocker measurement.
 *
 * TS 38.213 section 13 defines the CORESET#0 configuration tables indexed by
 * the 4 MSBs of pdcch-ConfigSIB1, one table per {SS/PBCH block, PDCCH}
 * subcarrier-spacing pair. srsRAN_4G implements three of them (Tables 13-1,
 * 13-2 and 13-3); Table 13-4, the {30, 30} kHz pair, is absent
 * (lib/src/phy/common/phy_common_nr.c, coreset_zero_15_15 / _15_30 / _30_15).
 *
 * The carrier this project found is exactly {30, 30}: 30 kHz SSB (Stage A) and
 * subCarrierSpacingCommon = 30 kHz (Stage D MIB). This program asks
 * srsran_coreset_zero() the same question for all four pairs so the gap is a
 * measurement rather than a reading of the source.
 *
 * Build (from the repository root):
 *   g++ -I external/srsRAN_4G/lib/include -I external/srsRAN_4G/build/lib/include \
 *       tests/data/nr/coreset_zero_srsran_probe.c -o /tmp/coreset_zero_srsran_probe \
 *       external/srsRAN_4G/build/lib/src/phy/libsrsran_phy.a -lfftw3f -lm -lpthread
 *
 * Output is committed verbatim as coreset_zero_srsran_coverage.txt (stdout and
 * stderr interleaved).
 */
#include <stdio.h>
#include "srsran/phy/common/phy_common_nr.h"

static const char* scs_name(srsran_subcarrier_spacing_t s)
{
  return s == srsran_subcarrier_spacing_15kHz ? "15" : "30";
}

int main(void)
{
  srsran_subcarrier_spacing_t scs[2] = {srsran_subcarrier_spacing_15kHz, srsran_subcarrier_spacing_30kHz};

  /* An arbitrary PCI and CORESET#0 index 11 (a value a MIB can carry). The SSB-to-pointA offset is only large enough
   * that srsran_coreset_zero()'s clamp to zero is not what is being measured. */
  for (int a = 0; a < 2; a++) {
    for (int b = 0; b < 2; b++) {
      srsran_coreset_t coreset = {};
      int              rc      = srsran_coreset_zero(201, 20000000, scs[a], scs[b], 11, &coreset);
      printf("ssb_scs=%s pdcch_scs=%s coreset0_idx=11 -> rc=%d", scs_name(scs[a]), scs_name(scs[b]), rc);
      if (rc == SRSRAN_SUCCESS) {
        int nof_rb = 0;
        for (int i = 0; i < SRSRAN_CORESET_FREQ_DOMAIN_RES_SIZE; i++) {
          nof_rb += coreset.freq_resources[i] ? 6 : 0;
        }
        printf(" duration=%d nof_rb=%d offset_rb=%d", coreset.duration, nof_rb, coreset.offset_rb);
      }
      printf("\n");
    }
  }
  return 0;
}
