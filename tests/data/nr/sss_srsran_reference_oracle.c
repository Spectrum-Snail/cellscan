// SPDX-License-Identifier: AGPL-3.0-or-later
/* Dump srsRAN_4G's independently-transcribed NR SSS, as a Stage B oracle.
 *
 * `srsran_sss_nr_put()` writes d_SSS *multiplied into* whatever the grid
 * already holds, so the grid is pre-filled with 1.0 rather than 0.0 —
 * filling with zero would dump 1008 rows of zeros and the comparison would
 * pass against anything. See docs/NR_DECODER.md §3.1.
 *
 * One line per (N_ID^(1), N_ID^(2)), N_ID^(1) outer, so line index is
 * 3*N_ID1 + N_ID2 = the PCI.
 */
#include <stdio.h>
#include "srsran/phy/sync/sss_nr.h"
#include "srsran/phy/common/phy_common_nr.h"
#define SSS_BEGIN (SRSRAN_SSS_NR_SYMBOL_IDX * SRSRAN_SSB_BW_SUBC + 56)
int main(void) {
  for (uint32_t nid1 = 0; nid1 < SRSRAN_NOF_NID_1_NR; nid1++) {
    for (uint32_t nid2 = 0; nid2 < SRSRAN_NOF_NID_2_NR; nid2++) {
      cf_t grid[SRSRAN_SSB_NOF_RE];
      for (int i = 0; i < SRSRAN_SSB_NOF_RE; i++) grid[i] = 1.0f;
      if (srsran_sss_nr_put(grid, nid1, nid2, 1.0f) < SRSRAN_SUCCESS) return 1;
      for (int i = 0; i < SRSRAN_SSS_NR_LEN; i++)
        printf("%d%s", (int)__real__ grid[SSS_BEGIN + i],
               i == SRSRAN_SSS_NR_LEN - 1 ? "\n" : " ");
    }
  }
  return 0;
}
