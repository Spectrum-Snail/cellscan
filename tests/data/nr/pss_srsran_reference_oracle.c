// SPDX-License-Identifier: AGPL-3.0-or-later
/* Dump srsRAN_4G's independently-transcribed NR PSS, as a Stage A oracle. */
#include <stdio.h>
#include "srsran/phy/sync/pss_nr.h"
#include "srsran/phy/common/phy_common_nr.h"
int main(void) {
  for (uint32_t nid2 = 0; nid2 < 3; nid2++) {
    cf_t grid[SRSRAN_SSB_NOF_RE];
    for (int i = 0; i < SRSRAN_SSB_NOF_RE; i++) grid[i] = 0;
    if (srsran_pss_nr_put(grid, nid2, 1.0f) < SRSRAN_SUCCESS) return 1;
    for (int i = 0; i < SRSRAN_PSS_NR_LEN; i++) {
      printf("%d%s", (int)__real__ grid[SRSRAN_PSS_NR_SYMBOL_IDX * SRSRAN_SSB_BW_SUBC + 56 + i],
             i == SRSRAN_PSS_NR_LEN - 1 ? "\n" : " ");
    }
  }
  return 0;
}
