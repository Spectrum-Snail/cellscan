// SPDX-License-Identifier: AGPL-3.0-or-later
/* Dump srsRAN_4G's independently-transcribed LTE PSS, as a Stage C oracle.
 *
 * srsran_pss_generate() is srsRAN's own reading of TS 36.211 §6.11.1.1,
 * written years before this project existed. It is the only check that can
 * catch a wrong root index in Table 6.11.1.1-1.
 */
#include <stdio.h>
#include "srsran/phy/sync/pss.h"
int main(void) {
  for (uint32_t nid2 = 0; nid2 < 3; nid2++) {
    cf_t seq[SRSRAN_PSS_LEN];
    if (srsran_pss_generate(seq, nid2) < 0) return 1;
    for (int i = 0; i < SRSRAN_PSS_LEN; i++) {
      printf("%.9f %.9f%s", (double)__real__ seq[i], (double)__imag__ seq[i],
             i == SRSRAN_PSS_LEN - 1 ? "\n" : " ");
    }
  }
  return 0;
}
