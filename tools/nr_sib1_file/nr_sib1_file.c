// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2013-2023 Software Radio Systems Limited
// Copyright 2026 The cellscan authors
// Adapted from srsRAN_4G lib/src/phy/sync/test/ssb_file_test.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
// Adapted from srsRAN_4G lib/src/phy/ue/test/ue_dl_nr_file_test.cc at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
/**
 * nr_sib1_file -- file-based NR SSB/MIB lock + Type0-PDCCH blind search + SI-RNTI PDSCH decode over one
 * cf32_le file.
 *
 * Glue only. Every PHY step is a srsRAN_4G library call:
 *   srsran_ssb_csi_search / srsran_ssb_search / srsran_pbch_msg_nr_mib_unpack   (SSB sync, PCI, MIB)
 *   srsran_coreset_zero / srsran_coreset0_ssb_offset                            (CORESET#0 tables 13-1..13-3)
 *   srsran_ue_dl_nr_find_dl_dci                                                 (PDCCH blind search, SI-RNTI)
 *   srsran_ra_dl_dci_to_grant_nr, srsran_ue_dl_nr_decode_pdsch                  (DCI -> grant, PDSCH + LDPC)
 * There is no LDPC/polar decoder and no ASN.1 unpacker in this file. Its job ends at "CRC-passing DL-SCH
 * transport block bytes, as hex, and how they were found"; turning those bytes into a PLMN/TAC/NCI is
 * tools/nr_sib1_asn1 + cellscan/decoders/nr/sib1.py.
 *
 * The one piece of signal processing written here is the per-slot OFDM demodulator (demod_slot). srsRAN's
 * own front-end for ue_dl_nr (srsran_ofdm_rx_sf) is a 15 kHz LTE-style subframe structure (7 symbols per
 * half-subframe, long cyclic prefix on symbols 0 and 7 of 14, phase compensation computed at
 * symbol_sz*15 kHz) and cannot demodulate a 30 kHz NR slot (long CP on symbol 0 of every 14 only). The
 * demodulator here is an FFT per symbol with the TS 38.211 clause 5.3.1 cyclic-prefix lengths and the
 * TS 38.211 clause 5.4 per-symbol phase compensation; its output is written straight into
 * ue_dl_nr's own resource-grid buffer (q->sf_symbols[0]) and everything after that is srsRAN's. For 15 kHz
 * it is checked against srsRAN's reference vector (validation V1). It is NOT a decoder.
 *
 * Output: one JSON object per line on stdout; schema in tools/nr_sib1_file/README.md. A field the tool
 * did not determine is null, never a default.
 *
 *   {"event":"start", ...}              invocation parameters ("mode":"search"|"slot_aligned")
 *   {"event":"mib", ...}                the locked SSB/MIB (search mode only)
 *   {"event":"coreset0", ...}           CORESET#0 geometry actually searched, placement and virtual carrier
 *   {"event":"dci", ...}                every DCI whose PDCCH CRC passed, with the PDSCH outcome
 *   {"event":"tb", ...}                 every distinct CRC-passing transport block, with occurrence count
 *   {"event":"summary", "status":...}   always the last line
 * status: decoded | dci_only | mib_only | no_type0_pdcch | no_mib | unsupported_coreset0_table |
 *         unsupported_sample_rate | coreset_outside_capture | no_slots | bad_args
 * Exit status: 0 whenever the file was processed (whatever the result); 2 argument error; 3 I/O or
 * library initialisation error.
 */
#define _GNU_SOURCE
#include "srsran/phy/common/phy_common.h"
#include "srsran/phy/common/phy_common_nr.h"
#include "srsran/phy/dft/dft.h"
#include "srsran/phy/io/filesource.h"
#include "srsran/phy/phch/ra_nr.h"
#include "srsran/phy/sync/ssb.h"
#include "srsran/phy/ue/ue_dl_nr.h"
#include "srsran/phy/utils/debug.h"
#include "srsran/phy/utils/vector.h"
#include <complex.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#define EXIT_ARGS 2
#define EXIT_IO 3

/* Output schema version; the Python parser refuses a version it does not know. */
#define SCHEMA_VERSION 1

/* ---------------------------------------------------------------------------------------------------
 * Constants (CLAUDE.md rule 1). Anything not backed by text in this repository is TODO(spec).
 * ------------------------------------------------------------------------------------------------- */

/* A CORESET for Type0-PDCCH is present only when k_SSB <= 23 (FR1). TS 38.213 clause 13, operator-stated
 * TODO(spec): the clause text is not in the repository. k_SSB here is the assembled 5-bit value
 * srsRAN calls ssb_offset (4 MIB bits + k_ssb_msb from the PBCH payload). */
#define KSSB_MAX_WITH_TYPE0_PDCCH 23U

/* k_SSB is expressed in 15 kHz subcarrier units in FR1 (TS 38.211 clause 7.4.3.1, operator-stated);
 * TODO(spec): clause text not in the repository. */
#define KSSB_UNIT_HZ 15000.0

/* SSB search window: SSB periodicity 20 ms + one 5 ms half frame, the same geometry as
 * cellscan/decoders/nr/ssb_file_test_runner.py DEFAULT_WINDOW_DURATION_S, so one whole SSB burst always fits. */
#define SSB_WINDOW_S 0.025
#define FRAME_S 0.010
#define HALF_FRAME_S 0.005
#define SLOTS_MAX_PER_FRAME 20U /* 30 kHz */

/* SI-RNTI, TS 38.321 Table 7.1-1 (FFFF), as used by srsRAN ue_dl_nr_file_test -R ffff. */
#define SI_RNTI 0xFFFFU

/* Normal cyclic prefix: N_CP = 144 * kappa * 2^-mu Tc, extended by 16 * kappa Tc on the first symbol of every
 * 0.5 ms (symbol l = 0 or 7*2^mu of a subframe), TS 38.211 clause 5.3.1. In samples at FFT size N (N a multiple
 * of 128): normal CP = N * 144 / 2048 = N * 9 / 128, extra = 16 / 2048 * N * 2^mu = N * 2^mu / 128. These are
 * the same relations srsRAN's srsran_symbol_offset_s() implements (checked at start-up, -v). */
#define CP_NORMAL_NUM 9U
#define CP_DEN 128U
#define CP_LONG_PERIOD_PER_MU 7U

/* UE_DL_NR_FFT_WINDOW_OFFSET in lib/src/phy/ue/ue_dl_nr.c: the FFT window starts this fraction of the cyclic
 * prefix early (a phase ramp undoes it). */
#define FFT_WINDOW_OFFSET 0.5

/* Fraction of the capture bandwidth the CORESET must fit in (the outer edge of a capture rolls off). */
#define PASSBAND_FRACTION 0.48

/* The RB grid of a 15 kHz CRB relative to a 30 kHz CRB: half a 30 kHz RB (TS 38.211 clause 4.4.4.2; the
 * N_CRB parity is not broadcast in the MIB, so both placements are tried, see place_coreset()). */
#define PARITY_STEP_HZ 180000.0

/* ue_dl_nr.c UE_DL_NR_PDCCH_CORR_DEFAULT_THR (a file-local define in srsRAN, mirrored here only to report the threshold in
 * force): used when pdcch_dmrs_corr_thr is not isnormal(), i.e. 0, NaN or inf. */
#define SRSRAN_PDCCH_CORR_DEFAULT_THR 0.5f
#define STATS_MAX 20000000U

/* SSB periodicity assumed by --timing-track (ssb-periodicityServingCell default, TS 38.331; TODO(spec) not in repository) */
#define SSB_PERIOD_S 0.020
/* a PSS detection further than this from the median phase is another candidate/outlier and is excluded from the drift fit */
#define TRACK_OUTLIER_S 100e-6
#define TRACK_MIN_INLIERS 10U

#define MAX_DISTINCT_TB 64U
#define DCI_EVENT_LIMIT 256U

/* ---------------------------------------------------------------------------------------------------
 * Small helpers
 * ------------------------------------------------------------------------------------------------- */

static double now_s(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void json_string(const char* s)
{
  putchar('"');
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') {
      putchar('\\');
      putchar(c);
    } else if (c == '\n') {
      fputs("\\n", stdout);
    } else if (c < 0x20 || c >= 0x7f) {
      printf("\\u%04x", c);
    } else {
      putchar(c);
    }
  }
  putchar('"');
}

static void json_float(const char* key, double v)
{
  if (isfinite(v)) {
    printf(",\"%s\":%.9g", key, v);
  } else {
    printf(",\"%s\":null", key);
  }
}

static void json_hex(const char* key, const uint8_t* b, uint32_t n)
{
  printf(",\"%s\":\"", key);
  for (uint32_t i = 0; i < n; i++) {
    printf("%02x", b[i]);
  }
  putchar('"');
}

/* ---------------------------------------------------------------------------------------------------
 * Slot structure (TS 38.211 clause 5.3.1 cyclic prefixes), integer samples
 * ------------------------------------------------------------------------------------------------- */

typedef struct {
  uint32_t mu; /* 0: 15 kHz, 1: 30 kHz */
  uint32_t sz; /* FFT size = sample_rate / scs */
} numerology_t;

/* Cyclic prefix length in samples of global symbol index g (counted from the start of a subframe/half frame). */
static uint32_t cp_len_g(const numerology_t* n, uint32_t g)
{
  uint32_t cp = n->sz * CP_NORMAL_NUM / CP_DEN;
  if (g % (CP_LONG_PERIOD_PER_MU << n->mu) == 0) {
    cp += (n->sz << n->mu) / CP_DEN;
  }
  return cp;
}

/* Samples from the start of the slot (or half frame) to the start of the cyclic prefix of symbol g. */
static uint64_t symbol_start_g(const numerology_t* n, uint32_t g)
{
  uint64_t s = 0;
  for (uint32_t i = 0; i < g; i++) {
    s += n->sz + cp_len_g(n, i);
  }
  return s;
}

static uint32_t slot_len_samples(const numerology_t* n)
{
  return (uint32_t)symbol_start_g(n, SRSRAN_NSYMB_PER_SLOT_NR);
}

/* ---------------------------------------------------------------------------------------------------
 * Arguments
 * ------------------------------------------------------------------------------------------------- */

typedef struct {
  const char* file;
  double      srate_hz, centre_hz, ssb_hz;
  int         ssb_scs_khz;
  srsran_ssb_pattern_t pattern;
  const char*          pattern_s;
  srsran_duplex_mode_t duplex;
  const char*          duplex_s;
  int  pci_hint;           /* -1 = none */
  int  pdcch_scs_khz;      /* 0 = from the MIB */
  int  c0_nrb, c0_nsymb, c0_offset_rb; /* -1 = not given */
  int  parity;             /* -1 = auto, 0, 1 */
  int  no_kssb_gate;       /* test only: search even when k_SSB > 23 */
  long max_frames;
  long max_windows;
  double epre_thr_dbfs;
  double corr_thr;         /* NAN = srsRAN's default */
  int    timing_track;     /* --timing-track */
  int    assume_pci, assume_k, assume_scs, assume_typea;  /* --assume-mib (assume_pci < 0: not used) */
  int    assume_lfirst;    /* --assume-lfirst: PSS symbol index (from the half-frame start) assumed with --assume-mib */
  int    profile;          /* --occasion-profile */
  int    profile_dump;     /* --profile-dump P */
  double force_min_corr;   /* --force-min-corr X */
  const char* force_dci;   /* --force-dci */
  const char* force_phase; /* --force-phase */
  /* slot-aligned mode */
  int  slot_aligned;
  int  carrier_prb;
  int  pci;
  int  c0_idx;             /* -1 = not given */
  long slot_index;
  long slots;
  int  typea_pos;
} args_t;

static void usage(const char* prog)
{
  fprintf(stderr,
          "Usage: %s -i file.cf32 -r srate_hz -f capture_centre_hz -F ssb_centre_hz [options]\n"
          "  -s 15|30          SSB subcarrier spacing kHz (default 30)\n"
          "  -p A|B|C          SS block pattern case (default C)\n"
          "  -d tdd|fdd        duplex (default tdd)\n"
          "  -I pci            PCI hint: only lock on an SSB with this PCI\n"
          "  --pdcch-scs 15|30 PDCCH/common SCS override (default: the MIB's subCarrierSpacingCommon)\n"
          "  --coreset0-nrb N --coreset0-nsymb N --coreset0-offset-rb N\n"
          "                    explicit CORESET#0 geometry (TS 38.213 Table 13-4 row); all three or none.\n"
          "                    Without them srsRAN's own tables 13-1..13-3 are used with the MIB's index.\n"
          "  --parity auto|0|1 15 kHz CRB / 30 kHz RB grid parity hypothesis (default auto: 0, then 1 if 0 finds no DCI)\n"
          "  --max-frames N    radio frames swept for Type0-PDCCH (default 32)\n"
          "  --max-windows N   SSB search windows before giving up (default: whole file)\n"
          "  --epre-thr-dbfs X PDCCH DMRS EPRE threshold (default -80, srsRAN's default)\n"
          "  --corr-thr X      PDCCH DMRS normalised-correlation gate (default srsRAN's 0.5; 0 also selects the default).\n"
          "                    A candidate below X is skipped BEFORE polar decoding; X < 0 (e.g. -1) disables the gate in practice\n"
          "  --timing-track    re-derive each frame's start from a linear fit of the locked PCI's CSI/PSS times over the whole file\n"
          "                    (corrects sample-clock drift; anchored on the CRC-valid MIB window). Default off\n"
          "  --assume-mib pci=N,k_ssb=N,scs_common=15|30[,typea_pos=2|3]  take the lock from the CSI/PSS detections of that PCI instead of a CRC-valid PBCH\n"
          "                    (frame phase known only modulo the SSB candidate: see --assume-lfirst; implies the timing model)\n"
          "  --assume-lfirst L PSS symbol index assumed with --assume-mib (default 2; try 8)\n"
          "  --occasion-profile  per slot-phase PDCCH statistics ('profile' event) instead of the blind search\n"
          "  --force-dci f_alloc=N,t_alloc=N,vrb=N,mcs=N,rv=N,sii=N --force-phase P[,P..]  skip the PDCCH search; at every occasion of the\n"
          "                    phases (phase = (SFN%%2)*slots_per_frame + slot) decode PDSCH with srsRAN's HARQ soft-buffer NOT reset\n"
          "  --search-rnti HEX --search-rnti-type si|p   RNTI of the blind search (default FFFF/si; FFFE/p = paging, search space type 2). Only the DCI CRC is meaningful\n"
          "  --force-min-corr X  with --force-dci: combine only occasions whose AL8/CCE0 PDCCH DMRS correlation is >= X\n"
          "  --force-no-combine  with --force-dci: reset the soft-buffer before every occasion (single-shot control)\n"
          "  --profile-dump P    with --occasion-profile: also list every occasion of phase P (sfn and DMRS correlations)\n"
          "  --no-kssb-gate    TEST ONLY: blind-search CORESET#0 even when k_SSB > 23 (measures the false-DCI rate on real IQ)\n"
          "  --slot-aligned    skip SSB search: the file is slot-aligned and centred on the carrier\n"
          "      --carrier-prb N --pci N [--coreset0-idx N | explicit geometry] [--slot-index N] [--slots N]\n"
          "      [--typea-pos 2|3]   (slot 0 of the file = slot --slot-index of the frame; -f is the carrier centre)\n"
          "  -v                increase srsRAN verbosity\n",
          prog);
}

enum {
  OPT_PDCCH_SCS = 1000, OPT_C0_NRB, OPT_C0_NSYMB, OPT_C0_OFFSET, OPT_PARITY, OPT_MAX_FRAMES, OPT_MAX_WINDOWS,
  OPT_EPRE, OPT_CORR, OPT_TRACK, OPT_ASSUME, OPT_LFIRST, OPT_PROFILE, OPT_FDCI, OPT_FPHASE, OPT_FNOCOMB, OPT_PDUMP, OPT_FMINC, OPT_SRNTI, OPT_SRNTIT, OPT_NO_KSSB_GATE, OPT_SLOT_ALIGNED, OPT_CARRIER_PRB, OPT_PCI, OPT_C0_IDX, OPT_SLOT_INDEX, OPT_SLOTS, OPT_TYPEA
};

static uint32_t g_last_tbs_bits = 0; /* TBS of the last forced grant (decides the TB CRC length) */
static uint16_t           g_rnti = SI_RNTI;   /* --search-rnti */
static srsran_rnti_type_t g_rnti_type = srsran_rnti_type_si;
static srsran_search_space_type_t g_ss_type = srsran_search_space_type_common_0;
static int g_force_nocombine = 0; /* --force-no-combine: reset the soft-buffer before every occasion (single-shot control) */
static int parse_args(int argc, char** argv, args_t* a)
{
  static const struct option longopts[] = {
      {"pdcch-scs", required_argument, 0, OPT_PDCCH_SCS},   {"coreset0-nrb", required_argument, 0, OPT_C0_NRB},
      {"coreset0-nsymb", required_argument, 0, OPT_C0_NSYMB}, {"coreset0-offset-rb", required_argument, 0, OPT_C0_OFFSET},
      {"parity", required_argument, 0, OPT_PARITY},          {"max-frames", required_argument, 0, OPT_MAX_FRAMES},
      {"max-windows", required_argument, 0, OPT_MAX_WINDOWS}, {"epre-thr-dbfs", required_argument, 0, OPT_EPRE},
      {"corr-thr", required_argument, 0, OPT_CORR},
      {"timing-track", no_argument, 0, OPT_TRACK},
      {"assume-mib", required_argument, 0, OPT_ASSUME},       {"assume-lfirst", required_argument, 0, OPT_LFIRST},
      {"occasion-profile", no_argument, 0, OPT_PROFILE},      {"force-dci", required_argument, 0, OPT_FDCI},
      {"force-phase", required_argument, 0, OPT_FPHASE},    {"force-no-combine", no_argument, 0, OPT_FNOCOMB}, {"profile-dump", required_argument, 0, OPT_PDUMP}, {"force-min-corr", required_argument, 0, OPT_FMINC}, {"search-rnti", required_argument, 0, OPT_SRNTI}, {"search-rnti-type", required_argument, 0, OPT_SRNTIT},
      {"no-kssb-gate", no_argument, 0, OPT_NO_KSSB_GATE},
      {"slot-aligned", no_argument, 0, OPT_SLOT_ALIGNED},    {"carrier-prb", required_argument, 0, OPT_CARRIER_PRB},
      {"pci", required_argument, 0, OPT_PCI},                {"coreset0-idx", required_argument, 0, OPT_C0_IDX},
      {"slot-index", required_argument, 0, OPT_SLOT_INDEX},  {"slots", required_argument, 0, OPT_SLOTS},
      {"typea-pos", required_argument, 0, OPT_TYPEA},        {0, 0, 0, 0}};
  memset(a, 0, sizeof(*a));
  a->ssb_scs_khz = 30;
  a->pattern = SRSRAN_SSB_PATTERN_C;
  a->pattern_s = "C";
  a->duplex = SRSRAN_DUPLEX_MODE_TDD;
  a->duplex_s = "tdd";
  a->pci_hint = -1;
  a->c0_nrb = a->c0_nsymb = a->c0_offset_rb = -1;
  a->parity = -1;
  a->max_frames = 32;
  a->max_windows = -1;
  a->epre_thr_dbfs = -80.0;
  a->corr_thr = NAN;
  a->assume_pci = -1;
  a->assume_lfirst = 2;
  a->profile_dump = -1;
  a->c0_idx = -1;
  a->pci = -1;
  a->slot_index = 0;
  a->slots = 1;
  a->typea_pos = 2;
  a->srate_hz = a->centre_hz = a->ssb_hz = NAN;
  int opt;
  while ((opt = getopt_long(argc, argv, "i:r:f:F:s:p:d:I:v", longopts, NULL)) != -1) {
    switch (opt) {
      case 'i': a->file = optarg; break;
      case 'r': a->srate_hz = strtod(optarg, NULL); break;
      case 'f': a->centre_hz = strtod(optarg, NULL); break;
      case 'F': a->ssb_hz = strtod(optarg, NULL); break;
      case 's': a->ssb_scs_khz = atoi(optarg); break;
      case 'p':
        a->pattern_s = optarg;
        if (!strcmp(optarg, "A")) a->pattern = SRSRAN_SSB_PATTERN_A;
        else if (!strcmp(optarg, "B")) a->pattern = SRSRAN_SSB_PATTERN_B;
        else if (!strcmp(optarg, "C")) a->pattern = SRSRAN_SSB_PATTERN_C;
        else { fprintf(stderr, "nr_sib1_file: -p must be A, B or C\n"); return -1; }
        break;
      case 'd':
        a->duplex_s = optarg;
        if (!strcmp(optarg, "tdd")) a->duplex = SRSRAN_DUPLEX_MODE_TDD;
        else if (!strcmp(optarg, "fdd")) a->duplex = SRSRAN_DUPLEX_MODE_FDD;
        else { fprintf(stderr, "nr_sib1_file: -d must be tdd or fdd\n"); return -1; }
        break;
      case 'I': a->pci_hint = atoi(optarg); break;
      case 'v': increase_srsran_verbose_level(); break;
      case OPT_PDCCH_SCS: a->pdcch_scs_khz = atoi(optarg); break;
      case OPT_C0_NRB: a->c0_nrb = atoi(optarg); break;
      case OPT_C0_NSYMB: a->c0_nsymb = atoi(optarg); break;
      case OPT_C0_OFFSET: a->c0_offset_rb = atoi(optarg); break;
      case OPT_PARITY:
        if (!strcmp(optarg, "auto")) a->parity = -1;
        else if (!strcmp(optarg, "0")) a->parity = 0;
        else if (!strcmp(optarg, "1")) a->parity = 1;
        else { fprintf(stderr, "nr_sib1_file: --parity must be auto, 0 or 1\n"); return -1; }
        break;
      case OPT_MAX_FRAMES: a->max_frames = atol(optarg); break;
      case OPT_MAX_WINDOWS: a->max_windows = atol(optarg); break;
      case OPT_EPRE: a->epre_thr_dbfs = strtod(optarg, NULL); break;
      case OPT_TRACK: a->timing_track = 1; break;
      case OPT_ASSUME: {
        a->assume_pci = a->assume_k = a->assume_scs = -1; a->assume_typea = 2;
        const char* q = strstr(optarg, "pci="); if (q) a->assume_pci = atoi(q + 4);
        q = strstr(optarg, "k_ssb="); if (q) a->assume_k = atoi(q + 6);
        q = strstr(optarg, "scs_common="); if (q) a->assume_scs = atoi(q + 11);
        q = strstr(optarg, "typea_pos="); if (q) a->assume_typea = atoi(q + 10);
        if (a->assume_pci < 0 || a->assume_k < 0 || (a->assume_scs != 15 && a->assume_scs != 30)) {
          fprintf(stderr, "nr_sib1_file: --assume-mib needs pci=,k_ssb=,scs_common=15|30 [,typea_pos=2|3]\n");
          return -1;
        }
        break;
      }
      case OPT_LFIRST: a->assume_lfirst = atoi(optarg); break;
      case OPT_PROFILE: a->profile = 1; break;
      case OPT_FDCI: a->force_dci = optarg; break;
      case OPT_FPHASE: a->force_phase = optarg; break;
      case OPT_SRNTI: g_rnti = (uint16_t)strtol(optarg, NULL, 16); break;
      case OPT_SRNTIT:
        if (!strcmp(optarg, "si")) { g_rnti_type = srsran_rnti_type_si; g_ss_type = srsran_search_space_type_common_0; }
        else if (!strcmp(optarg, "p")) { g_rnti_type = srsran_rnti_type_p; g_ss_type = srsran_search_space_type_common_2; }
        else { fprintf(stderr, "nr_sib1_file: --search-rnti-type must be si or p\n"); return -1; }
        break;
      case OPT_FMINC: a->force_min_corr = strtod(optarg, NULL); break;
      case OPT_PDUMP: a->profile_dump = atoi(optarg); break;
      case OPT_FNOCOMB: g_force_nocombine = 1; break;
      case OPT_CORR: a->corr_thr = strtod(optarg, NULL); break;
      case OPT_NO_KSSB_GATE: a->no_kssb_gate = 1; break;
      case OPT_SLOT_ALIGNED: a->slot_aligned = 1; break;
      case OPT_CARRIER_PRB: a->carrier_prb = atoi(optarg); break;
      case OPT_PCI: a->pci = atoi(optarg); break;
      case OPT_C0_IDX: a->c0_idx = atoi(optarg); break;
      case OPT_SLOT_INDEX: a->slot_index = atol(optarg); break;
      case OPT_SLOTS: a->slots = atol(optarg); break;
      case OPT_TYPEA: a->typea_pos = atoi(optarg); break;
      default: return -1;
    }
  }
  if (a->file == NULL || !isnormal(a->srate_hz) || !isnormal(a->centre_hz) || !isnormal(a->ssb_hz)) {
    fprintf(stderr, "nr_sib1_file: -i, -r, -f and -F are required\n");
    return -1;
  }
  if (a->ssb_scs_khz != 15 && a->ssb_scs_khz != 30) {
    fprintf(stderr, "nr_sib1_file: -s must be 15 or 30\n");
    return -1;
  }
  if (a->pdcch_scs_khz != 0 && a->pdcch_scs_khz != 15 && a->pdcch_scs_khz != 30) {
    fprintf(stderr, "nr_sib1_file: --pdcch-scs must be 15 or 30\n");
    return -1;
  }
  int nexp = (a->c0_nrb >= 0) + (a->c0_nsymb >= 0) + (a->c0_offset_rb >= 0);
  if (nexp != 0 && nexp != 3) {
    fprintf(stderr, "nr_sib1_file: --coreset0-nrb/-nsymb/-offset-rb must be given together\n");
    return -1;
  }
  if (nexp == 3 && (a->c0_nrb % 6 != 0 || a->c0_nrb <= 0 || a->c0_nsymb < 1 || a->c0_nsymb > 3)) {
    fprintf(stderr, "nr_sib1_file: CORESET#0 nrb must be a positive multiple of 6, nsymb 1..3\n");
    return -1;
  }
  if (a->slot_aligned) {
    if (a->carrier_prb <= 0 || a->pci < 0 || a->pci > 1007 || (a->c0_idx < 0 && nexp != 3) || a->slots < 1 ||
        a->slot_index < 0 || (a->typea_pos != 2 && a->typea_pos != 3)) {
      fprintf(stderr, "nr_sib1_file: --slot-aligned needs --carrier-prb, --pci and --coreset0-idx (or explicit geometry)\n");
      return -1;
    }
  }
  return 0;
}

/* ---------------------------------------------------------------------------------------------------
 * File access
 * ------------------------------------------------------------------------------------------------- */

typedef struct {
  FILE*    f;
  uint64_t n_total;
} filesrc_t;

static int file_open(filesrc_t* s, const char* path)
{
  s->f = fopen(path, "rb");
  if (!s->f) {
    fprintf(stderr, "nr_sib1_file: cannot open %s: %s\n", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fileno(s->f), &st) != 0) {
    return -1;
  }
  s->n_total = (uint64_t)st.st_size / sizeof(cf_t);
  return 0;
}

static double g_mix_hz = 0.0;     /* residual mixed out of every read (see main): signal * exp(-j 2 pi g_mix_hz n / srate) */
static double g_mix_srate = 0.0;
static void shift_slot(cf_t* x, uint32_t n, int64_t first_sample, double delta_hz, double srate_hz);

static int file_read(filesrc_t* s, int64_t start, cf_t* buf, size_t n)
{
  if (start < 0 || (uint64_t)start + n > s->n_total) {
    return -1;
  }
  if (fseeko(s->f, (off_t)start * (off_t)sizeof(cf_t), SEEK_SET) != 0) {
    return -1;
  }
  if (fread(buf, sizeof(cf_t), n, s->f) != n) {
    return -1;
  }
  if (g_mix_hz != 0.0) {
    shift_slot(buf, (uint32_t)n, start, g_mix_hz, g_mix_srate);
  }
  return 0;
}

/* ---------------------------------------------------------------------------------------------------
 * Receiver (virtual carrier) -- srsRAN ue_dl_nr plus the slot demodulator
 * ------------------------------------------------------------------------------------------------- */

static float g_corr_thr = 0.0f;   /* 0: srsRAN default */
static float g_epre_thr = -80.0f;

typedef struct {
  numerology_t          num;
  uint32_t              slot_len;
  uint32_t              V; /* virtual carrier size in RBs */
  double                f_v; /* absolute frequency of the virtual carrier centre */
  srsran_carrier_nr_t   carrier;
  srsran_coreset_t      coreset;
  srsran_pdcch_cfg_nr_t pdcch_cfg;
  srsran_dci_cfg_nr_t   dci_cfg;
  srsran_sch_hl_cfg_nr_t hl;
  srsran_ue_dl_nr_t     ue_dl;
  cf_t*                 ofdm_in_unused[SRSRAN_MAX_PORTS];
  srsran_softbuffer_rx_t sb;
  uint8_t*              data;
  srsran_dft_plan_t     plan;
  cf_t*                 fft_in;
  cf_t*                 fft_out;
  int                   ready;
} rx_t;

static void rx_free(rx_t* r)
{
  if (!r->ready) {
    return;
  }
  srsran_ue_dl_nr_free(&r->ue_dl);
  srsran_softbuffer_rx_free(&r->sb);
  srsran_dft_plan_free(&r->plan);
  free(r->ofdm_in_unused[0]);
  free(r->data);
  free(r->fft_in);
  free(r->fft_out);
  memset(r, 0, sizeof(*r));
}

/* Fill the CORESET#0 structure the way srsran_coreset_zero() does (phy_common_nr.c), for the explicit
 * geometry path. */
static void fill_coreset0(srsran_coreset_t* c, uint32_t pci, uint32_t nrb, uint32_t nsymb, uint32_t offset_rb)
{
  memset(c, 0, sizeof(*c));
  c->id = 0;
  c->dmrs_scrambling_id_present = false;
  c->duration = nsymb;
  c->offset_rb = offset_rb;
  c->mapping_type = srsran_coreset_mapping_type_interleaved;
  c->reg_bundle_size = srsran_coreset_bundle_size_n6;
  c->interleaver_size = srsran_coreset_bundle_size_n2;
  c->precoder_granularity = srsran_coreset_precoder_granularity_reg_bundle;
  c->shift_index = pci;
  for (uint32_t i = 0; i < SRSRAN_CORESET_FREQ_DOMAIN_RES_SIZE; i++) {
    c->freq_resources[i] = (i < nrb / 6);
  }
}

/* Open the receiver: carrier of V RBs at spacing mu, CORESET#0 at RB coreset_offset inside it. The caller has
 * already chosen the symbol-size convention (srsran_use_standard_symbol_size) so that
 * srsran_min_symbol_sz_rb(V) == num.sz. */
static int rx_open(rx_t* r, const numerology_t* num, uint32_t V, double f_v, uint32_t pci, const srsran_coreset_t* coreset,
                   int typea_pos, double epre_thr_dbfs)
{
  memset(r, 0, sizeof(*r));
  r->num = *num;
  r->slot_len = slot_len_samples(num);
  r->V = V;
  r->f_v = f_v;
  r->coreset = *coreset;
  r->carrier = (srsran_carrier_nr_t)SRSRAN_DEFAULT_CARRIER_NR;
  r->carrier.pci = pci;
  r->carrier.scs = num->mu == 0 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  r->carrier.nof_prb = V;
  r->carrier.dl_center_frequency_hz = f_v;

  if (srsran_min_symbol_sz_rb(V) != num->sz) {
    fprintf(stderr, "nr_sib1_file: internal: symbol size for %u RB is %u, wanted %u\n", V, srsran_min_symbol_sz_rb(V), num->sz);
    return -1;
  }
  r->ofdm_in_unused[0] = srsran_vec_cf_malloc(num->sz * 15 + 64);
  r->data = srsran_vec_u8_malloc(SRSRAN_SLOT_MAX_NOF_BITS_NR);
  r->fft_in = srsran_vec_cf_malloc(num->sz);
  r->fft_out = srsran_vec_cf_malloc(num->sz);
  if (!r->ofdm_in_unused[0] || !r->data || !r->fft_in || !r->fft_out) {
    return -1;
  }
  if (srsran_dft_plan_c(&r->plan, (int)num->sz, SRSRAN_DFT_FORWARD) < SRSRAN_SUCCESS) {
    return -1;
  }
  if (srsran_softbuffer_rx_init_guru(&r->sb, SRSRAN_SCH_NR_MAX_NOF_CB_LDPC, SRSRAN_LDPC_MAX_LEN_ENCODED_CB) < SRSRAN_SUCCESS) {
    return -1;
  }

  srsran_ue_dl_nr_args_t args = {};
  args.nof_rx_antennas = 1;
  args.pdsch.sch.disable_simd = false;
  args.pdsch.sch.decoder_use_flooded = false;
  args.pdsch.measure_evm = true;
  args.pdcch.disable_simd = false;
  args.pdcch.measure_evm = true;
  args.nof_max_prb = V;
  args.pdcch_dmrs_epre_thr = (float)epre_thr_dbfs;
  args.pdcch_dmrs_corr_thr = g_corr_thr;
  g_epre_thr = (float)epre_thr_dbfs;
  if (srsran_ue_dl_nr_init(&r->ue_dl, r->ofdm_in_unused, &args)) {
    return -1;
  }
  r->ready = 1;
  if (srsran_ue_dl_nr_set_carrier(&r->ue_dl, &r->carrier)) {
    return -1;
  }

  /* DCI sizes: format 1_0 in a common search space takes its frequency field from the CORESET#0 size. */
  uint32_t c0bw = srsran_coreset_get_bw(&r->coreset);
  r->dci_cfg.bwp_dl_initial_bw = c0bw;
  r->dci_cfg.bwp_ul_initial_bw = c0bw;
  r->dci_cfg.bwp_dl_active_bw = c0bw;
  r->dci_cfg.bwp_ul_active_bw = c0bw;
  r->dci_cfg.coreset0_bw = c0bw;
  r->dci_cfg.monitor_common_0_0 = true;
  r->dci_cfg.monitor_0_0_and_1_0 = true;

  r->pdcch_cfg.coreset[0] = r->coreset;
  r->pdcch_cfg.coreset_present[0] = true;
  srsran_search_space_t* ss = &r->pdcch_cfg.search_space[0];
  r->pdcch_cfg.search_space_present[0] = true;
  ss->id = 0;
  ss->coreset_id = 0;
  ss->type = g_ss_type;
  /* SI-RNTI is only ever carried by DCI format 1_0; 0_0 is not searched. */
  ss->formats[0] = srsran_dci_format_nr_1_0;
  ss->nof_formats = 1;
  for (uint32_t L = 0; L < SRSRAN_SEARCH_SPACE_NOF_AGGREGATION_LEVELS_NR; L++) {
    ss->nof_candidates[L] = srsran_pdcch_nr_max_candidates_coreset(&r->coreset, L);
  }
  if (srsran_ue_dl_nr_set_pdcch_config(&r->ue_dl, &r->pdcch_cfg, &r->dci_cfg)) {
    return -1;
  }
  r->hl.typeA_pos = typea_pos == 3 ? srsran_dmrs_sch_typeA_pos_3 : srsran_dmrs_sch_typeA_pos_2;
  return 0;
}

/* Demodulate one slot (slot_len samples, already frequency-shifted/CFO-corrected so that the virtual carrier
 * is centred) into ue_dl.sf_symbols[0], then run srsRAN's PDCCH DMRS estimator on it.
 *
 * Per symbol: window of num.sz samples starting FFT_WINDOW_OFFSET*CP early, FFT with no scaling (ue_dl_nr's own
 * OFDM is configured with normalize=false, so the PDCCH EPRE thresholds are in these units), the early-window phase ramp undone, and the TS 38.211 clause 5.4 phase compensation
 * exp(+j 2 pi f_v t_l) with t_l the time of the start of the symbol's useful part from the slot start. The
 * grid index is k = bin offset + nof_re/2, with the lowest subcarrier at -6*V*scs relative to f_v. */
static void demod_slot(rx_t* r, const cf_t* x, uint32_t slot_idx_in_frame, double srate_hz)
{
  const uint32_t sz = r->num.sz;
  const uint32_t nof_re = r->V * SRSRAN_NRE;
  const uint32_t slot_in_sf = slot_idx_in_frame % (1U << r->num.mu);
  cf_t* grid = r->ue_dl.sf_symbols[0];
  uint64_t pos = 0;
  for (uint32_t j = 0; j < SRSRAN_NSYMB_PER_SLOT_NR; j++) {
    uint32_t g = slot_in_sf * SRSRAN_NSYMB_PER_SLOT_NR + j;
    uint32_t cp = cp_len_g(&r->num, g);
    uint32_t d = (uint32_t)lround(FFT_WINDOW_OFFSET * (double)(sz * CP_NORMAL_NUM / CP_DEN));
    if (d > cp) {
      d = cp;
    }
    uint64_t data_start = pos + cp;
    memcpy(r->fft_in, x + (data_start - d), sizeof(cf_t) * sz);
    srsran_dft_run_c(&r->plan, r->fft_in, r->fft_out);
    double ph = 2.0 * M_PI * fmod(r->f_v * (double)data_start / srate_hz, 1.0);
    cf_t comp = (cf_t)cexp(I * ph); /* unnormalised, like ue_dl_nr's OFDM (cfg.normalize is false) */
    cf_t* out = grid + (size_t)j * nof_re;
    for (uint32_t k = 0; k < nof_re; k++) {
      int32_t m = (int32_t)k - (int32_t)(nof_re / 2);
      uint32_t bin = m < 0 ? (uint32_t)((int32_t)sz + m) : (uint32_t)m;
      double wph = 2.0 * M_PI * (double)m * (double)d / (double)sz; /* undo the early window */
      out[k] = r->fft_out[bin] * comp * (cf_t)cexp(I * wph);
    }
    pos = data_start + sz;
  }
  srsran_slot_cfg_t slot = {};
  slot.idx = slot_idx_in_frame;
  srsran_dmrs_pdcch_estimate(&r->ue_dl.dmrs_pdcch[0], &slot, grid);
}

/* ---------------------------------------------------------------------------------------------------
 * Results
 * ------------------------------------------------------------------------------------------------- */

typedef struct {
  uint8_t* bytes;
  uint32_t len;
  uint64_t count;
  int64_t  first_sfn;
  uint32_t first_slot;
  uint32_t sii;
  int      parity;
} tb_t;

typedef struct {
  uint64_t slots_searched;
  uint64_t slots_skipped_eof;
  uint64_t dci_crc_pass_candidates; /* PDCCH candidates whose CRC passed (incl. several candidates for one DCI) */
  uint64_t dci_found;               /* distinct DCI messages returned by the blind search */
  uint64_t grant_invalid;
  uint64_t pdsch_crc_pass;
  uint64_t pdsch_crc_fail;
  uint64_t pdsch_decode_error;
  uint64_t pdsch_all_zero;
  uint64_t dci_events_printed;
  tb_t     tbs[MAX_DISTINCT_TB];
  uint32_t n_tbs;
  uint64_t tbs_dropped;
  /* PDCCH candidate gating, classified from srsRAN's own per-candidate info (ue_dl.pdcch_info[]) with the same tests
   * in the same order as ue_dl_nr.c ue_dl_nr_find_dci_ncce(); srsRAN keeps no counters of its own. */
  uint64_t cand_examined, cand_invalid, cand_skip_epre, cand_skip_corr, cand_polar_decoded;
  uint64_t stats_dropped;
  float*   st_corr;
  float*   st_epre;
  uint64_t st_n, st_epre_n;
} results_t;

static void record_tb(results_t* res, const uint8_t* b, uint32_t len, int64_t sfn, uint32_t slot, uint32_t sii, int parity)
{
  for (uint32_t i = 0; i < res->n_tbs; i++) {
    if (res->tbs[i].len == len && memcmp(res->tbs[i].bytes, b, len) == 0) {
      res->tbs[i].count++;
      return;
    }
  }
  if (res->n_tbs >= MAX_DISTINCT_TB) {
    res->tbs_dropped++;
    return;
  }
  tb_t* t = &res->tbs[res->n_tbs++];
  t->bytes = malloc(len);
  memcpy(t->bytes, b, len);
  t->len = len;
  t->count = 1;
  t->first_sfn = sfn;
  t->first_slot = slot;
  t->sii = sii;
  t->parity = parity;
}

/* Blind-search one already-demodulated slot and decode any PDSCH. sfn < 0: unknown. */
static void search_slot(rx_t* r, uint32_t slot_idx, int64_t sfn, int parity, results_t* res)
{
  srsran_slot_cfg_t slot = {};
  slot.idx = slot_idx;
  srsran_dci_dl_nr_t dcis[SRSRAN_MAX_DCI_MSG_NR];
  memset(dcis, 0, sizeof(dcis));
  int n = srsran_ue_dl_nr_find_dl_dci(&r->ue_dl, &slot, g_rnti, g_rnti_type, dcis, SRSRAN_MAX_DCI_MSG_NR);
  res->slots_searched++;
  if (n < 0) {
    fprintf(stderr, "nr_sib1_file: blind search error at slot %u\n", slot_idx);
    return;
  }
  uint32_t first_pass = UINT32_MAX;
  const float corr_thr_eff = isnormal(g_corr_thr) ? g_corr_thr : SRSRAN_PDCCH_CORR_DEFAULT_THR;
  for (uint32_t i = 0; i < r->ue_dl.pdcch_info_count; i++) {
    const srsran_dmrs_pdcch_measure_t* mm = &r->ue_dl.pdcch_info[i].measure;
    res->cand_examined++;
    if (!isnormal(mm->norm_corr)) res->cand_invalid++;
    else if (mm->epre_dBfs < g_epre_thr) res->cand_skip_epre++;
    else if (mm->norm_corr < corr_thr_eff) res->cand_skip_corr++;
    else res->cand_polar_decoded++;
    if (res->st_n < STATS_MAX) {
      res->st_corr[res->st_n++] = mm->norm_corr;
      if (isfinite(mm->epre_dBfs)) res->st_epre[res->st_epre_n++] = mm->epre_dBfs;
    } else {
      res->stats_dropped++;
    }
    if (r->ue_dl.pdcch_info[i].result.crc) {
      res->dci_crc_pass_candidates++;
      if (first_pass == UINT32_MAX) {
        first_pass = i;
      }
    }
  }
  for (int i = 0; i < n; i++) {
    res->dci_found++;
    char dstr[1024] = {};
    srsran_dci_dl_nr_to_str(&r->ue_dl.dci, &dcis[i], dstr, (uint32_t)sizeof(dstr));
    srsran_sch_cfg_nr_t pdsch_cfg = {};
    const char* outcome = "grant_invalid";
    uint32_t tbs_bytes = 0;
    float evm = NAN;
    int crc = 0;
    if (srsran_ra_dl_dci_to_grant_nr(&r->carrier, &slot, &r->hl, &dcis[i], &pdsch_cfg, &pdsch_cfg.grant) < SRSRAN_SUCCESS) {
      res->grant_invalid++;
    } else {
      /* srsran_ra_dl_dci_to_grant_nr() fills the DMRS configuration (type, additional position, length, reference point) but leaves
       * dmrs.typeA_pos at its zero default (pos2); the MIB's dmrs-TypeA-Position has to be carried over here. (Found by the MATLAB
       * oracle: with pos3 every PDSCH decode errored. Reference vector and synthetic cells both use pos2.) */
      pdsch_cfg.dmrs.typeA_pos = r->hl.typeA_pos;
      tbs_bytes = pdsch_cfg.grant.tb[0].tbs / 8;
      srsran_softbuffer_rx_reset(&r->sb); /* never combine different transmissions */
      pdsch_cfg.grant.tb[0].softbuffer.rx = &r->sb;
      srsran_pdsch_res_nr_t pr = {};
      pr.tb[0].payload = r->data;
      if (srsran_ue_dl_nr_decode_pdsch(&r->ue_dl, &slot, &pdsch_cfg, &pr) < SRSRAN_SUCCESS) {
        res->pdsch_decode_error++;
        outcome = "pdsch_error";
      } else {
        evm = pr.evm[0];
        if (!pr.tb[0].crc) {
          res->pdsch_crc_fail++;
          outcome = "pdsch_crc_fail";
        } else {
          crc = 1;
          bool all_zero = true;
          for (uint32_t b = 0; b < tbs_bytes; b++) {
            if (r->data[b]) { all_zero = false; break; }
          }
          if (all_zero) {
            res->pdsch_all_zero++;
            outcome = "pdsch_crc_ok_all_zero";
          } else {
            res->pdsch_crc_pass++;
            outcome = "pdsch_crc_ok";
            record_tb(res, r->data, tbs_bytes, sfn, slot_idx, dcis[i].sii, parity);
          }
        }
      }
    }
    if (res->dci_events_printed < DCI_EVENT_LIMIT) {
      res->dci_events_printed++;
      printf("{\"event\":\"dci\",\"parity\":%d,\"slot\":%u", parity, slot_idx);
      if (sfn >= 0) printf(",\"sfn\":%" PRId64, sfn); else printf(",\"sfn\":null");
      printf(",\"sii\":%u,\"mcs\":%u,\"rv\":%u,\"freq_alloc\":%u,\"time_alloc\":%u,\"tbs_bytes\":%u,\"outcome\":\"%s\"",
             dcis[i].sii, dcis[i].mcs, dcis[i].rv, dcis[i].freq_domain_assigment, dcis[i].time_domain_assigment,
             tbs_bytes, outcome);
      json_float("pdsch_evm", evm);
      if (first_pass != UINT32_MAX) {
        const srsran_ue_dl_nr_pdcch_info_t* pi = &r->ue_dl.pdcch_info[first_pass];
        printf(",\"pdcch_aggregation_level\":%u,\"pdcch_ncce\":%u", pi->dci_ctx.location.L, pi->dci_ctx.location.ncce);
        json_float("pdcch_dmrs_norm_corr", pi->measure.norm_corr);
        json_float("pdcch_dmrs_rsrp_dbfs", pi->measure.rsrp_dBfs);
      }
      printf(",\"srsran_dci\":");
      json_string(dstr);
      if (crc) json_hex("payload_hex", r->data, tbs_bytes);
      printf("}\n");
      fflush(stdout);
    }
  }
}

/* ---------------------------------------------------------------------------------------------------
 * Frequency shift + CFO for one slot of raw samples
 * ------------------------------------------------------------------------------------------------- */

static void shift_slot(cf_t* x, uint32_t n, int64_t first_sample, double delta_hz, double srate_hz)
{
  double ph0 = -2.0 * M_PI * fmod(delta_hz * (double)first_sample / srate_hz, 1.0);
  double w = -2.0 * M_PI * delta_hz / srate_hz;
  double complex rot = cexp(I * w);
  double complex p = cexp(I * ph0);
  for (uint32_t i = 0; i < n; i++) {
    x[i] = (cf_t)((double complex)x[i] * p);
    p *= rot;
  }
}

/* ---------------------------------------------------------------------------------------------------
 * Summary / status
 * ------------------------------------------------------------------------------------------------- */

static void print_tbs(const results_t* res)
{
  for (uint32_t i = 0; i < res->n_tbs; i++) {
    const tb_t* t = &res->tbs[i];
    printf("{\"event\":\"tb\",\"index\":%u,\"tbs_bytes\":%u,\"occurrences\":%" PRIu64 ",\"first_slot\":%u,\"sii\":%u,\"parity\":%d",
           i, t->len, t->count, t->first_slot, t->sii, t->parity);
    if (t->first_sfn >= 0) printf(",\"first_sfn\":%" PRId64, t->first_sfn); else printf(",\"first_sfn\":null");
    json_hex("payload_hex", t->bytes, t->len);
    printf("}\n");
  }
}

static int cmpf(const void* a, const void* b)
{
  float x = *(const float*)a, y = *(const float*)b;
  return x < y ? -1 : (x > y);
}

/* "<name>_max / _p99 / _median" over all examined candidates (null when none); sorts v in place */
static void summary_dist(const char* name, float* v, uint64_t n, uint64_t dropped)
{
  char key[64];
  double mx = NAN, p99 = NAN, med = NAN;
  if (n > 0 && v) {
    qsort(v, n, sizeof(float), cmpf);
    mx = v[n - 1];
    p99 = v[(uint64_t)floor(0.99 * (double)(n - 1))];
    med = v[(n - 1) / 2];
  }
  snprintf(key, sizeof(key), "%s_max", name);
  json_float(key, mx);
  snprintf(key, sizeof(key), "%s_p99", name);
  json_float(key, p99);
  snprintf(key, sizeof(key), "%s_median", name);
  json_float(key, med);
  (void)dropped;
}

static void print_summary(const char* status, const results_t* res, double t0, uint64_t mib_windows_crc_ok, const char* detail)
{
  printf("{\"event\":\"summary\",\"status\":\"%s\"", status);
  printf(",\"slots_searched\":%" PRIu64 ",\"slots_skipped_eof\":%" PRIu64, res->slots_searched, res->slots_skipped_eof);
  printf(",\"dci_crc_pass_candidates\":%" PRIu64 ",\"dci_found\":%" PRIu64 ",\"grant_invalid\":%" PRIu64,
         res->dci_crc_pass_candidates, res->dci_found, res->grant_invalid);
  printf(",\"pdsch_crc_pass\":%" PRIu64 ",\"pdsch_crc_fail\":%" PRIu64 ",\"pdsch_decode_error\":%" PRIu64
         ",\"pdsch_crc_ok_all_zero\":%" PRIu64,
         res->pdsch_crc_pass, res->pdsch_crc_fail, res->pdsch_decode_error, res->pdsch_all_zero);
  printf(",\"distinct_tbs\":%u,\"tbs_dropped\":%" PRIu64 ",\"mib_windows_crc_ok\":%" PRIu64, res->n_tbs, res->tbs_dropped,
         mib_windows_crc_ok);
  /* Optional PDCCH candidate gating and measurement distributions. */
  printf(",\"pdcch_candidates_examined\":%" PRIu64 ",\"pdcch_skipped_invalid_measure\":%" PRIu64 ",\"pdcch_skipped_epre\":%" PRIu64
         ",\"pdcch_skipped_corr\":%" PRIu64 ",\"pdcch_polar_decoded\":%" PRIu64 ",\"pdcch_crc_passed\":%" PRIu64,
         res->cand_examined, res->cand_invalid, res->cand_skip_epre, res->cand_skip_corr, res->cand_polar_decoded,
         res->dci_crc_pass_candidates);
  json_float("pdcch_corr_thr_effective", isnormal(g_corr_thr) ? g_corr_thr : SRSRAN_PDCCH_CORR_DEFAULT_THR);
  json_float("pdcch_epre_thr_dbfs", g_epre_thr);
  summary_dist("norm_corr", res->st_corr, res->st_n, res->stats_dropped);
  summary_dist("epre_dbfs", res->st_epre, res->st_epre_n, res->stats_dropped);
  json_float("elapsed_s", now_s() - t0);
  printf(",\"detail\":");
  json_string(detail ? detail : "");
  printf("}\n");
  fflush(stdout);
}

/* ---------------------------------------------------------------------------------------------------
 * CORESET#0 geometry
 * ------------------------------------------------------------------------------------------------- */

typedef struct {
  int      from_table; /* 1: srsRAN tables 13-1..13-3, 0: explicit */
  uint32_t nrb, nsymb, offset_rb;
} c0_geometry_t;

static int c0_from_table(uint32_t pci, int ssb_khz, int pdcch_khz, uint32_t idx, c0_geometry_t* g)
{
  srsran_subcarrier_spacing_t sb = ssb_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  srsran_subcarrier_spacing_t pd = pdcch_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  srsran_coreset_t c;
  memset(&c, 0, sizeof(c));
  int rc = srsran_coreset_zero(pci, 0, sb, pd, idx, &c);
  if (rc != SRSRAN_SUCCESS) {
    return -1;
  }
  int off = srsran_coreset0_ssb_offset(idx, sb, pd);
  if (off < 0) {
    return -1;
  }
  g->from_table = 1;
  g->nrb = srsran_coreset_get_bw(&c);
  g->nsymb = c.duration;
  g->offset_rb = (uint32_t)off;
  return 0;
}

/* CORESET#0 lowest-RB frequency from the SSB.
 *
 *   ssb_low    = ssb_hz - 120 * scs_ssb                 (lowest SSB subcarrier; same convention as
 *                                                         srsran_coreset_zero(), phy_common_nr.c, which removes
 *                                                         SRSRAN_SSB_BW_SUBC/2 subcarriers from the SSB centre)
 *   crb0       = ssb_low - k_SSB * 15 kHz               (subcarrier 0 of the common RB that k_SSB is relative to,
 *                                                         TS 38.211 clause 7.4.3.1; FR1: 15 kHz units)
 *   rb_ssb     = the RB (CORESET numerology) of the grid containing ssb_low, i.e. the "common RB overlapping with
 *                the first RB of the SS/PBCH block" of TS 38.213 clause 13: floor((ssb_low - grid)/(12 scs_p)).
 *   coreset_lo = grid + (rb_ssb - offset_rb) * 12 * scs_p
 *
 * srsRAN does the same in srsran_coreset_zero() with the pointA-relative form
 * floor((ssb_low - pointA)/(12 scs_p)) - offset_rb; both agree when the grid origin is a CRB boundary of the
 * CORESET numerology. Only the 15 kHz CRB grid is tied to k_SSB; for a 30 kHz CORESET numerology the 30 kHz RB
 * boundary is either that same boundary (parity 0) or 180 kHz above it (parity 1) depending on the parity of
 * offsetToPointA, which is not in the MIB -- both are tried (place_coreset's `parity`). TODO(spec): TS 38.213
 * clause 13 and TS 38.211 clauses 4.4.4.2 / 7.4.3.1 are not in the repository; the formula follows srsRAN's
 * implementation and the operator's statement of k_SSB. */
static double place_coreset(double ssb_hz, int ssb_khz, uint32_t kssb, int pdcch_khz, uint32_t offset_rb, int parity)
{
  double ssb_low = ssb_hz - 120.0 * ssb_khz * 1000.0;
  double crb0 = ssb_low - (double)kssb * KSSB_UNIT_HZ;
  double rb_hz = 12.0 * pdcch_khz * 1000.0;
  double grid = crb0 + (parity ? PARITY_STEP_HZ : 0.0);
  double n = floor((ssb_low - grid) / rb_hz + 1e-9);
  return grid + (n - (double)offset_rb) * rb_hz;
}

static int sym_size_for(double srate_hz, int scs_khz, uint32_t* sz)
{
  double r = srate_hz / (scs_khz * 1000.0);
  if (fabs(r - round(r)) > 1e-6 || r < 128 || r > 4096) {
    return -1;
  }
  uint32_t s = (uint32_t)round(r);
  static const uint32_t ok[] = {128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
  for (size_t i = 0; i < sizeof(ok) / sizeof(ok[0]); i++) {
    if (ok[i] == s) {
      if (s % CP_DEN != 0) return -1;
      *sz = s;
      return 0;
    }
  }
  return -1;
}

/* Smallest V >= ncore for which srsRAN's symbol size equals sz, trying srsRAN's "standard" table first. */
static int pick_virtual_prb(uint32_t sz, uint32_t ncore, uint32_t* V)
{
  for (int pass = 0; pass < 2; pass++) {
    srsran_use_standard_symbol_size(pass == 0);
    for (uint32_t v = ncore; v * SRSRAN_NRE < sz; v++) {
      if (srsran_min_symbol_sz_rb(v) == sz) {
        *V = v;
        return 0;
      }
    }
  }
  return -1;
}

/* Self-check of the integer CP layout against srsRAN's float srsran_symbol_offset_s (used by its SSB code). */
static void check_layout(const numerology_t* n, double srate_hz)
{
  srsran_subcarrier_spacing_t s = n->mu == 0 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  double worst = 0.0;
  for (uint32_t l = 0; l < 2 * SRSRAN_NSYMB_PER_SLOT_NR; l++) {
    double a = (double)symbol_start_g(n, l);
    double b = (double)srsran_symbol_offset_s(l, s) * srate_hz;
    worst = fmax(worst, fabs(a - b));
  }
  if (worst > 0.6) {
    fprintf(stderr, "nr_sib1_file: WARNING: symbol layout differs from srsran_symbol_offset_s by %.2f samples\n", worst);
  } else if (get_srsran_verbose_level() > 0) {
    fprintf(stderr, "nr_sib1_file: symbol layout agrees with srsran_symbol_offset_s (worst %.3f samples)\n", worst);
  }
}

/* ---------------------------------------------------------------------------------------------------
 * main
 * ------------------------------------------------------------------------------------------------- */

static void print_start(const args_t* a, uint64_t total, double mix_residual_hz)
{
  printf("{\"event\":\"start\",\"tool\":\"nr_sib1_file\",\"schema_version\":%d,\"mode\":\"%s\",\"file\":", SCHEMA_VERSION,
         a->slot_aligned ? "slot_aligned" : "search");
  json_string(a->file);
  printf(",\"sample_rate_hz\":%.9g,\"capture_centre_hz\":%.9g,\"ssb_hz\":%.9g,\"ssb_scs_khz\":%d,\"pattern\":\"%s\",\"duplex\":\"%s\"",
         a->srate_hz, a->centre_hz, a->ssb_hz, a->ssb_scs_khz, a->pattern_s, a->duplex_s);
  printf(",\"file_samples\":%" PRIu64 ",\"max_frames\":%ld,\"first_symbol_assumed\":0,\"mux_pattern_assumed\":1", total, a->max_frames);
  if (mix_residual_hz != 0.0) {
    /* additive, only when a residual was applied */
    json_float("mix_residual_hz", mix_residual_hz);
  }
  printf("}\n");
  fflush(stdout);
}

static void print_coreset0(const char* source, const c0_geometry_t* g, int ssb_khz, int pdcch_khz, int parity, uint32_t V,
                           double f_v, uint32_t sz, uint32_t offset_v, double coreset_lo_hz, int kssb)
{
  printf("{\"event\":\"coreset0\",\"source\":\"%s\",\"n_rb\":%u,\"n_symb\":%u,\"offset_rb\":%u,\"ssb_scs_khz\":%d,"
         "\"pdcch_scs_khz\":%d,\"first_symbol_assumed\":0,\"parity\":%d,\"virtual_carrier_prb\":%u,\"symbol_size\":%u,"
         "\"coreset_offset_in_virtual_carrier_rb\":%u",
         source, g->nrb, g->nsymb, g->offset_rb, ssb_khz, pdcch_khz, parity, V, sz, offset_v);
  json_float("virtual_carrier_centre_hz", f_v);
  json_float("coreset_lowest_rb_hz", coreset_lo_hz);
  if (kssb >= 0) printf(",\"k_ssb\":%d", kssb); else printf(",\"k_ssb\":null");
  printf("}\n");
  fflush(stdout);
}

static int run_slot_aligned(const args_t* a, filesrc_t* fs, double t0)
{
  results_t res;
  memset(&res, 0, sizeof(res));
  res.st_corr = malloc(STATS_MAX * sizeof(float));
  res.st_epre = malloc(STATS_MAX * sizeof(float));
  int pd_khz = a->pdcch_scs_khz ? a->pdcch_scs_khz : a->ssb_scs_khz;
  numerology_t num;
  num.mu = pd_khz == 15 ? 0 : 1;
  if (sym_size_for(a->srate_hz, pd_khz, &num.sz) < 0) {
    print_summary("unsupported_sample_rate", &res, t0, 0, "sample rate / PDCCH SCS is not a valid FFT size");
    return 0;
  }
  uint32_t V = (uint32_t)a->carrier_prb;
  srsran_use_standard_symbol_size(true);
  if (srsran_min_symbol_sz_rb(V) != num.sz) {
    srsran_use_standard_symbol_size(false);
    if (srsran_min_symbol_sz_rb(V) != num.sz) {
      print_summary("unsupported_sample_rate", &res, t0, 0, "carrier PRB count does not map to the file rate's FFT size");
      return 0;
    }
  }
  check_layout(&num, a->srate_hz);
  srsran_subcarrier_spacing_t sb = a->ssb_scs_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  srsran_subcarrier_spacing_t pd = pd_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  /* ue_dl_nr_file_test.cc: pointA = centre - nof_prb*12*scs/2; ssb offset = ssb_hz - pointA (integer Hz). */
  double   pointA = a->centre_hz - (double)V * SRSRAN_NRE * (pd_khz * 1000.0) / 2.0;
  uint32_t ssb_pointA_off = a->ssb_hz > pointA ? (uint32_t)(a->ssb_hz - pointA) : 0;
  srsran_coreset_t coreset;
  c0_geometry_t    g;
  memset(&g, 0, sizeof(g));
  if (a->c0_idx >= 0) {
    if (srsran_coreset_zero((uint32_t)a->pci, ssb_pointA_off, sb, pd, (uint32_t)a->c0_idx, &coreset) != SRSRAN_SUCCESS) {
      print_summary("unsupported_coreset0_table", &res, t0, 0, "srsran_coreset_zero has no usable row for this index and SCS pair");
      return 0;
    }
    g.from_table = 1;
    g.nrb = srsran_coreset_get_bw(&coreset);
    g.nsymb = coreset.duration;
    g.offset_rb = (uint32_t)srsran_coreset0_ssb_offset((uint32_t)a->c0_idx, sb, pd);
  } else {
    /* the same arithmetic as srsran_coreset_zero() with an explicit row */
    uint32_t half = (uint32_t)(a->ssb_scs_khz * 1000U) * (SRSRAN_SSB_BW_SUBC / 2U);
    uint32_t off = ssb_pointA_off > half ? ssb_pointA_off - half : 0;
    uint32_t rb = off / (SRSRAN_NRE * (uint32_t)(pd_khz * 1000U));
    uint32_t cs_off = rb > (uint32_t)a->c0_offset_rb ? rb - (uint32_t)a->c0_offset_rb : 0;
    fill_coreset0(&coreset, (uint32_t)a->pci, (uint32_t)a->c0_nrb, (uint32_t)a->c0_nsymb, cs_off);
    g.nrb = (uint32_t)a->c0_nrb;
    g.nsymb = (uint32_t)a->c0_nsymb;
    g.offset_rb = (uint32_t)a->c0_offset_rb;
  }
  if (coreset.offset_rb + g.nrb > V) {
    print_summary("coreset_outside_capture", &res, t0, 0, "CORESET#0 does not fit inside the carrier");
    return 0;
  }
  print_coreset0(g.from_table ? "srsran_table" : "explicit", &g, a->ssb_scs_khz, pd_khz, 0, V, a->centre_hz, num.sz,
                 coreset.offset_rb, NAN, -1);
  rx_t rx;
  if (rx_open(&rx, &num, V, a->centre_hz, (uint32_t)a->pci, &coreset, a->typea_pos, a->epre_thr_dbfs) < 0) {
    rx_free(&rx);
    fprintf(stderr, "nr_sib1_file: receiver initialisation failed\n");
    return EXIT_IO;
  }
  cf_t* buf = srsran_vec_cf_malloc(rx.slot_len);
  uint32_t spf = 10U << num.mu;
  for (long s = 0; s < a->slots; s++) {
    if (file_read(fs, (int64_t)s * rx.slot_len, buf, rx.slot_len) < 0) {
      res.slots_skipped_eof++;
      break;
    }
    uint32_t slot_idx = (uint32_t)((a->slot_index + s) % spf);
    demod_slot(&rx, buf, slot_idx, a->srate_hz);
    search_slot(&rx, slot_idx, -1, 0, &res);
  }
  print_tbs(&res);
  const char* st = res.pdsch_crc_pass ? "decoded" : (res.dci_found ? "dci_only" : (res.slots_searched ? "mib_only" : "no_slots"));
  print_summary(st, &res, t0, 0, "slot-aligned mode: no SSB/MIB was searched, so status mib_only means 'no DCI found'");
  free(buf);
  rx_free(&rx);
  return 0;
}


static int cmpd(const void* a, const void* b)
{
  double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : (x > y);
}

typedef struct {
  int      ok;
  uint64_t windows, detections, inliers;
  double   slope;          /* samples of PSS arrival per sample elapsed (dimensionless, 1e-6 = 1 ppm) */
  double   sigma_samples;  /* residual scatter of the fit */
  double   walk_samples;   /* slope * file length */
  double   anchor, icpt;   /* the model PSS time is anchor + k*period + icpt + slope*(t-anchor) */
} track_t;

/* --timing-track: sample-clock drift model from the locked PCI's own CSI/PSS detections.
 * Every 25 ms window of the file goes through srsran_ssb_csi_search (srsRAN); a detection of the locked PCI at time t
 * (window start + meas.delay_us) gives d = t - anchor reduced modulo the SSB period (20 ms) to a residual r. Detections whose r is
 * further than TRACK_OUTLIER_S from the median r are other candidates/noise and are dropped; r is fitted with a line in d
 * (iterated 3-sigma clipping). Only the slope is used. */
static void fit_track(filesrc_t* fs, const args_t* a, uint32_t win, uint32_t nid, double anchor, srsran_subcarrier_spacing_t sb, track_t* tr)
{
  memset(tr, 0, sizeof(*tr));
  size_t cap = 1024, n = 0;
  double* d = malloc(sizeof(double) * cap);
  cf_t* wb = srsran_vec_cf_malloc(win);
  srsran_ssb_t ssb = {};
  srsran_ssb_args_t sa = {};
  sa.enable_search = true;
  sa.enable_decode = true;
  srsran_ssb_cfg_t c = {};
  c.srate_hz = a->srate_hz; c.center_freq_hz = a->centre_hz; c.ssb_freq_hz = a->ssb_hz; c.scs = sb; c.pattern = a->pattern; c.duplex_mode = a->duplex;
  if (!d || !wb || srsran_ssb_init(&ssb, &sa) < SRSRAN_SUCCESS || srsran_ssb_set_cfg(&ssb, &c) < SRSRAN_SUCCESS) {
    free(d); free(wb);
    return;
  }
  for (long w = 0;; w++) {
    if (file_read(fs, (int64_t)w * win, wb, win) < 0) break;
    tr->windows++;
    uint32_t id = 0;
    srsran_csi_trs_measurements_t m = {};
    if (srsran_ssb_csi_search(&ssb, wb, win, &id, &m) < SRSRAN_SUCCESS || id != nid) continue;
    if (n == cap) { cap *= 2; d = realloc(d, sizeof(double) * cap); }
    d[n++] = (double)w * win + (double)m.delay_us * 1e-6 * a->srate_hz;
  }
  if (isnan(anchor) && n > 0) anchor = d[0];
  for (size_t i = 0; i < n; i++) d[i] -= anchor;
  tr->anchor = anchor;
  srsran_ssb_free(&ssb);
  free(wb);
  tr->detections = n;
  if (n < TRACK_MIN_INLIERS) { free(d); return; }
  const double per = SSB_PERIOD_S * a->srate_hz;
  double* r = malloc(sizeof(double) * n);
  double* tmp = malloc(sizeof(double) * n);
  for (size_t i = 0; i < n; i++) { r[i] = d[i] - round(d[i] / per) * per; tmp[i] = r[i]; }
  qsort(tmp, n, sizeof(double), cmpd);
  const double med = tmp[n / 2];
  free(tmp);
  char* m = calloc(n, 1);
  size_t cnt = 0;
  for (size_t i = 0; i < n; i++) if (fabs(r[i] - med) < TRACK_OUTLIER_S * a->srate_hz) { m[i] = 1; cnt++; }
  double slope = 0, icpt = 0, sd = 0;
  for (int it = 0; it < 10 && cnt >= TRACK_MIN_INLIERS; it++) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < n; i++) if (m[i]) { sx += d[i]; sy += r[i]; sxx += d[i] * d[i]; sxy += d[i] * r[i]; }
    double den = (double)cnt * sxx - sx * sx;
    if (den == 0) break;
    slope = ((double)cnt * sxy - sx * sy) / den;
    icpt = (sy - slope * sx) / (double)cnt;
    double ss = 0;
    for (size_t i = 0; i < n; i++) if (m[i]) { double e = r[i] - (slope * d[i] + icpt); ss += e * e; }
    sd = sqrt(ss / (double)cnt);
    size_t nc = 0;
    int changed = 0;
    for (size_t i = 0; i < n; i++) {
      char k = fabs(r[i] - med) < TRACK_OUTLIER_S * a->srate_hz && fabs(r[i] - (slope * d[i] + icpt)) < 3.0 * sd + 1e-9;
      if (k != m[i]) changed = 1;
      m[i] = k; nc += k;
    }
    cnt = nc;
    if (!changed) break;
  }
  tr->inliers = cnt;
  if (cnt >= TRACK_MIN_INLIERS) {
    tr->ok = 1;
    tr->icpt = icpt;
    tr->slope = slope;
    tr->sigma_samples = sd;
    tr->walk_samples = slope * (double)fs->n_total;
  }
  free(d); free(r); free(m);
}

/* ---------------------------------------------------------------------------------------------------
 * --occasion-profile: per slot-phase PDCCH statistics (no blind search, no polar decoding)
 * ------------------------------------------------------------------------------------------------- */
#define PH_MAX 40U

typedef struct {
  float*   v;
  size_t   n, cap;
} fvec_t;

static void fvec_push(fvec_t* f, float x)
{
  if (f->n == f->cap) {
    f->cap = f->cap ? f->cap * 2 : 256;
    f->v = realloc(f->v, f->cap * sizeof(float));
  }
  f->v[f->n++] = x;
}

typedef struct {
  uint32_t nph;
  fvec_t   c8[PH_MAX], c4a[PH_MAX], c4b[PH_MAX], ep8[PH_MAX], ecs[PH_MAX], epd[PH_MAX];
  fvec_t   ecs_all, epd_all;
  fvec_t   sfn[PH_MAX];
  int      dump_phase;
} profile_t;

static float fmedian(fvec_t* f)
{
  if (!f->n) return NAN;
  float* t = malloc(f->n * sizeof(float));
  memcpy(t, f->v, f->n * sizeof(float));
  qsort(t, f->n, sizeof(float), cmpf);
  float m = t[(f->n - 1) / 2];
  free(t);
  return m;
}

static double fmean(const fvec_t* f)
{
  if (!f->n) return NAN;
  double s = 0;
  for (size_t i = 0; i < f->n; i++) s += f->v[i];
  return s / (double)f->n;
}

/* One slot already demodulated by demod_slot(): DMRS measures of the AL8 candidate at CCE 0 and the AL4 candidates at CCE 0 and 4
 * (srsran_dmrs_pdcch_get_measure, srsRAN's own), and the mean energy per resource element in the CORESET symbols over the CORESET RBs
 * and in symbols 2..13 over the first 8 RBs of the CORESET (the SIB1 PDSCH region of the reference vector). */
static void profile_slot(rx_t* r, uint32_t phase, int64_t sfn, profile_t* pr)
{
  fvec_push(&pr->sfn[phase], (float)sfn);
  static const struct { uint8_t L, ncce; } cand[3] = {{3, 0}, {2, 0}, {2, 4}};
  fvec_t* dst[3] = {&pr->c8[phase], &pr->c4a[phase], &pr->c4b[phase]};
  for (int i = 0; i < 3; i++) {
    srsran_dci_location_t loc = {};
    loc.L = cand[i].L;
    loc.ncce = cand[i].ncce;
    srsran_dmrs_pdcch_measure_t m = {};
    if (srsran_dmrs_pdcch_get_measure(&r->ue_dl.dmrs_pdcch[0], &loc, &m) < SRSRAN_SUCCESS) {
      fvec_push(dst[i], NAN);
      continue;
    }
    fvec_push(dst[i], m.norm_corr);
    if (i == 0 && isfinite(m.epre_dBfs)) fvec_push(&pr->ep8[phase], m.epre_dBfs);
  }
  const uint32_t nre = r->V * SRSRAN_NRE;
  const cf_t*    g = r->ue_dl.sf_symbols[0];
  const uint32_t rb0 = r->coreset.offset_rb;
  double ecs = 0, epd = 0;
  uint32_t ncs = 0, npd = 0;
  const uint32_t nrb = srsran_coreset_get_bw(&r->coreset);
  for (uint32_t l = 0; l < SRSRAN_NSYMB_PER_SLOT_NR; l++) {
    uint32_t k0 = rb0 * SRSRAN_NRE;
    uint32_t k1 = (l < r->coreset.duration ? rb0 + nrb : rb0 + 8) * SRSRAN_NRE;
    if (l >= r->coreset.duration && l < 2) continue;
    for (uint32_t k = k0; k < k1; k++) {
      double e = (double)crealf(g[(size_t)l * nre + k]) * crealf(g[(size_t)l * nre + k]) +
                 (double)cimagf(g[(size_t)l * nre + k]) * cimagf(g[(size_t)l * nre + k]);
      if (l < r->coreset.duration) { ecs += e; ncs++; } else { epd += e; npd++; }
    }
  }
  float fcs = ncs ? (float)(ecs / ncs) : NAN, fpd = npd ? (float)(epd / npd) : NAN;
  fvec_push(&pr->ecs[phase], fcs);
  fvec_push(&pr->epd[phase], fpd);
  fvec_push(&pr->ecs_all, fcs);
  fvec_push(&pr->epd_all, fpd);
}

static double zscore_peak(const double* x, uint32_t n, uint32_t* peak)
{
  uint32_t pk = 0;
  for (uint32_t i = 1; i < n; i++) if (x[i] > x[pk]) pk = i;
  double sum = 0, sq = 0;
  for (uint32_t i = 0; i < n; i++) if (i != pk) { sum += x[i]; sq += x[i] * x[i]; }
  double m = sum / (n - 1), sd = sqrt(fmax(sq / (n - 1) - m * m, 1e-30));
  *peak = pk;
  return (x[pk] - m) / sd;
}

static void print_profile(profile_t* pr, uint32_t pd_khz, uint32_t spf)
{
  double mc8[PH_MAX], mc4a[PH_MAX], mc4b[PH_MAX], rcs[PH_MAX], rpd[PH_MAX];
  float med_cs = fmedian(&pr->ecs_all), med_pd = fmedian(&pr->epd_all);
  printf("{\"event\":\"profile\",\"phase_definition\":\"(SFN mod 2)*%u + slot\",\"pdcch_scs_khz\":%u,\"rows\":[", spf, pd_khz);
  for (uint32_t p = 0; p < pr->nph; p++) {
    mc8[p] = fmean(&pr->c8[p]); mc4a[p] = fmean(&pr->c4a[p]); mc4b[p] = fmean(&pr->c4b[p]);
    rcs[p] = 10.0 * log10(fmean(&pr->ecs[p]) / med_cs); rpd[p] = 10.0 * log10(fmean(&pr->epd[p]) / med_pd);
    printf("%s{\"phase\":%u,\"n\":%zu", p ? "," : "", p, pr->c8[p].n);
    json_float("al8_cce0_corr_mean", mc8[p]); json_float("al8_cce0_corr_median", fmedian(&pr->c8[p]));
    json_float("al8_cce0_epre_dbfs_mean", fmean(&pr->ep8[p]));
    json_float("al4_cce0_corr_mean", mc4a[p]); json_float("al4_cce0_corr_median", fmedian(&pr->c4a[p]));
    json_float("al4_cce4_corr_mean", mc4b[p]); json_float("al4_cce4_corr_median", fmedian(&pr->c4b[p]));
    json_float("coreset_energy_rel_median_db", rcs[p]); json_float("pdsch_rb0_7_energy_rel_median_db", rpd[p]);
    printf("}");
  }
  printf("]");
  const struct { const char* name; double* x; } mt[5] = {{"al8_cce0_corr_mean", mc8}, {"al4_cce0_corr_mean", mc4a}, {"al4_cce4_corr_mean", mc4b},
                                                       {"coreset_energy_rel_median_db", rcs}, {"pdsch_rb0_7_energy_rel_median_db", rpd}};
  printf(",\"peaks\":[");
  for (int i = 0; i < 5; i++) {
    uint32_t pk = 0;
    double z = zscore_peak(mt[i].x, pr->nph, &pk);
    printf("%s{\"metric\":\"%s\",\"peak_phase\":%u", i ? "," : "", mt[i].name, pk);
    json_float("peak_value", mt[i].x[pk]);
    json_float("z_vs_other_phases", z);
    printf("}");
  }
  printf("]}\n");
  if (pr->dump_phase >= 0 && (uint32_t)pr->dump_phase < pr->nph) {
    /* every occasion of one phase: sfn and the three DMRS correlations */
    uint32_t p = (uint32_t)pr->dump_phase;
    printf("{\"event\":\"profile_occasions\",\"phase\":%u,\"rows\":[", p);
    for (size_t i = 0; i < pr->c8[p].n; i++) {
      printf("%s[%.0f,%.4f,%.4f,%.4f]", i ? "," : "", pr->sfn[p].v[i], pr->c8[p].v[i], pr->c4a[p].v[i], pr->c4b[p].v[i]);
    }
    printf("],\"columns\":[\"sfn\",\"al8_cce0_corr\",\"al4_cce0_corr\",\"al4_cce4_corr\"]}\n");
  }
  fflush(stdout);
}

/* ---------------------------------------------------------------------------------------------------
 * --force-dci / --force-phase: forced-DCI PDSCH soft combining over repeated occasions
 *
 * srsRAN's rate de-matcher (ldpc_rm.c bit_selection_rm_rx_c) ADDS each received LLR set to the soft-buffer's per-code-block buffer
 * (saturating at +-63) and sch_nr.c decodes from that buffer; srsran_softbuffer_rx_reset() zeroes it. Not resetting between
 * occasions is therefore srsRAN's own chase/IR combining -- this tool adds no decoder.
 * ------------------------------------------------------------------------------------------------- */
typedef struct {
  char     name[48];
  int      cyc[4];
  int      ncyc, align;
  srsran_softbuffer_rx_t sb;
  int      stage;                 /* 0: first set, 1: second (disjoint) set, 2: done */
  uint64_t occ_in_set, trials, passes;
  uint8_t  p1[1024], p2[1024];
  uint32_t len;
  int64_t  sfn1_first, sfn1_last, sfn2_first, sfn2_last;
  uint64_t occ1, occ2, trials1, trials2;
  int      reproduced;
} combo_t;

typedef struct {
  uint32_t f_alloc, t_alloc, vrb, mcs, rv, sii;
} fdci_t;

static int parse_fdci(const char* str, fdci_t* d)
{
  memset(d, 0, sizeof(*d));
  struct { const char* k; uint32_t* v; } f[] = {{"f_alloc=", &d->f_alloc}, {"t_alloc=", &d->t_alloc}, {"vrb=", &d->vrb},
                                               {"mcs=", &d->mcs}, {"rv=", &d->rv}, {"sii=", &d->sii}};
  int seen = 0;
  for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); i++) {
    const char* q = strstr(str, f[i].k);
    if (q) { *f[i].v = (uint32_t)strtoul(q + strlen(f[i].k), NULL, 0); seen++; }
  }
  return seen >= 1 ? 0 : -1;
}

static int combos_init(combo_t* c)
{
  static const struct { const char* n; int cyc[4]; int ncyc; int align; } h[] = {
      {"h0_rv0", {0, 0, 0, 0}, 1, 0},
      {"h1_cycle0231_align0", {0, 2, 3, 1}, 4, 0}, {"h1_cycle0231_align1", {0, 2, 3, 1}, 4, 1},
      {"h1_cycle0231_align2", {0, 2, 3, 1}, 4, 2}, {"h1_cycle0231_align3", {0, 2, 3, 1}, 4, 3},
      {"h2_cycle03_align0", {0, 3, 0, 0}, 2, 0},   {"h2_cycle03_align1", {0, 3, 0, 0}, 2, 1},
      {"h2_cycle02_align0", {0, 2, 0, 0}, 2, 0},   {"h2_cycle02_align1", {0, 2, 0, 0}, 2, 1}};
  for (int i = 0; i < 9; i++) {
    memset(&c[i], 0, sizeof(c[i]));
    snprintf(c[i].name, sizeof(c[i].name), "%s", h[i].n);
    memcpy(c[i].cyc, h[i].cyc, sizeof(h[i].cyc));
    c[i].ncyc = h[i].ncyc;
    c[i].align = h[i].align;
    if (srsran_softbuffer_rx_init_guru(&c[i].sb, SRSRAN_SCH_NR_MAX_NOF_CB_LDPC, SRSRAN_LDPC_MAX_LEN_ENCODED_CB) < SRSRAN_SUCCESS) return -1;
  }
  return 0;
}

static void forced_occasion(rx_t* r, combo_t* cb, int ncb, const fdci_t* d, uint32_t slot_idx, int64_t sfn, uint64_t k_all, uint64_t* trials_total)
{
  srsran_slot_cfg_t slot = {};
  slot.idx = slot_idx;
  for (int i = 0; i < ncb; i++) {
    combo_t* c = &cb[i];
    if (c->stage >= 2) continue;
    srsran_dci_dl_nr_t dci = {};
    dci.ctx.rnti = SI_RNTI;
    dci.ctx.rnti_type = srsran_rnti_type_si;
    dci.ctx.format = srsran_dci_format_nr_1_0;
    dci.ctx.ss_type = srsran_search_space_type_common_0;
    dci.ctx.coreset_id = 0;
    dci.ctx.coreset_start_rb = srsran_coreset_start_rb(&r->coreset);
    dci.freq_domain_assigment = d->f_alloc;
    dci.time_domain_assigment = d->t_alloc;
    dci.vrb_to_prb_mapping = d->vrb;
    dci.mcs = d->mcs;
    dci.rv = (uint32_t)c->cyc[(k_all + (uint64_t)c->align) % (uint64_t)c->ncyc];
    dci.sii = d->sii;
    dci.coreset0_bw = srsran_coreset_get_bw(&r->coreset);
    srsran_sch_cfg_nr_t cfg = {};
    if (srsran_ra_dl_dci_to_grant_nr(&r->carrier, &slot, &r->hl, &dci, &cfg, &cfg.grant) < SRSRAN_SUCCESS) continue;
    cfg.dmrs.typeA_pos = r->hl.typeA_pos;
    uint32_t tbs = cfg.grant.tb[0].tbs / 8;
    g_last_tbs_bits = cfg.grant.tb[0].tbs;
    if (tbs == 0 || tbs > sizeof(c->p1)) continue;
    if (g_force_nocombine) srsran_softbuffer_rx_reset(&c->sb);
    cfg.grant.tb[0].softbuffer.rx = &c->sb; /* NOT reset: srsRAN accumulates the LLRs of the previous occasions */
    srsran_pdsch_res_nr_t pr = {};
    pr.tb[0].payload = r->data;
    c->occ_in_set++;
    if (c->occ_in_set == 1) { if (c->stage == 0) c->sfn1_first = sfn; else c->sfn2_first = sfn; }
    if (srsran_ue_dl_nr_decode_pdsch(&r->ue_dl, &slot, &cfg, &pr) < SRSRAN_SUCCESS) continue;
    c->trials++;
    (*trials_total)++;
    if (!pr.tb[0].crc) continue;
    bool zero = true;
    for (uint32_t b = 0; b < tbs; b++) if (r->data[b]) { zero = false; break; }
    if (zero) { srsran_softbuffer_rx_reset(&c->sb); continue; }
    c->passes++;
    c->len = tbs;
    if (g_force_nocombine) {
      if (c->passes == 1) { memcpy(c->p1, r->data, tbs); c->occ1 = c->occ_in_set; c->trials1 = c->trials; c->sfn1_first = c->sfn1_last = sfn; }
      continue;
    }
    if (c->stage == 0) {
      memcpy(c->p1, r->data, tbs);
      c->occ1 = c->occ_in_set; c->trials1 = c->trials; c->sfn1_last = sfn;
    } else {
      memcpy(c->p2, r->data, tbs);
      c->occ2 = c->occ_in_set; c->trials2 = c->trials; c->sfn2_last = sfn;
      c->reproduced = memcmp(c->p1, c->p2, tbs) == 0;
    }
    c->stage++;
    c->occ_in_set = 0;
    srsran_softbuffer_rx_reset(&c->sb); /* the confirming set starts from nothing and from LATER occasions only */
  }
}

static int run_search(const args_t* a, filesrc_t* fs, double t0)
{
  results_t res;
  memset(&res, 0, sizeof(res));
  res.st_corr = malloc(STATS_MAX * sizeof(float));
  res.st_epre = malloc(STATS_MAX * sizeof(float));
  numerology_t nssb;
  nssb.mu = a->ssb_scs_khz == 15 ? 0 : 1;
  if (sym_size_for(a->srate_hz, a->ssb_scs_khz, &nssb.sz) < 0) {
    print_summary("unsupported_sample_rate", &res, t0, 0, "sample rate / SSB SCS is not a valid FFT size");
    return 0;
  }
  srsran_subcarrier_spacing_t sb = a->ssb_scs_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;

  /* ---- 1. SSB search, window by window, as nr_ssb_windows_file does (fresh state per window) ---- */
  uint32_t win = (uint32_t)llround(SSB_WINDOW_S * a->srate_hz);
  cf_t*    wbuf = srsran_vec_cf_malloc(win);
  if (!wbuf) return EXIT_IO;
  int                     locked = 0;
  srsran_ssb_search_res_t lock = {};
  srsran_mib_nr_t         mib = {};
  uint32_t                l_first = 0;
  long                    lock_window = -1;
  uint64_t                crc_ok_windows = 0;
  for (long w = 0; a->max_windows < 0 || w < a->max_windows; w++) {
    int64_t start = (int64_t)w * win;
    if (file_read(fs, start, wbuf, win) < 0) break;
    srsran_ssb_t      ssb = {};
    srsran_ssb_args_t sargs = {};
    sargs.enable_decode = true;
    sargs.enable_search = true;
    if (srsran_ssb_init(&ssb, &sargs) < SRSRAN_SUCCESS) { free(wbuf); return EXIT_IO; }
    srsran_ssb_cfg_t cfg = {};
    cfg.srate_hz = a->srate_hz;
    cfg.center_freq_hz = a->centre_hz;
    cfg.ssb_freq_hz = a->ssb_hz;
    cfg.scs = sb;
    cfg.pattern = a->pattern;
    cfg.duplex_mode = a->duplex;
    if (srsran_ssb_set_cfg(&ssb, &cfg) < SRSRAN_SUCCESS) {
      srsran_ssb_free(&ssb);
      free(wbuf);
      print_summary("unsupported_sample_rate", &res, t0, 0, "srsran_ssb_set_cfg rejected the rate / SSB frequency / pattern");
      return 0;
    }
    uint32_t                      N_id = 0;
    srsran_csi_trs_measurements_t meas = {};
    srsran_ssb_search_res_t       sr = {};
    int ok = srsran_ssb_csi_search(&ssb, wbuf, win, &N_id, &meas) >= SRSRAN_SUCCESS &&
             srsran_ssb_search(&ssb, wbuf, win, &sr) >= SRSRAN_SUCCESS;
    if (ok && sr.pbch_msg.crc) {
      crc_ok_windows++;
      srsran_mib_nr_t m = {};
      if (srsran_pbch_msg_nr_mib_unpack(&sr.pbch_msg, &m) >= SRSRAN_SUCCESS && (a->pci_hint < 0 || (int)sr.N_id == a->pci_hint) &&
          sr.pbch_msg.ssb_idx < ssb.Lmax) {
        lock = sr;
        mib = m;
        l_first = ssb.l_first[sr.pbch_msg.ssb_idx];
        lock_window = w;
        locked = 1;
      }
    }
    srsran_ssb_free(&ssb);
    if (locked) break;
  }
  free(wbuf);
  track_t trk;
  memset(&trk, 0, sizeof(trk));
  int     assumed = 0;
  int64_t abs_t_assumed = 0;
  if (!locked && a->assume_pci >= 0) {
    /* --assume-mib: no CRC-valid PBCH required. The PSS times of the named PCI (srsran_ssb_csi_search over every window) give the
     * timing model; the SSB candidate (hence the frame phase) is unknown, so l_first is assumed (--assume-lfirst). */
    fit_track(fs, a, win, (uint32_t)a->assume_pci, NAN, sb, &trk);
    if (!trk.ok) {
      print_summary("no_mib", &res, t0, crc_ok_windows, "--assume-mib: too few CSI detections of that PCI to build a timing model");
      return 0;
    }
    assumed = 1;
    lock.N_id = (uint32_t)a->assume_pci;
    lock.measurements.cfo_hz = 0.0f;
    lock.measurements.snr_dB = NAN;
    lock.measurements.rsrp_dB = NAN;
    mib.ssb_offset = (uint32_t)a->assume_k;
    mib.scs_common = a->assume_scs == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
    mib.dmrs_typeA_pos = a->assume_typea == 3 ? srsran_dmrs_sch_typeA_pos_3 : srsran_dmrs_sch_typeA_pos_2;
    mib.sfn = 0;
    mib.hrf = false;
    l_first = (uint32_t)a->assume_lfirst;
    lock_window = -1;
    abs_t_assumed = llround(trk.anchor + trk.icpt);
    locked = 1;
  }
  if (!locked) {
    print_summary("no_mib", &res, t0, crc_ok_windows, "no SSB window gave a CRC-valid PBCH that unpacks as a MIB");
    return 0;
  }
  uint32_t k_ssb = mib.ssb_offset;
  int64_t  abs_t = assumed ? abs_t_assumed : (int64_t)lock_window * win + lock.t_offset;
  uint32_t half_frame_samples = (uint32_t)llround(HALF_FRAME_S * a->srate_hz);
  int64_t  frame_len = (int64_t)llround(FRAME_S * a->srate_hz);
  int64_t  frame_start = abs_t - (int64_t)symbol_start_g(&nssb, l_first) - (mib.hrf ? (int64_t)half_frame_samples : 0);
  int pd_khz = a->pdcch_scs_khz ? a->pdcch_scs_khz : (mib.scs_common == srsran_subcarrier_spacing_15kHz ? 15 : 30);

  printf("{\"event\":\"mib\",\"window\":%ld,\"start_sample\":%" PRId64 ",\"t_offset\":%u,\"pci\":%u,\"ssb_idx\":%u,\"hrf\":%s,\"sfn\":%u,"
         "\"k_ssb\":%u,\"scs_common_khz\":%d,\"dmrs_typeA_pos\":%d,\"coreset0_idx\":%u,\"ss0_idx\":%u,\"cell_barred\":%s,"
         "\"intra_freq_reselection\":%s,\"spare\":%u,\"first_symbol_l\":%u,\"frame_start_sample\":%" PRId64
         ",\"mib_windows_crc_ok\":%" PRIu64,
         lock_window, (int64_t)lock_window * win, lock.t_offset, lock.N_id, mib.ssb_idx, mib.hrf ? "true" : "false", mib.sfn, k_ssb,
         mib.scs_common == srsran_subcarrier_spacing_15kHz ? 15 : 30, mib.dmrs_typeA_pos == srsran_dmrs_sch_typeA_pos_2 ? 2 : 3,
         mib.coreset0_idx, mib.ss0_idx, mib.cell_barred ? "true" : "false", mib.intra_freq_reselection ? "true" : "false", mib.spare,
         l_first, frame_start, crc_ok_windows);
  json_float("cfo_hz", lock.measurements.cfo_hz);
  json_float("snr_db", lock.measurements.snr_dB);
  json_float("rsrp_db", lock.measurements.rsrp_dB);
  if (assumed) printf(",\"assumed\":true,\"assumed_l_first\":%u", l_first);
  printf("}\n");
  fflush(stdout);

  /* ---- 2. gate: no Type0-PDCCH CORESET for k_SSB > 23 ---- */
  int gate_bypassed = 0;
  if (k_ssb > KSSB_MAX_WITH_TYPE0_PDCCH && a->no_kssb_gate) {
    gate_bypassed = 1;
  } else if (k_ssb > KSSB_MAX_WITH_TYPE0_PDCCH) {
    char d[160];
    snprintf(d, sizeof(d), "k_SSB=%u > %u: no CORESET for Type0-PDCCH is present (TS 38.213 clause 13); coreset0_idx=%u ss0_idx=%u not searched", k_ssb,
             KSSB_MAX_WITH_TYPE0_PDCCH, mib.coreset0_idx, mib.ss0_idx);
    print_summary("no_type0_pdcch", &res, t0, crc_ok_windows, d);
    return 0;
  }

  /* ---- 3. CORESET#0 geometry ---- */
  c0_geometry_t g;
  memset(&g, 0, sizeof(g));
  if (a->c0_nrb >= 0) {
    g.nrb = (uint32_t)a->c0_nrb;
    g.nsymb = (uint32_t)a->c0_nsymb;
    g.offset_rb = (uint32_t)a->c0_offset_rb;
  } else if (c0_from_table(lock.N_id, a->ssb_scs_khz, pd_khz, mib.coreset0_idx, &g) < 0) {
    char d[200];
    snprintf(d, sizeof(d), "srsRAN has no CORESET#0 row for SSB %d kHz / PDCCH %d kHz, index %u (Table 13-4 {30,30} is absent from srsRAN, or the row is reserved)",
             a->ssb_scs_khz, pd_khz, mib.coreset0_idx);
    print_summary("unsupported_coreset0_table", &res, t0, crc_ok_windows, d);
    return 0;
  }
  numerology_t np;
  np.mu = pd_khz == 15 ? 0 : 1;
  if (sym_size_for(a->srate_hz, pd_khz, &np.sz) < 0) {
    print_summary("unsupported_sample_rate", &res, t0, crc_ok_windows, "sample rate / PDCCH SCS is not a valid FFT size");
    return 0;
  }
  uint32_t V = 0;
  if (pick_virtual_prb(np.sz, g.nrb, &V) < 0) {
    char d[160];
    snprintf(d, sizeof(d), "CORESET#0 of %u RB at %d kHz does not fit a %.2f MS/s capture", g.nrb, pd_khz, a->srate_hz / 1e6);
    print_summary("coreset_outside_capture", &res, t0, crc_ok_windows, d);
    return 0;
  }
  bool standard = srsran_symbol_size_is_standard();
  (void)standard;
  check_layout(&np, a->srate_hz);
  uint32_t slot_len = slot_len_samples(&np);
  uint32_t spf = 10U << np.mu;
  double   rb_hz = 12.0 * pd_khz * 1000.0;

  /* first full radio frame boundary at or after the file start, and its SFN */
  int64_t f0 = frame_start % frame_len;
  if (f0 < 0) f0 += frame_len;
  int hyps[2];
  int nhyp = 0;
  if (pd_khz == 30) {
    if (a->parity < 0) { hyps[nhyp++] = 0; hyps[nhyp++] = 1; } else { hyps[nhyp++] = a->parity; }
  } else {
    hyps[nhyp++] = 0; /* 15 kHz RB = 15 kHz CRB: no parity ambiguity */
  }
  const int forced = a->force_dci && a->force_phase;
  if (forced || a->profile) nhyp = 1; /* these modes use one placement hypothesis: the first (use --parity to choose) */
  profile_t prof;
  memset(&prof, 0, sizeof(prof));
  prof.nph = 2 * spf;
  prof.dump_phase = a->profile_dump;
  combo_t combos[9];
  fdci_t  fd;
  uint64_t k_all = 0, trials_total = 0;
  int      pset[PH_MAX] = {0};
  if (forced) {
    if (parse_fdci(a->force_dci, &fd) < 0 || combos_init(combos) < 0) {
      print_summary("bad_args", &res, t0, crc_ok_windows, "--force-dci could not be parsed");
      return 0;
    }
    for (const char* q = a->force_phase; *q;) {
      char* e;
      long v = strtol(q, &e, 10);
      if (e == q) break;
      if (v >= 0 && v < (long)prof.nph) pset[v] = 1;
      q = *e == ',' ? e + 1 : e;
    }
  }
  if (a->timing_track && !assumed) {
    fit_track(fs, a, win, lock.N_id, (double)abs_t, sb, &trk);
  }
  if (a->timing_track || assumed) {
    printf("{\"event\":\"timing_track\",\"enabled\":%s,\"windows\":%" PRIu64 ",\"detections\":%" PRIu64 ",\"inliers\":%" PRIu64,
           trk.ok ? "true" : "false", trk.windows, trk.detections, trk.inliers);
    json_float("slope_ppm", trk.ok ? trk.slope * 1e6 : NAN);
    json_float("residual_sigma_samples", trk.ok ? trk.sigma_samples : NAN);
    json_float("walk_samples_over_file", trk.ok ? trk.walk_samples : NAN);
    printf("}\n");
    fflush(stdout);
  }
  cf_t* sbuf = srsran_vec_cf_malloc(slot_len);
  if (!sbuf) return EXIT_IO;
  int rc = 0;
  for (int hi = 0; hi < nhyp && rc == 0; hi++) {
    int      parity = hyps[hi];
    double   lo = place_coreset(a->ssb_hz, a->ssb_scs_khz, k_ssb, pd_khz, g.offset_rb, parity);
    double   hi_hz = lo + (double)g.nrb * rb_hz;
    double   limit = PASSBAND_FRACTION * a->srate_hz;
    if (fabs(lo - a->centre_hz) > limit || fabs(hi_hz - a->centre_hz) > limit) {
      char d[240];
      snprintf(d, sizeof(d), "CORESET#0 spans %.6f..%.6f MHz (parity %d), outside +/-%.3f MHz of the capture centre %.6f MHz", lo / 1e6, hi_hz / 1e6,
               parity, limit / 1e6, a->centre_hz / 1e6);
      if (res.slots_searched == 0 && hi == nhyp - 1) {
        print_summary("coreset_outside_capture", &res, t0, crc_ok_windows, d);
        free(sbuf);
        return 0;
      }
      continue;
    }
    uint32_t offset_v = (V - g.nrb) / 2;
    double   f_v = lo - (double)offset_v * rb_hz + (double)V * 6.0 * (pd_khz * 1000.0);
    srsran_coreset_t coreset;
    if (g.from_table) {
      srsran_coreset_zero(lock.N_id, 0, sb, pd_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz,
                          mib.coreset0_idx, &coreset);
      coreset.offset_rb = offset_v;
    } else {
      fill_coreset0(&coreset, lock.N_id, g.nrb, g.nsymb, offset_v);
    }
    print_coreset0(g.from_table ? "srsran_table" : "explicit", &g, a->ssb_scs_khz, pd_khz, parity, V, f_v, np.sz, offset_v, lo, (int)k_ssb);
    rx_t rx;
    if (rx_open(&rx, &np, V, f_v, lock.N_id, &coreset, mib.dmrs_typeA_pos == srsran_dmrs_sch_typeA_pos_2 ? 2 : 3, a->epre_thr_dbfs) < 0) {
      rx_free(&rx);
      fprintf(stderr, "nr_sib1_file: receiver initialisation failed\n");
      rc = EXIT_IO;
      break;
    }
    double delta_hz = (f_v - a->centre_hz) + (double)lock.measurements.cfo_hz;
    uint64_t pass_before = res.pdsch_crc_pass;
    int stop = 0;
    for (long k = 0; k < a->max_frames && !stop; k++) {
      int64_t base = f0 + k * frame_len;
      int64_t nominal = base;
      if (getenv("NR_SIB1_DEBUG_SHIFT")) base += atol(getenv("NR_SIB1_DEBUG_SHIFT")); /* debug only */
      if (trk.ok) base += llround(trk.slope * ((double)nominal - (double)abs_t));
      int64_t sfn = ((int64_t)mib.sfn + (nominal - frame_start) / frame_len) % 1024;
      if (sfn < 0) sfn += 1024;
      for (uint32_t s = 0; s < spf; s++) {
        int64_t S = base + (int64_t)s * slot_len;
        const uint32_t ph = (uint32_t)(((uint64_t)sfn & 1U) * spf + s);
        if (forced && !pset[ph]) continue;
        if (file_read(fs, S, sbuf, slot_len) < 0) {
          res.slots_skipped_eof++;
          stop = 1;
          break;
        }
        shift_slot(sbuf, slot_len, S, delta_hz, a->srate_hz);
        demod_slot(&rx, sbuf, s, a->srate_hz);
        if (forced) {
          res.slots_searched++;
          if (a->force_min_corr > 0.0) {
            /* only occasions whose AL8/CCE0 PDCCH DMRS correlation (srsRAN's own measure) reaches the threshold are combined */
            srsran_dci_location_t loc = {};
            loc.L = 3;
            loc.ncce = 0;
            srsran_dmrs_pdcch_measure_t mm = {};
            if (srsran_dmrs_pdcch_get_measure(&rx.ue_dl.dmrs_pdcch[0], &loc, &mm) < SRSRAN_SUCCESS || !(mm.norm_corr >= a->force_min_corr)) continue;
          }
          forced_occasion(&rx, combos, 9, &fd, s, sfn, k_all++, &trials_total);
        } else if (a->profile) {
          res.slots_searched++;
          profile_slot(&rx, ph, sfn, &prof);
        } else {
          search_slot(&rx, s, sfn, parity, &res);
        }
      }
    }
    rx_free(&rx);
    /* a hypothesis that produced a CRC-passing PDSCH settles the placement; a lone DCI CRC pass (which can be chance, above all
     * with the correlation gate off) does not stop the other hypothesis from being searched */
    if (res.pdsch_crc_pass > pass_before) break;
  }
  free(sbuf);
  if (rc) return rc;
  if (a->profile && !forced) {
    print_profile(&prof, (uint32_t)pd_khz, spf);
    print_summary("profile", &res, t0, crc_ok_windows, "--occasion-profile: statistics per slot phase, no blind search was run");
    return 0;
  }
  if (forced) {
    int any = 0, repro = 0;
    printf("{\"event\":\"force_summary\",\"occasions\":%" PRIu64 ",\"trials_total\":%" PRIu64 ",\"tb_crc_bits\":%u,\"expected_chance_passes_lower_bound\":%.4g,\"combos\":[",
           k_all, trials_total, g_last_tbs_bits > 3824 ? 24U : 16U, (double)trials_total / (g_last_tbs_bits > 3824 ? 16777216.0 : 65536.0));
    for (int i = 0; i < 9; i++) {
      combo_t* c = &combos[i];
      printf("%s{\"hypothesis\":\"%s\",\"trials\":%" PRIu64 ",\"crc_passes\":%" PRIu64 ",\"reproduced\":%s}", i ? "," : "", c->name, c->trials,
             c->passes, c->reproduced ? "true" : "false");
      if (c->passes) any = 1;
      if (c->reproduced) repro = 1;
    }
    printf("]}\n");
    for (int i = 0; i < 9; i++) {
      combo_t* c = &combos[i];
      if (!c->passes) continue;
      printf("{\"event\":\"tb_combined\",\"hypothesis\":\"%s\",\"phases\":\"%s\",\"tbs_bytes\":%u,\"occasions_combined\":%" PRIu64
             ",\"trials_to_first_pass\":%" PRIu64 ",\"first_sfn\":%" PRId64 ",\"last_sfn\":%" PRId64,
             c->name, a->force_phase, c->len, c->occ1, c->trials1, c->sfn1_first, c->sfn1_last);
      json_hex("payload_hex", c->p1, c->len);
      printf(",\"reproduced\":%s", c->reproduced ? "true" : "false");
      if (c->stage >= 2) {
        printf(",\"second_set_occasions\":%" PRIu64 ",\"second_set_first_sfn\":%" PRId64 ",\"second_set_last_sfn\":%" PRId64, c->occ2, c->sfn2_first, c->sfn2_last);
        json_hex("second_payload_hex", c->p2, c->len);
      }
      printf("}\n");
    }
    for (int i = 0; i < 9; i++) srsran_softbuffer_rx_free(&combos[i].sb);
    print_summary(repro ? "decoded_combined" : (any ? "combined_unconfirmed" : "combined_none"), &res, t0, crc_ok_windows,
                  "forced-DCI soft combining: no PDCCH was searched; see tb_combined / force_summary");
    return 0;
  }
  print_tbs(&res);
  const char* st = res.pdsch_crc_pass ? "decoded" : (res.dci_found ? "dci_only" : (res.slots_searched ? "mib_only" : "no_slots"));
  print_summary(st, &res, t0, crc_ok_windows,
                gate_bypassed ? "TEST ONLY: k_SSB gate bypassed (--no-kssb-gate); a result here is not evidence of a SIB1" : "");
  return 0;
}

int main(int argc, char** argv)
{
  double t0 = now_s();
  args_t a;
  if (parse_args(argc, argv, &a) < 0) {
    usage(argv[0]);
    return EXIT_ARGS;
  }
  filesrc_t fs;
  if (file_open(&fs, a.file) < 0) {
    return EXIT_IO;
  }
  g_corr_thr = isnan(a.corr_thr) ? 0.0f : (float)a.corr_thr;
  g_epre_thr = (float)a.epre_thr_dbfs;
  /* srsran_ssb_set_cfg() rejects an SSB that is not an exact multiple of the SSB SCS from the capture centre. As the Python plugin does
   * (cellscan/decoders/nr/plugin.py _residual_offset_hz / _mixed_copy), the residual is mixed out of the IQ and the capture centre
   * moved by the same amount; absolute frequencies keep their meaning, and with a zero residual nothing changes. Search mode only. */
  double residual_hz = 0.0;
  if (!a.slot_aligned) {
    double raw = a.ssb_hz - a.centre_hz;
    double step = a.ssb_scs_khz * 1000.0;
    residual_hz = raw - round(raw / step) * step;
    if (fabs(residual_hz) < 1e-3) residual_hz = 0.0;
  }
  print_start(&a, fs.n_total, residual_hz);
  if (residual_hz != 0.0) {
    g_mix_hz = residual_hz;
    g_mix_srate = a.srate_hz;
    a.centre_hz += residual_hz;
  }
  int rc = a.slot_aligned ? run_slot_aligned(&a, &fs, t0) : run_search(&a, &fs, t0);
  fclose(fs.f);
  return rc;
}
