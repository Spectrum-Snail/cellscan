// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2013-2023 Software Radio Systems Limited
// Copyright 2026 The cellscan authors
// Adapted from srsRAN_4G lib/examples/cell_search.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
// Adapted from srsRAN_4G lib/examples/rf_utils.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
/*
 * lte_cellsearch_file -- LTE cell search + MIB decode over a 1.92 MS/s cf32_le
 * file, using srsRAN_4G's own PHY library (docs/LTE_CELLSEARCH.md).
 *
 * Why this exists: srsue's file device (`--rf.device_name file`, D12) is the
 * only blind-search path the example binaries offer from a file, and it pays a
 * process start, a config render, a boxcar decimator (D16) and a kill-on-output
 * shutdown (D18) per attempt. `lib/examples/cell_search.c` has the search this
 * helper needs but is RF-only (docs/srsran_usage.md "Step 2"). This helper
 * reproduces cell_search.c's / rf_utils.c's call sequence against an in-memory
 * buffer instead of an RF device:
 *
 *   srsran_ue_cellsearch_init_multi -> srsran_ue_cellsearch_scan_N_id_2 (x3)
 *   -> for every N_id_2 with a peak, until a MIB passes its CRC or the buffer
 *      runs out, per re-acquisition attempt:
 *        srsran_ue_mib_sync_init_multi -> srsran_ue_mib_sync_set_cell
 *        -> CFO hand-over (rf_utils.c::rf_mib_decoder) -> srsran_ue_mib_sync_decode
 *        -> srsran_pbch_mib_unpack
 *
 * Deviations from rf_utils.c, both forced by a finite file rather than a live
 * stream:
 *
 *  1. The buffer is rewound before each N_id_2 scan. A live radio hands each
 *     N_id_2 fresh air; a 0.5 s file cannot (3 x 50 frames x 5 ms = 750 ms),
 *     so every root scans the same samples from the start. Otherwise this is
 *     what srsran_ue_cellsearch_scan() does, one root at a time. MIB attempts
 *     re-acquire from staggered starts in the same buffer instead of from
 *     fresh air (see MIB_ATTEMPT_STRIDE_SAMPLES).
 *
 *  2. End of file. The recv callback returns SRSRAN_ERROR_RX_EOF (D13), which
 *     srsran_ue_sync_zerocopy() turns into a -1 from the scan, discarding the
 *     frames that scan had already detected. So a scan that hits EOF is re-run
 *     with fewer frames until it completes inside the buffer; `frames_used` in
 *     the output is the count that actually completed. A MIB attempt that hits
 *     EOF simply did not find a MIB.
 *
 * No PSR gate is applied before the MIB attempt (cell_search.c uses psr > 2.0):
 * the PBCH CRC is the gate, and the PSR is reported so the caller can see it.
 *
 * A MIB counts as found only when confirmed by a second, consistent decode --
 * see SFN_MODULUS / MAX_CRC_PASSES below for why one CRC pass is not enough.
 *
 * Output: one JSON object per line on stdout, one per N_id_2 whose scan found
 * a peak (with --all-pcis: one per distinct PCI detected on that N_id_2, the
 * library-selected PCI first). Nothing else is written to stdout. Exit 0 whether or not a cell was
 * found; non-zero only on I/O, argument or API errors.
 */

#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "srsran/srsran.h"
#include "srsran/phy/ue/ue_cell_search.h"
#include "srsran/phy/ue/ue_mib.h"

/* 5 ms of samples at SRSRAN_CS_SAMP_FREQ: ue_sync reads half a radio frame
 * per call in find state (ue_sync.c: nof_recv_sf = 5 when searching). */
#define CS_FRAME_SAMPLES ((size_t)(SRSRAN_CS_SAMP_FREQ / 200.0))

/* MIB re-acquisition schedule. srsue does not decode a MIB from one
 * acquisition: srsue/src/phy/search.cc::run() re-runs cell search and
 * srsran_ue_mib_sync_decode(..., 40, ...) until it succeeds, on fresh air each
 * time. Two acquisition errors are only fixed by re-acquiring:
 *
 *  - the half-frame decision. The PSS repeats every 5 ms and the SSS decides
 *    whether a peak is subframe 0 or 5; a wrong decision in find state is
 *    kept for the whole track, the PBCH is then read from subframe 5 and never
 *    passes its CRC. Seen on 763.0 MHz (SWEEP-era 20 s capture): 45 PBCH
 *    attempts at 1-5 dB SNR, all failing, from a single acquisition.
 *  - PSS position. With the cell known, ue_sync searches 1 ms windows and a
 *    PSS in a window's first CP+symbol leaves no room for the SSS ("No space
 *    for SSS/CP detection").
 *
 * A file cannot supply fresh air, so each attempt re-acquires from a later
 * start in the same buffer: every MIB_ATTEMPT_STRIDE_SAMPLES (25 ms), with
 * every other attempt shifted by half a subframe to move the PSS inside the
 * 1 ms window. An attempt is only started with MIB_ATTEMPT_MIN_SAMPLES (4
 * radio frames, one PBCH TTI -- TS 36.211 §6.6) left, and runs for at most
 * --pbch-frames radio frames. The first CRC-passing MIB ends the schedule. */
#define SF_SAMPLES                  (CS_FRAME_SAMPLES / 5)
#define RADIO_FRAME_SAMPLES         (10 * SF_SAMPLES)
#define MIB_ATTEMPT_STRIDE_SAMPLES  (5 * CS_FRAME_SAMPLES)
#define MIB_ATTEMPT_MIN_SAMPLES     (40 * SF_SAMPLES)
/* Confirmation. One CRC-16 pass is not a detection at this trial volume:
 * srsran_pbch_decode() tries every (start frame, TTI position, frame count)
 * combination of up to 4 buffered frames for 1, 2 and 4 ports -- 90 CRC checks
 * per radio frame once 4 frames are buffered -- so a single acquisition runs
 * over a thousand checks at 2^-16 each. Measured on the retained IQ of two
 * sweeps (docs/LTE_CELLSEARCH.md §5): single-pass MIBs with PCI 0 at noise-level
 * PSS peaks, and dl-Bandwidth values 125 and 150 PRB that no MIB can encode.
 *
 * A MIB is therefore reported as found only when two CRC-passing decodes from
 * separate acquisitions agree on everything the MIB carries except the SFN
 * (dl-Bandwidth, PHICH duration and resources, and the port count the CRC mask
 * selected), and their SFNs differ by exactly the number of radio frames
 * between them in the buffer (TS 36.211 §4.1: 10 ms frames; TS 36.331: SFN mod
 * 1024). A random pass matches a given earlier one with probability below
 * 2^-16 * 1/6 * 1/8 * 1/3 * 1/1024. Every CRC pass is still counted and
 * reported. MAX_CRC_PASSES bounds the pairwise search. */
#define SFN_MODULUS    1024
#define MAX_CRC_PASSES 32

/* ue_sync.c::srsran_ue_sync_set_cell's unknown-cell find threshold (cell.id ==
 * 1000 branch), reused for the known-cell MIB stage; see decode_mib(). */
#define MIB_FIND_THRESHOLD 2.0f

#define DEFAULT_FRAMES      50
#define DEFAULT_PBCH_FRAMES 16

/* srsRAN's ERROR/INFO macros print straight to stdout/stderr unless a handler
 * is registered. EOF is a normal end of search here (D13), and the library
 * reports it as "Error receiving samples"; route everything through this
 * handler so stdout stays one JSON object per line, and show library logging
 * on stderr only under --verbose. */
static bool verbose = false;

static void log_handler(phy_logger_level_t level, void* ctx, char* str)
{
  (void)level;
  (void)ctx;
  if (verbose) {
    fprintf(stderr, "%s\n", str);
  }
}

/* --all-pcis (M21.3, operator-approved 2026-10-02). Off by default; with it
 * off no code path below differs from the helper's earlier output (byte-
 * identical stdout, docs/LTE_CELLSEARCH.md). Stage C does not pass it; the
 * LTE thin decoder's cell-search step does. */
static bool     all_pcis       = false;
static uint32_t min_detections = 1;

typedef struct {
  const cf_t* buf;
  size_t      n;
  size_t      pos;
  bool        eof;
} mem_stream_t;

static int recv_cb(void* h, cf_t* data[SRSRAN_MAX_CHANNELS], uint32_t nsamples, srsran_timestamp_t* t)
{
  (void)t;
  mem_stream_t* s = (mem_stream_t*)h;
  if (s->pos + nsamples > s->n) {
    s->eof = true;
    return SRSRAN_ERROR_RX_EOF;
  }
  if (data != NULL && data[0] != NULL) {
    memcpy(data[0], s->buf + s->pos, (size_t)nsamples * sizeof(cf_t));
  }
  s->pos += nsamples;
  return (int)nsamples;
}

static const char* phich_length_str(srsran_phich_length_t l)
{
  return l == SRSRAN_PHICH_EXT ? "extended" : "normal";
}

static const char* phich_resources_str(srsran_phich_r_t r)
{
  switch (r) {
    case SRSRAN_PHICH_R_1_6:
      return "1/6";
    case SRSRAN_PHICH_R_1_2:
      return "1/2";
    case SRSRAN_PHICH_R_1:
      return "1";
    case SRSRAN_PHICH_R_2:
      return "2";
  }
  return "unknown";
}

static void usage(const char* prog)
{
  fprintf(stderr,
          "usage: %s --input FILE [--frames N] [--pbch-frames N] [--all-pcis [--min-detections K]]\n"
          "  --input FILE       cf32_le IQ at exactly 1.92 MS/s, carrier at DC\n"
          "  --frames N         5 ms frames scanned per N_id_2 (default %d)\n"
          "  --pbch-frames N    radio frames per MIB acquisition attempt (default %d)\n"
          "  --all-pcis         report one row per distinct PCI detected per N_id_2, not just the\n"
          "                     most frequent (adds detections / n_detected_frames / cell_elapsed_s)\n"
          "  --min-detections K with --all-pcis, skip non-primary PCIs seen in fewer than K frames\n"
          "                     (default 1)\n"
          "  --verbose          srsRAN library logging on stderr\n",
          prog,
          DEFAULT_FRAMES,
          DEFAULT_PBCH_FRAMES);
}

static int load_file(const char* path, cf_t** out, size_t* n_out)
{
  FILE* f = fopen(path, "rb");
  if (f == NULL) {
    fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fileno(f), &st) != 0) {
    fprintf(stderr, "cannot stat %s: %s\n", path, strerror(errno));
    fclose(f);
    return -1;
  }
  if (st.st_size % sizeof(cf_t) != 0) {
    fprintf(stderr, "%s: size %lld is not a whole number of cf32 samples\n", path, (long long)st.st_size);
    fclose(f);
    return -1;
  }
  size_t n   = (size_t)st.st_size / sizeof(cf_t);
  cf_t*  buf = srsran_vec_cf_malloc(n > 0 ? n : 1);
  if (buf == NULL) {
    fprintf(stderr, "out of memory for %zu samples\n", n);
    fclose(f);
    return -1;
  }
  if (n > 0 && fread(buf, sizeof(cf_t), n, f) != n) {
    fprintf(stderr, "short read on %s\n", path);
    free(buf);
    fclose(f);
    return -1;
  }
  fclose(f);
  *out   = buf;
  *n_out = n;
  return 0;
}

/* One N_id_2 scan over the whole buffer, shrinking the frame count until the
 * scan completes before EOF. Returns 1 (peak found), 0 (none) or -1 (API error);
 * *frames_used receives the frame count of the completed scan. */
static int scan_root(mem_stream_t* s, uint32_t n_id_2, uint32_t frames, srsran_ue_cellsearch_result_t* res,
                     uint32_t* frames_used, srsran_ue_cellsearch_result_t** cands_out, uint32_t* ncands_out)
{
  while (frames > 0) {
    srsran_ue_cellsearch_t cs;
    if (srsran_ue_cellsearch_init_multi(&cs, frames, recv_cb, 1, s) != SRSRAN_SUCCESS) {
      fprintf(stderr, "srsran_ue_cellsearch_init_multi failed\n");
      return -1;
    }
    s->pos = 0;
    s->eof = false;
    memset(res, 0, sizeof(*res));
    int ret = srsran_ue_cellsearch_scan_N_id_2(&cs, n_id_2, res);
    if (ret > 0 && cands_out != NULL) {
      /* ue_cellsearch.c:324-339 fills q->candidates[0..nof_detected_frames) in
       * detection order and bzero()s the array at :305; nof_detected_frames is
       * local to the library, but every stored entry has peak > 0 (a squared
       * correlation, pss.c:493) and every unused entry is zero, so the
       * leading run of peak > 0 entries is the detection list. */
      uint32_t nd = 0;
      while (nd < cs.max_frames && cs.candidates[nd].peak > 0.0f) {
        nd++;
      }
      *cands_out = calloc(nd > 0 ? nd : 1, sizeof(**cands_out));
      memcpy(*cands_out, cs.candidates, nd * sizeof(**cands_out));
      *ncands_out = nd;
    }
    srsran_ue_cellsearch_free(&cs);
    if (ret >= 0) {
      *frames_used = frames;
      return ret > 0 ? 1 : 0;
    }
    if (!s->eof) {
      fprintf(stderr, "srsran_ue_cellsearch_scan_N_id_2(%u) failed\n", n_id_2);
      return -1;
    }
    frames--;
  }
  *frames_used = 0;
  return 0;
}

typedef struct {
  bool          found;
  uint32_t      n_rb;
  uint32_t      nof_ports;
  uint32_t      sfn;
  float         cfo_hz;
  size_t        start;   /* stream offset the acquisition started from */
  size_t        end_pos; /* stream position just after the decoded subframe */
  srsran_cell_t cell;
} mib_result_t;

static bool mib_consistent(const mib_result_t* a, const mib_result_t* b)
{
  if (a->n_rb != b->n_rb || a->nof_ports != b->nof_ports || a->cell.phich_length != b->cell.phich_length ||
      a->cell.phich_resources != b->cell.phich_resources || b->end_pos <= a->end_pos) {
    return false;
  }
  double   frames   = (double)(b->end_pos - a->end_pos) / (double)RADIO_FRAME_SAMPLES;
  uint32_t advanced = (uint32_t)llround(frames) % SFN_MODULUS;
  return (a->sfn + advanced) % SFN_MODULUS == b->sfn;
}

static int decode_mib(mem_stream_t* s, const srsran_ue_cellsearch_result_t* found, uint32_t pbch_frames,
                      size_t start, mib_result_t* out)
{
  memset(out, 0, sizeof(*out));
  srsran_ue_mib_sync_t ue_mib;
  if (srsran_ue_mib_sync_init_multi(&ue_mib, recv_cb, 1, s) != SRSRAN_SUCCESS) {
    fprintf(stderr, "srsran_ue_mib_sync_init_multi failed\n");
    return -1;
  }
  srsran_cell_t cell = {};
  cell.id            = found->cell_id;
  cell.cp            = found->cp;
  cell.frame_type    = found->frame_type;
  if (srsran_ue_mib_sync_set_cell(&ue_mib, cell) != SRSRAN_SUCCESS) {
    fprintf(stderr, "srsran_ue_mib_sync_set_cell failed\n");
    srsran_ue_mib_sync_free(&ue_mib);
    return -1;
  }

  /* CFO hand-over, exactly as rf_utils.c::rf_mib_decoder does it. */
  ue_mib.ue_sync.cfo_current_value       = found->cfo / 15000;
  ue_mib.ue_sync.cfo_is_copied           = true;
  ue_mib.ue_sync.cfo_correct_enable_find = true;
  srsran_sync_set_cfo_cp_enable(&ue_mib.ue_sync.sfind, false, 0);

  /* With the cell known, ue_sync.c::srsran_ue_sync_set_cell sets the find
   * threshold to 3.0, against 2.0 for the unknown-cell search that just found
   * this PCI. Sub-second files do not give a weak cell enough subframes to
   * clear 3.0 (srsue compensates by searching for seconds). Use the search's
   * own 2.0: a false PSS lock costs one failed PBCH CRC, never a false MIB. */
  srsran_sync_set_threshold(&ue_mib.ue_sync.sfind, MIB_FIND_THRESHOLD);

  s->pos = start;
  s->eof = false;
  uint8_t  bch_payload[SRSRAN_BCH_PAYLOAD_LEN] = {};
  uint32_t nof_ports                           = 0;
  int      sfn_offset                          = 0;
  int      ret = srsran_ue_mib_sync_decode(&ue_mib, pbch_frames, bch_payload, &nof_ports, &sfn_offset);
  if (ret < 0 && !s->eof) {
    fprintf(stderr, "srsran_ue_mib_sync_decode failed\n");
    srsran_ue_mib_sync_free(&ue_mib);
    return -1;
  }
  out->cfo_hz = srsran_ue_sync_get_cfo(&ue_mib.ue_sync);
  if (ret == SRSRAN_UE_MIB_FOUND) {
    uint32_t sfn = 0;
    srsran_pbch_mib_unpack(bch_payload, &cell, &sfn);
    out->found     = true;
    out->n_rb      = cell.nof_prb;
    out->nof_ports = nof_ports;
    /* srsue/src/phy/sfn_sync.cc: sfn = (sfn + sfn_offset) % 1024, the SFN of
     * the radio frame whose subframe 0 was just decoded. */
    out->sfn       = (uint32_t)((int)sfn + sfn_offset) % SFN_MODULUS;
    out->cell      = cell;
    out->start     = start;
    out->end_pos   = s->pos;
  }
  srsran_ue_mib_sync_free(&ue_mib);
  return 0;
}

static double clock_gettime_s(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* One cell hypothesis: the production MIB schedule + output line, unchanged,
 * moved into a function so --all-pcis can run it once per distinct PCI.
 * detections < 0 (production mode) prints no extra fields. */
static int process_cell(mem_stream_t* s, size_t n, uint32_t n_id_2, const srsran_ue_cellsearch_result_t* res,
                        uint32_t frames_used, long pbch_frames, int detections, uint32_t nof_detected_total)
{
    /* Acquisitions follow the MIB_ATTEMPT_* schedule; after a CRC pass the
     * next acquisition resumes where that decode ended, so a real cell's
     * second decode comes from the frames right after its first. */
    double t0 = clock_gettime_s();
    int rc = 0;
    mib_result_t passes[MAX_CRC_PASSES];
    uint32_t     nof_passes   = 0;
    uint32_t     mib_attempts = 0;
    int          confirmed_a = -1, confirmed_b = -1;
    size_t       resume_from = 0;
    for (size_t k = 0; confirmed_b < 0 && nof_passes < MAX_CRC_PASSES;) {
      size_t start = k * MIB_ATTEMPT_STRIDE_SAMPLES + (k % 2) * (SF_SAMPLES / 2);
      if (start < resume_from) {
        start = resume_from;
      }
      if (start + MIB_ATTEMPT_MIN_SAMPLES > n) {
        break;
      }
      mib_attempts++;
      mib_result_t mib;
      if (decode_mib(s, res, (uint32_t)pbch_frames, start, &mib) != 0) {
        rc = 1;
        break;
      }
      if (mib.found) {
        for (uint32_t i = 0; i < nof_passes; i++) {
          if (mib_consistent(&passes[i], &mib)) {
            confirmed_a = (int)i;
            confirmed_b = (int)nof_passes;
            break;
          }
        }
        passes[nof_passes++] = mib;
        resume_from          = mib.end_pos;
      } else {
        resume_from = 0;
      }
      /* Next schedule slot strictly after this acquisition's start. */
      while (k * MIB_ATTEMPT_STRIDE_SAMPLES + (k % 2) * (SF_SAMPLES / 2) <= start) {
        k++;
      }
    }
    if (rc != 0) {
      return rc;
    }
    const mib_result_t* mib   = confirmed_b >= 0 ? &passes[confirmed_b] : NULL;
    const mib_result_t* first = nof_passes > 0 ? &passes[0] : NULL;
    printf("{\"n_id_2\": %u, \"pci\": %u, \"cp\": \"%s\", \"frame_type\": \"%s\", "
           "\"peak\": %.6g, \"psr\": %.4f, \"detect_ratio\": %.4f, \"cfo_hz\": %.1f, "
           "\"mib_found\": %s, ",
           n_id_2,
           res->cell_id,
           SRSRAN_CP_ISNORM(res->cp) ? "normal" : "extended",
           res->frame_type == SRSRAN_FDD ? "fdd" : "tdd",
           res->peak,
           res->psr,
           res->mode,
           mib ? mib->cfo_hz : res->cfo,
           mib ? "true" : "false");
    if (mib) {
      printf("\"n_rb\": %u, \"nof_ports\": %u, \"phich\": {\"length\": \"%s\", \"resources\": \"%s\"}, "
             "\"sfn\": %u, \"mib_offset_samples\": %zu, \"confirming_offset_samples\": %zu, ",
             mib->n_rb,
             mib->nof_ports,
             phich_length_str(mib->cell.phich_length),
             phich_resources_str(mib->cell.phich_resources),
             mib->sfn,
             passes[confirmed_a].start,
             mib->start);
    } else {
      printf("\"n_rb\": null, \"nof_ports\": null, \"phich\": null, \"sfn\": null, "
             "\"mib_offset_samples\": null, \"confirming_offset_samples\": null, ");
    }
    /* The first CRC pass, confirmed or not: diagnostics only, never a cell. */
    if (first) {
      printf("\"first_crc_pass\": {\"n_rb\": %u, \"nof_ports\": %u, \"phich\": {\"length\": \"%s\", "
             "\"resources\": \"%s\"}, \"sfn\": %u, \"offset_samples\": %zu}, ",
             first->n_rb,
             first->nof_ports,
             phich_length_str(first->cell.phich_length),
             phich_resources_str(first->cell.phich_resources),
             first->sfn,
             first->start);
    } else {
      printf("\"first_crc_pass\": null, ");
    }
    printf("\"crc_passes\": %u, \"mib_attempts\": %u, ", nof_passes, mib_attempts);
    printf("\"search_cfo_hz\": %.1f, \"frames_used\": %u, \"samples\": %zu", res->cfo, frames_used, n);
    if (detections >= 0) {
      printf(", \"detections\": %d, \"n_detected_frames\": %u, \"cell_elapsed_s\": %.3f", detections, nof_detected_total,
             (double)(clock_gettime_s() - t0));
    }
    printf("}\n");
    fflush(stdout);
  return rc;
}

int main(int argc, char** argv)
{
  const char* input       = NULL;
  long        frames      = DEFAULT_FRAMES;
  long        pbch_frames = DEFAULT_PBCH_FRAMES;

  static struct option opts[] = {{"input", required_argument, NULL, 'i'},
                                 {"frames", required_argument, NULL, 'n'},
                                 {"pbch-frames", required_argument, NULL, 'p'},
                                 {"verbose", no_argument, NULL, 'v'},
                                 {"all-pcis", no_argument, NULL, 'a'},
                                 {"min-detections", required_argument, NULL, 'k'},
                                 {"help", no_argument, NULL, 'h'},
                                 {NULL, 0, NULL, 0}};
  int c;
  while ((c = getopt_long(argc, argv, "i:n:p:vhak:", opts, NULL)) != -1) {
    char* end = NULL;
    switch (c) {
      case 'i':
        input = optarg;
        break;
      case 'n':
        frames = strtol(optarg, &end, 10);
        if (*end != '\0' || frames <= 0) {
          fprintf(stderr, "--frames must be a positive integer\n");
          return 2;
        }
        break;
      case 'p':
        pbch_frames = strtol(optarg, &end, 10);
        if (*end != '\0' || pbch_frames <= 0) {
          fprintf(stderr, "--pbch-frames must be a positive integer\n");
          return 2;
        }
        break;
      case 'a':
        all_pcis = true;
        break;
      case 'k':
        min_detections = (uint32_t)strtol(optarg, &end, 10);
        if (*end != '\0' || min_detections == 0) {
          fprintf(stderr, "--min-detections must be a positive integer\n");
          return 2;
        }
        break;
      case 'v':
        verbose = true;
        increase_srsran_verbose_level();
        break;
      case 'h':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return 2;
    }
  }
  if (input == NULL || optind != argc) {
    usage(argv[0]);
    return 2;
  }

  srsran_phy_log_register_handler(NULL, log_handler);

  cf_t*  buf = NULL;
  size_t n   = 0;
  if (load_file(input, &buf, &n) != 0) {
    return 1;
  }

  /* A scan can never use more frames than the buffer holds; starting there
   * saves the EOF retries that would otherwise count down to it. */
  uint32_t max_frames = (uint32_t)(n / CS_FRAME_SAMPLES);
  if ((uint32_t)frames < max_frames) {
    max_frames = (uint32_t)frames;
  }

  mem_stream_t s  = {.buf = buf, .n = n, .pos = 0, .eof = false};
  int          rc = 0;
  for (uint32_t n_id_2 = 0; n_id_2 < 3 && rc == 0; n_id_2++) {
    srsran_ue_cellsearch_result_t res;
    uint32_t                      frames_used = 0;
    srsran_ue_cellsearch_result_t* cands  = NULL;
    uint32_t                       ncands = 0;
    int found = scan_root(&s, n_id_2, max_frames, &res, &frames_used, all_pcis ? &cands : NULL, &ncands);
    if (found < 0) {
      rc = 1;
      break;
    }
    if (found == 0) {
      continue;
    }
    if (!all_pcis) {
      rc = process_cell(&s, n, n_id_2, &res, frames_used, pbch_frames, -1, 0);
      continue;
    }
    /* --all-pcis: group the per-frame detections by cell_id (the mode PCI
     * first, exactly what get_cell() chose, then the rest by detection count,
     * ties by first appearance). */
    uint32_t  ncell = 0;
    uint32_t  ids[256];
    uint32_t  cnt[256];
    uint32_t  first[256];
    for (uint32_t i = 0; i < ncands; i++) {
      uint32_t k;
      for (k = 0; k < ncell; k++) {
        if (ids[k] == cands[i].cell_id) {
          break;
        }
      }
      if (k == ncell && ncell < 256) {
        ids[ncell]   = cands[i].cell_id;
        cnt[ncell]   = 0;
        first[ncell] = i;
        ncell++;
      }
      if (k < ncell) {
        cnt[k]++;
      }
    }
    bool done[256] = {false};
    for (uint32_t round = 0; round < ncell && rc == 0; round++) {
      int pick = -1;
      for (uint32_t k = 0; k < ncell; k++) {
        if (done[k]) {
          continue;
        }
        if (round == 0) {
          if (ids[k] == res.cell_id) {
            pick = (int)k;
            break;
          }
        } else if (pick < 0 || cnt[k] > cnt[pick]) {
          pick = (int)k;
        }
      }
      if (pick < 0) {
        break;
      }
      done[pick] = true;
      if (round > 0 && cnt[pick] < min_detections) {
        continue; /* sorted by count only for k>=1; below-K ones are skipped */
      }
      srsran_ue_cellsearch_result_t r;
      if (round == 0) {
        r = res; /* the production selection, untouched */
      } else {
        /* Per-PCI summary built only from that PCI's own detections:
         * cp / frame type by majority (as get_cell() does), peak averaged over
         * them, psr and cfo from the last of them. */
        uint32_t nn = 0, nf = 0;
        float    pk = 0;
        memset(&r, 0, sizeof(r));
        r.cell_id = ids[pick];
        for (uint32_t i = 0; i < ncands; i++) {
          if (cands[i].cell_id != ids[pick]) {
            continue;
          }
          nn += SRSRAN_CP_ISNORM(cands[i].cp) ? 1 : 0;
          nf += cands[i].frame_type == SRSRAN_FDD ? 1 : 0;
          pk += cands[i].peak;
          r.psr = cands[i].psr;
          r.cfo = cands[i].cfo;
        }
        r.cp         = nn > cnt[pick] / 2 ? SRSRAN_CP_NORM : SRSRAN_CP_EXT;
        r.frame_type = nf > cnt[pick] / 2 ? SRSRAN_FDD : SRSRAN_TDD;
        r.peak       = pk / (float)cnt[pick];
        r.mode       = (float)cnt[pick] / (float)ncands;
      }
      rc = process_cell(&s, n, n_id_2, &r, frames_used, pbch_frames, (int)cnt[pick], ncands);
    }
    free(cands);
  }

  free(buf);
  return rc;
}
