// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2013-2023 Software Radio Systems Limited
// Copyright 2026 The cellscan authors
// Adapted from srsRAN_4G lib/src/phy/sync/test/ssb_file_test.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
/**
 * nr_ssb_windows_file -- many-window NR SSB search + PBCH-MIB unpack over one
 * cf32_le file, one process per (SCS, duplex) hypothesis.
 *
 * docs/ARCHITECTURE.md D73 (M29). This is NOT a decoder. For every window it
 * performs exactly the sequence lib/src/phy/sync/test/ssb_file_test.c
 * performs on a file holding just that window, calling only srsRAN's own
 * functions: srsran_ssb_init / srsran_ssb_set_cfg, srsran_ssb_csi_search,
 * srsran_ssb_search, srsran_pbch_msg_nr_mib_unpack, and the same
 * srsran_csi_meas_info / srsran_pbch_msg_info / srsran_pbch_msg_nr_mib_info
 * formatters. It contains no channel decoder and no ASN.1 code.
 *
 * Per-window state: the SSB object is freed and re-initialised for every
 * window (as a fresh ssb_file_test process would), and every result struct is
 * zero-initialised per window, so no window's result can depend on a
 * previous window.
 *
 * Output: one JSON object per line on stdout. "text" is byte-for-byte what
 * ssb_file_test -v prints on stdout for that window (the "[INFO]: " lines),
 * so cellscan's existing parser reads it unchanged (stock's stderr ERROR line
 * for a non-MIB payload is not in "text"; it is the "diagnostic" field); the other fields are the
 * same values at full precision, for comparison.
 *
 * Exit status: 0 all windows processed (a crc=KO window is not an error);
 * 2 argument error; 3 I/O error (open, seek, short read); 4 an srsRAN search
 * error on a window (an error record is written first). Diagnostics on stderr.
 */
#include "srsran/phy/sync/ssb.h"
#include "srsran/phy/utils/vector.h"
#include <complex.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#define EXIT_ARGS 2
#define EXIT_IO 3
#define EXIT_SEARCH 4

static void usage(const char* prog)
{
  fprintf(stderr,
          "Usage: %s -i file.cf32 -r srate_hz -f centre_hz -F ssb_hz -n window_samples -c window_count\n"
          "          [-o first_offset_samples=0] [-t stride_samples=n] [-s 15|30 =30] [-d tdd|fdd =tdd] [-p A|B|C =C] [-S]\n"
          "  -p SS block pattern case (srsran_ssb_pattern_t A/B/C); default C, which is what the stock\n"
          "     ssb_file_test always configures. Output is unchanged when -p is not given.\n"
          "  -S stop after the first window whose PBCH CRC is OK (ssb_file_test_runner stop_on_first_decode)\n",
          prog);
}

static void print_json_string(const char* s)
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

static void print_json_float(const char* key, float v)
{
  if (isfinite(v)) {
    printf(",\"%s\":%.9g", key, (double)v);
  } else {
    printf(",\"%s\":null", key);
  }
}

static void print_meas(const char* prefix, const srsran_csi_trs_measurements_t* m)
{
  char key[64];
  struct {
    const char* name;
    float       v;
  } f[] = {{"rsrp", m->rsrp},       {"rsrp_dB", m->rsrp_dB},   {"epre", m->epre},
           {"epre_dB", m->epre_dB}, {"n0", m->n0},             {"n0_dB", m->n0_dB},
           {"snr_dB", m->snr_dB},   {"cfo_hz", m->cfo_hz},     {"cfo_hz_max", m->cfo_hz_max},
           {"delay_us", m->delay_us}};
  for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); i++) {
    snprintf(key, sizeof(key), "%s_%s", prefix, f[i].name);
    print_json_float(key, f[i].v);
  }
  printf(",\"%s_nof_re\":%" PRIu32, prefix, m->nof_re);
}

int main(int argc, char** argv)
{
  const char*   filename   = NULL;
  double        srate_hz   = NAN;
  double        centre_hz  = NAN;
  double        ssb_hz     = NAN;
  long long     n_samples  = 0;
  long long     count      = 0;
  long long     offset     = 0;
  long long     stride     = -1;
  int           scs_khz    = 30;
  const char*   duplex     = "tdd";
  const char*   pattern_arg = "C";
  int           stop_crc   = 0;
  int           opt;

  while ((opt = getopt(argc, argv, "i:r:f:F:n:c:o:t:s:d:p:S")) != -1) {
    switch (opt) {
      case 'i': filename = optarg; break;
      case 'r': srate_hz = strtod(optarg, NULL); break;
      case 'f': centre_hz = strtod(optarg, NULL); break;
      case 'F': ssb_hz = strtod(optarg, NULL); break;
      case 'n': n_samples = strtoll(optarg, NULL, 10); break;
      case 'c': count = strtoll(optarg, NULL, 10); break;
      case 'o': offset = strtoll(optarg, NULL, 10); break;
      case 't': stride = strtoll(optarg, NULL, 10); break;
      case 's': scs_khz = (int)strtol(optarg, NULL, 10); break;
      case 'd': duplex = optarg; break;
      case 'p': pattern_arg = optarg; break;
      case 'S': stop_crc = 1; break;
      default: usage(argv[0]); return EXIT_ARGS;
    }
  }
  if (stride < 0) {
    stride = n_samples;
  }
  if (filename == NULL || !isnormal(srate_hz) || !isnormal(centre_hz) || !isnormal(ssb_hz) || n_samples <= 0 ||
      count <= 0 || offset < 0 || stride <= 0 || n_samples > UINT32_MAX) {
    fprintf(stderr, "nr_ssb_windows_file: invalid or missing arguments\n");
    usage(argv[0]);
    return EXIT_ARGS;
  }
  if (scs_khz != 15 && scs_khz != 30) {
    fprintf(stderr, "nr_ssb_windows_file: -s must be 15 or 30, got %d\n", scs_khz);
    return EXIT_ARGS;
  }
  srsran_duplex_mode_t duplex_mode;
  if (strcmp(duplex, "tdd") == 0) {
    duplex_mode = SRSRAN_DUPLEX_MODE_TDD;
  } else if (strcmp(duplex, "fdd") == 0) {
    duplex_mode = SRSRAN_DUPLEX_MODE_FDD;
  } else {
    fprintf(stderr, "nr_ssb_windows_file: -d must be tdd or fdd, got '%s'\n", duplex);
    return EXIT_ARGS;
  }
  // ssb_file_test.c: the pattern is the static default Case C for both SCS values;
  // that stays this tool's default. -p sets srsRAN's own pattern field (docs/ARCHITECTURE.md D81).
  srsran_ssb_pattern_t pattern;
  if (strcmp(pattern_arg, "C") == 0) {
    pattern = SRSRAN_SSB_PATTERN_C;
  } else if (strcmp(pattern_arg, "A") == 0) {
    pattern = SRSRAN_SSB_PATTERN_A;
  } else if (strcmp(pattern_arg, "B") == 0) {
    pattern = SRSRAN_SSB_PATTERN_B;
  } else {
    fprintf(stderr, "nr_ssb_windows_file: -p must be A, B or C, got '%s'\n", pattern_arg);
    return EXIT_ARGS;
  }
  const srsran_subcarrier_spacing_t scs =
      scs_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;

  FILE* f = fopen(filename, "rb");
  if (f == NULL) {
    fprintf(stderr, "nr_ssb_windows_file: cannot open %s: %s\n", filename, strerror(errno));
    return EXIT_IO;
  }

  cf_t* buffer = srsran_vec_cf_malloc((uint32_t)n_samples);
  if (buffer == NULL) {
    fprintf(stderr, "nr_ssb_windows_file: malloc of %lld samples failed\n", n_samples);
    fclose(f);
    return EXIT_IO;
  }

  int rc = 0;
  for (long long w = 0; w < count; w++) {
    long long start = offset + w * stride;
    if (fseeko(f, (off_t)start * (off_t)sizeof(cf_t), SEEK_SET) != 0) {
      fprintf(stderr, "nr_ssb_windows_file: seek to sample %lld failed: %s\n", start, strerror(errno));
      rc = EXIT_IO;
      break;
    }
    size_t got = fread(buffer, sizeof(cf_t), (size_t)n_samples, f);
    if (got != (size_t)n_samples) {
      fprintf(stderr, "nr_ssb_windows_file: short read at window %lld (sample %lld): got %zu of %lld samples\n", w,
              start, got, n_samples);
      rc = EXIT_IO;
      break;
    }

    // Fresh state per window, exactly as a new ssb_file_test process has it.
    srsran_ssb_t                  ssb = {};
    srsran_ssb_args_t             ssb_args = {};
    srsran_ssb_cfg_t              ssb_cfg  = {};
    uint32_t                      N_id     = 0;
    srsran_csi_trs_measurements_t meas     = {};
    srsran_ssb_search_res_t       res      = {};
    srsran_mib_nr_t               mib      = {};
    char                          str[512]      = {};
    char                          mib_info[512] = {};
    char                          text[2048]    = {};
    const char*                   err           = NULL;
    int                           mib_ok        = 0;
    int                           searched      = 0;

    ssb_args.enable_decode = true;
    ssb_args.enable_search = true;
    if (srsran_ssb_init(&ssb, &ssb_args) < SRSRAN_SUCCESS) {
      err = "srsran_ssb_init failed";
    } else {
      ssb_cfg.srate_hz       = srate_hz;
      ssb_cfg.center_freq_hz = centre_hz;
      ssb_cfg.ssb_freq_hz    = ssb_hz;
      ssb_cfg.scs            = scs;
      ssb_cfg.pattern        = pattern;
      ssb_cfg.duplex_mode    = duplex_mode;
      if (srsran_ssb_set_cfg(&ssb, &ssb_cfg) < SRSRAN_SUCCESS) {
        err = "srsran_ssb_set_cfg failed";
      } else if (srsran_ssb_csi_search(&ssb, buffer, (uint32_t)n_samples, &N_id, &meas) < SRSRAN_SUCCESS) {
        err = "srsran_ssb_csi_search failed";
      } else if (srsran_ssb_search(&ssb, buffer, (uint32_t)n_samples, &res) < SRSRAN_SUCCESS) {
        err = "srsran_ssb_search failed";
      } else {
        searched = 1;
      }
    }

    size_t tl = 0;
    if (err == NULL) {
      // The three INFO lines of ssb_file_test.c, same functions and format strings.
      srsran_csi_meas_info(&meas, str, sizeof(str));
      tl += (size_t)snprintf(text + tl, sizeof(text) - tl, "[INFO]: measure - search pci=%d %s\n", N_id, str);
      srsran_pbch_msg_info(&res.pbch_msg, str, sizeof(str));
      tl += (size_t)snprintf(text + tl,
                             sizeof(text) - tl,
                             "[INFO]: search - t_offset=%d pci=%d %s crc=%s\n",
                             res.t_offset,
                             res.N_id,
                             str,
                             res.pbch_msg.crc ? "OK" : "KO");
      if (srsran_pbch_msg_nr_mib_unpack(&res.pbch_msg, &mib) >= SRSRAN_SUCCESS) {
        mib_ok = 1;
        srsran_pbch_msg_nr_mib_info(&mib, mib_info, sizeof(mib_info));
        tl += (size_t)snprintf(text + tl, sizeof(text) - tl, "[INFO]: PBCH-MIB: %s\n", mib_info);
      }
    }

    printf("{\"window\":%lld,\"start_sample\":%lld,\"nof_samples\":%lld", w, start, n_samples);
    if (err != NULL) {
      printf(",\"status\":\"error\",\"error\":");
      print_json_string(err);
    } else {
      // status mirrors ssb_file_test's exit: 0 normally, 255 when the PBCH
      // payload is not a MIB (the search line was still printed).
      printf(",\"status\":\"%s\",\"exit_equivalent\":%d", mib_ok ? "ok" : "mib_unpack_failed", mib_ok ? 0 : 255);
      if (!mib_ok) {
        // Stock ssb_file_test prints this ERROR on stderr (not on its stdout
        // INFO lines); "text" carries stdout only, so it is recorded here.
        printf(",\"diagnostic\":\"Error unpacking PBCH-MIB\"");
      }
      printf(",\"csi_pci\":%" PRIu32 ",\"pci\":%" PRIu32 ",\"t_offset\":%" PRIu32 ",\"crc\":%s", N_id, res.N_id,
             res.t_offset, res.pbch_msg.crc ? "true" : "false");
      printf(",\"sfn_4lsb\":%u,\"ssb_idx\":%u,\"k_ssb_msb\":%u,\"hrf\":%s", (unsigned)res.pbch_msg.sfn_4lsb,
             (unsigned)res.pbch_msg.ssb_idx, (unsigned)res.pbch_msg.k_ssb_msb, res.pbch_msg.hrf ? "true" : "false");
      printf(",\"payload_hex\":\"");
      for (int i = 0; i < SRSRAN_PBCH_MSG_NR_SZ; i++) {
        printf("%02x", res.pbch_msg.payload[i]);
      }
      printf("\"");
      print_meas("csi", &meas);
      print_meas("search", &res.measurements);
      printf(",\"text\":");
      print_json_string(text);
    }
    printf("}\n");
    fflush(stdout);

    srsran_ssb_free(&ssb);

    if (err != NULL) {
      fprintf(stderr, "nr_ssb_windows_file: window %lld (sample %lld): %s\n", w, start, err);
      rc = EXIT_SEARCH;
      break;
    }
    if (stop_crc && searched && res.pbch_msg.crc) {
      break;
    }
  }

  free(buffer);
  fclose(f);
  return rc;
}
