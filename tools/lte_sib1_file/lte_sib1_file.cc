// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2013-2023 Software Radio Systems Limited
// Copyright 2026 The cellscan authors
// Adapted from srsRAN_4G lib/examples/pdsch_ue.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
// Adapted from srsRAN_4G lib/examples/cell_search.c at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16
// lte_sib1_file.cc -- file-based LTE MIB + SIB1 decoder on srsRAN_4G's own libraries.
//
// See tools/lte_sib1_file/README.md for the output schema and supported behavior.
//
// Glue only. Every PHY and RRC step is a srsRAN_4G library call:
//   callback-mode srsran_ue_sync (PCI locked) -> srsran_ue_mib -> srsran_ue_dl (configured from the
//   decoded MIB) -> srsran_ue_dl_find_and_decode (SI-RNTI, subframe 5 of even SFNs) ->
//   asn1::rrc::bcch_dl_sch_msg_s::unpack -> SIB1 fields.
// There is no turbo/convolutional decoder and no ASN.1 unpacker in this file.
// Single thread, one pass over the file, terminates at EOF, no sleeps, no real-time pacing.
//
// One invocation decodes one (file, PCI) hypothesis. Several cells on one carrier are several
// invocations, each reported separately; there is no choice between PCIs here.
//
// Output: one JSON object per line on stdout (schema version SCHEMA_VERSION). A field the tool did not
// decode is null, never a default. Exit status: 0 whenever the file was processed
// to its end (whatever the result), 2 for a usage error, 3 for an I/O or library-initialisation error.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>

#include "srsran/asn1/rrc.h"
extern "C" {
#include "srsran/phy/common/phy_common.h"
#include "srsran/phy/ue/ue_dl.h"
#include "srsran/phy/ue/ue_mib.h"
#include "srsran/phy/ue/ue_sync.h"
#include "srsran/phy/utils/debug.h"
#include "srsran/phy/utils/vector.h"
}
#include "srsran/srslog/srslog.h"

using namespace asn1;
using namespace asn1::rrc;

// ------------------------------------------------------------------------------------------------
// Constants. cellscan/model/lte_constants.py is the project's source of truth for
// the radio values below; they are mirrored here with the same citations and are cross-checked by
// tests/test_lte_sib1_tool.py.
// ------------------------------------------------------------------------------------------------

// Output schema version. Bump on any change to an event's fields or meaning; the Python parser
// (cellscan/decoders/lte/sib1_tool.py) refuses a version it does not know.
static const int SCHEMA_VERSION = 1;

static const char* const TOOL_NAME = "lte_sib1_file";

// Channel bandwidth <-> transmission bandwidth configuration N_RB <-> standard sample rate.
// N_RB per 3GPP TS 36.101 section 5.6 (Table 5.6-1: 1.4/3/5/10/15/20 MHz -> 6/15/25/50/75/100) and
// TS 36.331 section 6.2.2 (MIB dl-Bandwidth ENUMERATED {n6, n15, n25, n50, n75, n100}). Sample rate =
// 15 kHz (TS 36.211 section 6.12, Table 6.12-1) x FFT size 128/256/512/1024/1536/2048, i.e.
// 1.92/3.84/7.68/15.36/23.04/30.72 MS/s; the FFT sizes are an implementation choice that
// docs/HARDWARE_NOTES.md section 4 and srsRAN's srsran_symbol_sz() (with
// srsran_use_standard_symbol_size(true)) both fix. TODO(spec): the TS 36.104 annex table that lists
// the sampling rates per bandwidth has not been read this session.
struct PrbRate {
  uint32_t prb;
  double   rate_hz;
};
static const PrbRate PRB_RATE_TABLE[] = {
    {6, 1.92e6}, {15, 3.84e6}, {25, 7.68e6}, {50, 15.36e6}, {75, 23.04e6}, {100, 30.72e6}};
static const double RATE_TOLERANCE_HZ = 1.0;  // a verified capture rate is exact; this only absorbs printf round-trips

// TS 36.211 section 6.11: 168 physical-layer cell-identity groups x 3 identities = 504 PCIs (0..503).
static const int PCI_COUNT = 504;

// TS 36.212 Table 5.3.1.1-1: the PBCH CRC mask is selected by 1, 2 or 4 transmit antenna ports.
static const uint32_t PBCH_PORTS[] = {1, 2, 4};

// TS 36.331 section 5.2.1.2 / TS 36.321 section 5.3.1 (as used by srsue mac.cc:281-283 and
// srsRAN pdsch_ue.c:766): SIB1 is carried in subframe 5 of every even SFN.
static const uint32_t SIB1_SF_IDX = 5;
// TS 36.331 MasterInformationBlock: 8 MSBs of the 10-bit SFN in the MIB, the 2 LSBs implied by the
// PBCH 40 ms position (srsRAN sfn_offset) -> SFN modulus 1024.
static const uint32_t SFN_MODULUS = 1024;
// TS 36.211 section 4.1: a radio frame is 10 subframes of 1 ms.
static const uint32_t SUBFRAMES_PER_FRAME = 10;
// srsue defaults (ue_phy_interfaces.h:64) for the PDSCH decoder: max turbo iterations.
static const uint32_t PDSCH_MAX_ITS = 8;
// --harq-combine: SIB1 repeats within an 80 ms window (8 radio frames). Four occasions per window,
// SFN mod 8 = 0, 2, 4, 6, with RV 0, 2, 3, 1. Library evidence (the only source read in this repo): the RV rule
// is srsRAN lib/src/phy/ue/ue_dl.c:1476-1480 and srsue dl_harq.cc new_grant_dl, k = (SFN/2) % 4,
// rv = ceil(1.5 k) % 4. TODO(spec): TS 36.331 section 5.2.1.2 and TS 36.321 section 5.3.1 (the 80 ms
// SI-window and RV rules) were not read in this repository; the figure rests on the library implementation.
static const uint32_t SIB1_WINDOW_FRAMES = 8;
// Synthetic cell used only by --warmup to make the library plan every FFT a decode would need.
static const uint32_t WARMUP_NOF_PORTS = 2;

// Violation codes, shared with cellscan/decoders/lte/sib1_tool.py (D48's vocabulary extended).
static const char* const V_PRB_NOT_ENCODABLE = "dl_prb_not_mib_encodable";
static const char* const V_PRB_NE_FILE_RATE  = "prb_ne_file_rate";
static const char* const V_PORTS_NOT_MASK    = "n_ports_not_pbch_crc_mask";
static const char* const V_CONFIG_INCONSIST  = "config_inconsistent";
static const char* const V_SFN_INCONSIST     = "sfn_inconsistent";

// Output-size bounds for a 10 s file (counts in the summary are always complete).
static const uint64_t MIB_EVENT_LIMIT     = 32;  // accepted `mib` lines
static const uint64_t REJECT_EVENT_LIMIT  = 32;  // `mib_rejected` lines
static const uint64_t ATTEMPT_EVENT_LIMIT = 16;  // `sib1_attempt` lines
static const size_t   PAYLOAD_LIMIT       = 16;  // distinct SIB1 payloads tracked

// ------------------------------------------------------------------------------------------------
// File stream (callback-mode receive)
// ------------------------------------------------------------------------------------------------
struct stream_t {
  FILE*    f       = nullptr;
  uint64_t pos     = 0;  // samples consumed so far
  uint64_t n_total = 0;  // samples in the file
  bool     eof     = false;
  uint64_t max_pos = UINT64_MAX;
};

static int recv_cb(void* h, cf_t* data[SRSRAN_MAX_CHANNELS], uint32_t nsamples, srsran_timestamp_t* t)
{
  (void)t;
  stream_t* s = (stream_t*)h;
  if (s->pos + nsamples > s->n_total || s->pos + nsamples > s->max_pos) {
    s->eof = true;
    return SRSRAN_ERROR_RX_EOF;
  }
  if (data != nullptr && data[0] != nullptr) {
    if (fread(data[0], sizeof(cf_t), nsamples, s->f) != nsamples) {
      s->eof = true;
      return SRSRAN_ERROR_RX_EOF;
    }
  } else {
    // ue_sync also calls back with NULL buffers when it discards samples: skip, do not copy.
    if (fseeko(s->f, (off_t)nsamples * (off_t)sizeof(cf_t), SEEK_CUR) != 0) {
      s->eof = true;
      return SRSRAN_ERROR_RX_EOF;
    }
  }
  s->pos += nsamples;
  return (int)nsamples;
}

static bool verbose = false;
static void log_handler(phy_logger_level_t level, void* ctx, char* str)
{
  (void)level;
  (void)ctx;
  if (verbose) {
    fprintf(stderr, "%s", str);
  }
}

// ------------------------------------------------------------------------------------------------
// Small helpers
// ------------------------------------------------------------------------------------------------
static std::string hex_of(const uint8_t* p, size_t n)
{
  static const char* d = "0123456789abcdef";
  std::string        s;
  for (size_t i = 0; i < n; i++) {
    s += d[p[i] >> 4];
    s += d[p[i] & 15];
  }
  return s;
}

static double now_s()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// A JSON number, or null for a value that is not finite (printf would otherwise emit "nan"/"inf",
// which is not JSON).
static std::string jnum(double v, const char* fmt = "%.1f")
{
  if (!std::isfinite(v)) {
    return "null";
  }
  char buf[64];
  snprintf(buf, sizeof(buf), fmt, v);
  return buf;
}

static std::string ju(unsigned long long v)
{
  return std::to_string(v);
}

static std::string jstr(const std::string& s)
{
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if ((unsigned char)c < 0x20) {
      char b[8];
      snprintf(b, sizeof(b), "\\u%04x", (unsigned)c);
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}

static const char* phich_len_str(srsran_phich_length_t l)
{
  return l == SRSRAN_PHICH_EXT ? "extended" : "normal";
}

static const char* phich_res_str(srsran_phich_r_t r)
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

static bool prb_in_table(uint32_t prb)
{
  for (const PrbRate& e : PRB_RATE_TABLE) {
    if (e.prb == prb) {
      return true;
    }
  }
  return false;
}

static double rate_for_prb(uint32_t prb)
{
  for (const PrbRate& e : PRB_RATE_TABLE) {
    if (e.prb == prb) {
      return e.rate_hz;
    }
  }
  return 0.0;
}

static bool ports_in_mask_set(uint32_t n)
{
  for (uint32_t p : PBCH_PORTS) {
    if (p == n) {
      return true;
    }
  }
  return false;
}

static void usage(const char* p)
{
  fprintf(stderr,
          "usage: %s --input FILE --rate HZ --pci N --prb N [--frame-type fdd|tdd] [--cfo-hz F] [--max-frames N] "
          "[--harq-combine] [--min-sss-ratio R] [--verbose]\n"
          "       %s --warmup --prb N [--frame-type fdd|tdd]\n"
          "One invocation decodes one (file, PCI) hypothesis; run it once per PCI.\n",
          p,
          p);
}

static bool parse_long(const char* s, long* out)
{
  char* end = nullptr;
  long  v   = strtol(s, &end, 10);
  if (end == s || *end != '\0') {
    return false;
  }
  *out = v;
  return true;
}

static bool parse_double(const char* s, double* out)
{
  char*  end = nullptr;
  double v   = strtod(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(v)) {
    return false;
  }
  *out = v;
  return true;
}

// One CRC-passing MIB's per-pass domain violations (everything that needs no history).
static std::vector<const char*> mib_pass_violations(uint32_t mib_prb, uint32_t mib_ports, uint32_t file_prb)
{
  std::vector<const char*> v;
  if (!prb_in_table(mib_prb)) {
    v.push_back(V_PRB_NOT_ENCODABLE);  // srsRAN unpacks the two unencodable codepoints to 125 / 150
  }
  if (mib_prb != file_prb) {
    v.push_back(V_PRB_NE_FILE_RATE);
  }
  if (!ports_in_mask_set(mib_ports)) {
    v.push_back(V_PORTS_NOT_MASK);
  }
  return v;
}

struct PayloadStat {
  std::string hex;
  uint64_t    count     = 0;
  uint32_t    first_sfn = 0;
};

int main(int argc, char** argv)
{
  const char* input      = nullptr;
  double      rate       = 0;
  long        pci        = -1;
  long        prb_arg    = -1;
  bool        tdd        = false;
  bool        have_cfo   = false;
  double      cfo_hz     = 0;
  long        max_frames = -1;
  bool        warmup     = false;
  bool        harq_combine   = false;  // --harq-combine: keep the softbuffer across one 80 ms window
  double      min_sss_ratio  = 0;      // --min-sss-ratio: reject a ue_sync lock whose SSS ratio is below this (0 = off)

  for (int i = 1; i < argc; i++) {
    std::string a  = argv[i];
    auto        nx = [&](void) -> const char* {
      if (i + 1 >= argc) {
        usage(argv[0]);
        exit(2);
      }
      return argv[++i];
    };
    if (a == "--input") {
      input = nx();
    } else if (a == "--rate") {
      if (!parse_double(nx(), &rate)) {
        usage(argv[0]);
        return 2;
      }
    } else if (a == "--pci") {
      if (pci != -1 || !parse_long(nx(), &pci)) {  // repeated --pci: one invocation = one PCI
        usage(argv[0]);
        return 2;
      }
    } else if (a == "--prb") {
      if (!parse_long(nx(), &prb_arg)) {
        usage(argv[0]);
        return 2;
      }
    } else if (a == "--frame-type") {
      std::string v = nx();
      if (v != "fdd" && v != "tdd") {
        usage(argv[0]);
        return 2;
      }
      tdd = v == "tdd";
    } else if (a == "--cfo-hz") {
      if (!parse_double(nx(), &cfo_hz)) {
        usage(argv[0]);
        return 2;
      }
      have_cfo = true;
    } else if (a == "--max-frames") {
      if (!parse_long(nx(), &max_frames) || max_frames <= 0) {
        usage(argv[0]);
        return 2;
      }
    } else if (a == "--warmup") {
      warmup = true;
    } else if (a == "--verbose") {
      verbose = true;
    } else if (a == "--harq-combine") {
      harq_combine = true;
    } else if (a == "--min-sss-ratio") {
      if (!parse_double(nx(), &min_sss_ratio) || min_sss_ratio < 0) {
        usage(argv[0]);
        return 2;
      }
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (warmup) {
    if (pci < 0) {
      pci = 0;
    }
    if (prb_arg > 0 && rate <= 0) {
      rate = rate_for_prb((uint32_t)prb_arg);
    }
    input = input ? input : "";
  }
  if (!input || rate <= 0 || pci < 0 || pci >= PCI_COUNT || prb_arg <= 0 || !prb_in_table((uint32_t)prb_arg)) {
    usage(argv[0]);
    return 2;
  }
  const uint32_t prb = (uint32_t)prb_arg;

  const char* frame_type_str = tdd ? "tdd" : "fdd";
  printf("{\"event\":\"start\",\"schema\":%d,\"tool\":%s,\"pci\":%ld,\"prb\":%u,\"rate_hz\":%s,\"frame_type\":\"%s\","
         "\"cfo_hint_hz\":%s,\"max_frames\":%s,\"warmup\":%s%s%s}\n",
         SCHEMA_VERSION,
         jstr(TOOL_NAME).c_str(),
         pci,
         prb,
         jnum(rate, "%.0f").c_str(),
         frame_type_str,
         have_cfo ? jnum(cfo_hz).c_str() : "null",
         max_frames > 0 ? std::to_string(max_frames).c_str() : "null",
         warmup ? "true" : "false",
         harq_combine ? ",\"harq_combine\":true" : "",
         min_sss_ratio > 0 ? (",\"min_sss_ratio\":" + jnum(min_sss_ratio, "%.6g")).c_str() : "");

  // The file's rate must be the cell's standard rate: srsRAN's FFT size, and so the symbol timing, is a
  // function of N_RB, and the library is told to use the standard (3/4) sizes for 75 PRB (quirk 4).
  srsran_use_standard_symbol_size(true);
  srsran_phy_log_register_handler(nullptr, log_handler);
  if (verbose) {
    increase_srsran_verbose_level();
  }
  // The ASN.1 library logs unpack failures through srslog; keep it silent (its backend is never started).
  srslog::fetch_basic_logger("ASN1", false).set_level(srslog::basic_levels::none);

  const int fft_size = srsran_symbol_sz(prb);
  if (!srsran_nofprb_isvalid(prb) || fabs(15000.0 * fft_size - rate_for_prb(prb)) > RATE_TOLERANCE_HZ) {
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"bad_args\",\"detail\":%s}\n",
           SCHEMA_VERSION,
           jstr("srsRAN symbol size disagrees with the sample-rate table").c_str());
    return 2;
  }
  if (fabs(rate_for_prb(prb) - rate) > RATE_TOLERANCE_HZ) {
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"bad_args\",\"detail\":%s}\n",
           SCHEMA_VERSION,
           jstr("prb " + std::to_string(prb) + " implies " + jnum(rate_for_prb(prb), "%.0f") + " Hz, file rate " +
                jnum(rate, "%.0f"))
               .c_str());
    return 2;
  }
  const uint32_t sf_len = SRSRAN_SF_LEN(fft_size);

  stream_t st;
  if (!warmup) {
    st.f = fopen(input, "rb");
    if (!st.f) {
      fprintf(stderr, "cannot open %s\n", input);
      printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"io_error\",\"detail\":\"cannot open input\"}\n",
             SCHEMA_VERSION);
      return 3;
    }
    struct stat sb;
    if (fstat(fileno(st.f), &sb) != 0) {
      fprintf(stderr, "cannot stat %s\n", input);
      printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"io_error\",\"detail\":\"cannot stat input\"}\n",
             SCHEMA_VERSION);
      return 3;
    }
    st.n_total = (uint64_t)sb.st_size / sizeof(cf_t);
    if (max_frames > 0) {
      st.max_pos = (uint64_t)max_frames * SUBFRAMES_PER_FRAME * sf_len;
    }
    setvbuf(st.f, nullptr, _IOFBF, 1 << 22);
  }

  // ---- ue_sync, PCI locked (callback mode, cell known => 1 ms basis, ue_sync.c:313-410)
  const uint32_t max_samples                    = 3 * SRSRAN_SF_LEN_PRB(prb);
  cf_t*          sf_buffer[SRSRAN_MAX_CHANNELS] = {};
  sf_buffer[0]                                  = srsran_vec_cf_malloc(max_samples);
  srsran_vec_cf_zero(sf_buffer[0], max_samples);

  srsran_ue_sync_t ue_sync;
  if (srsran_ue_sync_init_multi(&ue_sync, prb, false, recv_cb, 1, &st)) {
    fprintf(stderr, "ue_sync init failed\n");
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"init_failed\",\"detail\":\"ue_sync_init\"}\n",
           SCHEMA_VERSION);
    return 3;
  }
  srsran_cell_t cell = {};
  cell.id            = (uint32_t)pci;
  cell.cp            = SRSRAN_CP_NORM;
  cell.frame_type    = tdd ? SRSRAN_TDD : SRSRAN_FDD;
  cell.nof_prb       = prb;
  cell.nof_ports     = 0;  // blind in the MIB stage (ue_mib.c: ports = 0 tries 1/2/4)
  if (srsran_ue_sync_set_cell(&ue_sync, cell)) {
    fprintf(stderr, "ue_sync set_cell failed\n");
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"init_failed\",\"detail\":\"ue_sync_set_cell\"}\n",
           SCHEMA_VERSION);
    return 3;
  }
  // CFO hint, same block as srsue sync.cc:set_ue_sync_opts (only for a normal, non-zero value)
  if (have_cfo && std::isnormal(cfo_hz)) {
    srsran_ue_sync_cfo_reset(&ue_sync, (float)cfo_hz);
    ue_sync.cfo_current_value       = (float)cfo_hz / 15000;
    ue_sync.cfo_is_copied           = true;
    ue_sync.cfo_correct_enable_find = true;
    srsran_sync_set_cfo_cp_enable(&ue_sync.sfind, false, 0);
  }
  srsran_ue_sync_reset(&ue_sync);

  // ---- ue_mib on the same buffer (srsue sfn_sync.cc uses the identical arrangement)
  srsran_ue_mib_t ue_mib;
  if (srsran_ue_mib_init(&ue_mib, sf_buffer[0], prb) || srsran_ue_mib_set_cell(&ue_mib, cell)) {
    fprintf(stderr, "ue_mib init failed\n");
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"init_failed\",\"detail\":\"ue_mib_init\"}\n",
           SCHEMA_VERSION);
    return 3;
  }

  // ---- ue_dl is created only after the first accepted MIB, so it is configured from the decoded cell.
  // srsran_ue_dl_set_cell ignores a second call with the same PCI (ue_dl.c:~190), so it cannot be re-used to
  // apply a changed PHICH/ports (quirk 1): later MIBs that disagree are rejected instead.
  srsran_ue_dl_t         ue_dl;
  bool                   ue_dl_ready = false;
  srsran_cell_t          dl_cell     = {};
  srsran_softbuffer_rx_t softbuf;
  srsran_softbuffer_rx_init(&softbuf, prb);

  if (warmup) {
    // Make the library plan every FFT a real decode creates (ue_sync, ue_mib and ue_dl at this N_RB), with no
    // IQ, so the wisdom file the process exports on exit holds them (README.md, FFTW).
    srsran_cell_t c = cell;
    c.nof_ports     = WARMUP_NOF_PORTS;
    int rc          = srsran_ue_dl_init(&ue_dl, sf_buffer, prb, 1) || srsran_ue_dl_set_cell(&ue_dl, c);
    if (rc) {
      printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"init_failed\",\"detail\":\"ue_dl_init\"}\n",
             SCHEMA_VERSION);
      return 3;
    }
    printf("{\"event\":\"summary\",\"schema\":%d,\"exit_reason\":\"warmup\",\"pci\":%ld,\"prb\":%u}\n",
           SCHEMA_VERSION,
           pci,
           prb);
    fflush(stdout);
    srsran_ue_dl_free(&ue_dl);
    srsran_ue_mib_free(&ue_mib);
    srsran_ue_sync_free(&ue_sync);
    return 0;
  }

  srsran_ue_dl_cfg_t ue_dl_cfg = {};
  srsran_pdsch_cfg_t pdsch_cfg = {};
  srsran_dl_sf_cfg_t dl_sf     = {};
  pdsch_cfg.softbuffers.rx[0]  = &softbuf;
  pdsch_cfg.rnti               = SRSRAN_SIRNTI;
  pdsch_cfg.csi_enable         = true;
  pdsch_cfg.max_nof_iterations = PDSCH_MAX_ITS;
  pdsch_cfg.decoder_type       = SRSRAN_MIMO_DECODER_MMSE;
  // chest config as srsue phy_common.cc:set_ue_dl_cfg
  ue_dl_cfg.chest_cfg.filter_coef[0]    = 0;
  ue_dl_cfg.chest_cfg.filter_type       = SRSRAN_CHEST_FILTER_GAUSS;
  ue_dl_cfg.chest_cfg.noise_alg         = SRSRAN_NOISE_ALG_REFS;
  ue_dl_cfg.chest_cfg.estimator_alg     = tdd ? SRSRAN_ESTIMATOR_ALG_INTERPOLATE : SRSRAN_ESTIMATOR_ALG_AVERAGE;  // cc_worker.cc:160
  ue_dl_cfg.chest_cfg.sync_error_enable = false;

  static uint8_t data_buf[SRSRAN_MAX_CODEWORDS][SRSRAN_MAX_PRB * 12 * 12 * 6 / 8 + 64];
  uint8_t*       data[SRSRAN_MAX_CODEWORDS] = {data_buf[0], data_buf[1]};

  // ---- counters / state
  const double t0 = now_s();
  uint64_t     subframes = 0, aligned_sf = 0, mib_attempts = 0, mib_crc_pass = 0, mib_accepted = 0, mib_rejected = 0,
           mib_sfn_agreements = 0, sib1_attempts = 0, dci_found = 0, pdsch_crc_pass = 0, sib1_unpacked = 0,
           other_bcch_unpacked = 0, unpack_fail = 0, sync_losses = 0, mib_events_out = 0, reject_events_out = 0,
           attempt_events_out = 0, payloads_dropped = 0;
  uint64_t rejected_by_code[5] = {0, 0, 0, 0, 0};  // order of REJECT_CODES
  static const char* const REJECT_CODES[5] = {
      V_PRB_NOT_ENCODABLE, V_PRB_NE_FILE_RATE, V_PORTS_NOT_MASK, V_CONFIG_INCONSIST, V_SFN_INCONSIST};
  bool        sfn_valid = false;
  uint32_t    sfn       = 0;
  bool        have_first_mib = false;
  std::string first_mib_json = "null";  // the first accepted MIB, for the summary
  std::vector<PayloadStat> payloads;
  const char*              exit_reason     = "eof";
  bool                     was_synced      = false;
  uint64_t                 first_sf0_start = UINT64_MAX;
  bool                     tdd_cfg_applied = false;
  // --harq-combine state. The softbuffer is srsRAN's own; this only decides when it is reset.
  int64_t  comb_window       = -1;  // sfn / SIB1_WINDOW_FRAMES whose transmissions the softbuffer holds (-1: none)
  bool     comb_done         = false;  // a CRC pass already happened in this window
  int64_t  comb_tbs          = -1;     // TBS of the transmissions accumulated so far (-1: none)
  int64_t  last_attempt_win  = -1;     // window last counted in sib1_windows_attempted (survives a loss of sync)
  int64_t  last_crc_win      = -1;     // window last counted in sib1_windows_crc_pass
  uint64_t sib1_windows_attempted = 0, sib1_windows_crc_pass = 0;
  uint64_t sync_locks_rejected = 0;    // --min-sss-ratio

  srsran_cell_t mib_cell = cell;  // mutated by srsran_pbch_mib_unpack

  while (true) {
    const srsran_ue_sync_state_t prev_state = ue_sync.state;
    int ret = srsran_ue_sync_zerocopy(&ue_sync, sf_buffer, max_samples);
    if (ret < 0) {
      exit_reason = st.eof ? "eof" : "sync_error";
      break;
    }
    if (min_sss_ratio > 0 && prev_state == SF_FIND && ue_sync.state == SF_TRACK) {
      // ue_sync has just accepted a PSS lock (ue_sync.c find_peak_ok). Its PCI-locked find accepts any SSS ratio
      // above 1.2 (sync.c:530-547), so a PSS peak belonging to another cell can be accepted on a noise-level SSS
      // correlation. Read the library's own SSS correlation ratio (public field sfind.sss_corr); below the
      // threshold, return the state machine to the find state (public field; ue_sync resets its own counters on
      // the next lock). Applies to every acquisition, including a re-lock after a loss of sync.
      if (ue_sync.sfind.sss_corr < (float)min_sss_ratio) {
        sync_locks_rejected++;
        ue_sync.state = SF_FIND;
      }
    }
    subframes++;
    if (ret != 1) {
      if (was_synced) {
        sync_losses++;
        sfn_valid = false;  // an SFN we can no longer count forward is not an SFN
        comb_window = -1;   // soft bits accumulated before a loss of sync are not trusted after it
        srsran_ue_mib_reset(&ue_mib);
      }
      was_synced = false;
      continue;
    }
    was_synced = true;
    aligned_sf++;
    uint32_t sf_idx = srsran_ue_sync_get_sfidx(&ue_sync);
    // SFN bookkeeping: advance when we pass subframe 0
    if (sfn_valid && sf_idx == 0) {
      sfn = (sfn + 1) % SFN_MODULUS;
    }
    const uint64_t sf_start = st.pos - sf_len;  // stream position where the subframe just returned started

    if (sf_idx == 0) {
      if (first_sf0_start == UINT64_MAX) {
        first_sf0_start = sf_start;
      }
      mib_attempts++;
      uint8_t  bch[SRSRAN_BCH_PAYLOAD_LEN];
      uint32_t nports  = 0;
      int      sfn_off = 0;
      int      n       = srsran_ue_mib_decode(&ue_mib, bch, &nports, &sfn_off);
      if (n < 0) {
        exit_reason = "mib_error";
        break;
      }
      if (n == SRSRAN_UE_MIB_FOUND) {
        mib_crc_pass++;
        uint32_t mib_sfn = 0;
        mib_cell         = cell;
        srsran_pbch_mib_unpack(bch, &mib_cell, &mib_sfn);
        const uint32_t this_sfn = (mib_sfn + sfn_off) % SFN_MODULUS;

        // Gate (study section 7). A CRC-16 pass is a necessary condition, not a sufficient one: srsRAN makes up to
        // ~90 blind PBCH decodes per frame, so a wrong PCI yields a legal-looking MIB about once per thousand tries.
        // A pass that fails any check is reported as `mib_rejected` with every violated code; it never touches the
        // SFN tracker, the ue_dl configuration or any counter but the rejection ones, and it never ends the run.
        std::vector<const char*> viol = mib_pass_violations(mib_cell.nof_prb, nports, prb);
        const bool config_differs =
            ue_dl_ready && (nports != dl_cell.nof_ports || mib_cell.phich_length != dl_cell.phich_length ||
                            mib_cell.phich_resources != dl_cell.phich_resources || mib_cell.nof_prb != dl_cell.nof_prb);
        if (config_differs) {
          viol.push_back(V_CONFIG_INCONSIST);
        }
        const bool sfn_checked = sfn_valid;
        if (sfn_checked && this_sfn != sfn) {
          viol.push_back(V_SFN_INCONSIST);
        }

        std::string common = "\"index\":" + ju(mib_crc_pass) + ",\"sfn\":" + ju(this_sfn) + ",\"prb\":" +
                             ju(mib_cell.nof_prb) + ",\"ports\":" + ju(nports) + ",\"phich_length\":\"" +
                             phich_len_str(mib_cell.phich_length) + "\",\"phich_resources\":\"" +
                             phich_res_str(mib_cell.phich_resources) + "\",\"cfo_hz\":" +
                             jnum(srsran_ue_sync_get_cfo(&ue_sync)) + ",\"sample_offset\":" +
                             std::to_string(srsran_ue_sync_get_last_sample_offset(&ue_sync)) +
                             ",\"sf0_start_sample\":" + ju(sf_start) + ",\"snr_db\":" + jnum(ue_mib.chest_res.snr_db);

        if (!viol.empty()) {
          mib_rejected++;
          std::string codes = "[";
          for (size_t k = 0; k < viol.size(); k++) {
            codes += (k ? ",\"" : "\"") + std::string(viol[k]) + "\"";
            for (int c = 0; c < 5; c++) {
              if (strcmp(viol[k], REJECT_CODES[c]) == 0) {
                rejected_by_code[c]++;
              }
            }
          }
          codes += "]";
          if (reject_events_out < REJECT_EVENT_LIMIT) {
            reject_events_out++;
            printf("{\"event\":\"mib_rejected\",%s,\"violations\":%s}\n", common.c_str(), codes.c_str());
          }
          continue;
        }

        mib_accepted++;
        if (sfn_checked) {
          mib_sfn_agreements++;  // an independent decode landed on exactly the SFN we counted forward to
        }
        if (mib_events_out < MIB_EVENT_LIMIT) {
          mib_events_out++;
          printf("{\"event\":\"mib\",%s,\"sfn_checked\":%s}\n", common.c_str(), sfn_checked ? "true" : "false");
        }
        if (!have_first_mib) {
          have_first_mib = true;
          first_mib_json = "{\"sfn\":" + ju(this_sfn) + ",\"prb\":" + ju(mib_cell.nof_prb) + ",\"ports\":" +
                           ju(nports) + ",\"phich_length\":\"" + phich_len_str(mib_cell.phich_length) +
                           "\",\"phich_resources\":\"" + phich_res_str(mib_cell.phich_resources) +
                           "\",\"cfo_hz\":" + jnum(srsran_ue_sync_get_cfo(&ue_sync)) +
                           ",\"snr_db\":" + jnum(ue_mib.chest_res.snr_db) + "}";
        }
        sfn       = this_sfn;
        sfn_valid = true;
        if (!ue_dl_ready) {
          srsran_cell_t c = mib_cell;
          c.nof_ports     = nports;
          c.id            = (uint32_t)pci;
          c.frame_type    = cell.frame_type;
          c.cp            = SRSRAN_CP_NORM;
          if (srsran_ue_dl_init(&ue_dl, sf_buffer, prb, 1) || srsran_ue_dl_set_cell(&ue_dl, c)) {
            exit_reason = "ue_dl_init_failed";
            break;
          }
          dl_cell     = c;
          ue_dl_ready = true;
        }
      }
    }

    // ---- SIB1 attempt (TS 36.331 5.2.1.2: subframe 5 of even SFNs)
    if (ue_dl_ready && sfn_valid && sf_idx == SIB1_SF_IDX && (sfn % 2) == 0) {
      sib1_attempts++;
      dl_sf.tti     = sfn * SUBFRAMES_PER_FRAME + sf_idx;
      dl_sf.sf_type = SRSRAN_SF_NORM;
      // TM1 for one port, else TM2 (transmit diversity) -- the only SI-RNTI-relevant schemes (pdsch_ue.c:797-798)
      ue_dl_cfg.cfg.tm = (dl_cell.nof_ports == 1) ? SRSRAN_TM1 : SRSRAN_TM2;
      bool acks[SRSRAN_MAX_CODEWORDS] = {false};
      memset(&pdsch_cfg.grant, 0, sizeof(pdsch_cfg.grant));
      int  n = 0;
      if (!harq_combine) {
        n = srsran_ue_dl_find_and_decode(&ue_dl, &dl_sf, &ue_dl_cfg, &pdsch_cfg, data, acks);
      } else {
        // srsran_ue_dl_find_and_decode (ue_dl.c:1410-1516) re-expressed with the same public library calls in the
        // same order, so that the softbuffer reset at ue_dl.c:1481 (every DCI hit) can be conditional. This is
        // orchestration, not decoder code: DCI search, grant, PDSCH/turbo decode and soft combining are all
        // srsRAN's. The RV rule (ue_dl.c:1476-1480) is the library's own, repeated here only because the inline
        // path must apply it where the library would.
        const int64_t win = sfn / SIB1_WINDOW_FRAMES;
        if (win != last_attempt_win) {
          last_attempt_win = win;
          sib1_windows_attempted++;
        }
        if (win != comb_window) {
          srsran_softbuffer_rx_reset(&softbuf);  // library reset: a new 80 ms window starts clean
          comb_window = win;
          comb_done   = false;
          comb_tbs    = -1;
        }
        srsran_dci_dl_t dci_dl[SRSRAN_MAX_DCI_MSG] = {};
        const uint32_t  mi_set_len = (dl_cell.frame_type == SRSRAN_TDD && !dl_sf.tdd_config.configured) ? 3 : 1;
        int             r          = 0;
        for (uint32_t i = 0; i < mi_set_len && !r; i++) {
          if (mi_set_len == 1) {
            srsran_ue_dl_set_mi_auto(&ue_dl);
          } else {
            srsran_ue_dl_set_mi_manual(&ue_dl, i);
          }
          if ((r = srsran_ue_dl_decode_fft_estimate(&ue_dl, &dl_sf, &ue_dl_cfg)) < 0) {
            break;
          }
          r = srsran_ue_dl_find_dl_dci(&ue_dl, &dl_sf, &ue_dl_cfg, pdsch_cfg.rnti, dci_dl);
        }
        n = r;
        if (r == 1) {
          if (srsran_ue_dl_dci_to_pdsch_grant(&ue_dl, &dl_sf, &ue_dl_cfg, &dci_dl[0], &pdsch_cfg.grant)) {
            n = SRSRAN_ERROR;
          } else if (pdsch_cfg.grant.tb[0].enabled) {
            if (pdsch_cfg.grant.tb[0].rv < 0) {  // ue_dl.c:1476-1480
              const uint32_t k         = (sfn / 2) % 4;
              pdsch_cfg.grant.tb[0].rv = ((uint32_t)ceilf((float)1.5 * k)) % 4;
            }
            const int64_t tbs = pdsch_cfg.grant.tb[0].tbs;
            if (comb_tbs != tbs) {
              // First grant of the window, or a TB-size change (srsue dl_harq.cc: a new size starts a new TB).
              srsran_softbuffer_rx_reset_tbs(&softbuf, (uint32_t)tbs);
            }
            comb_tbs = tbs;
            if (comb_done) {
              // srsue dl_harq.cc new_grant_dl: a window already acknowledged is a duplicate TB and is not decoded.
              acks[0] = false;
            } else {
              srsran_pdsch_res_t pdsch_res[SRSRAN_MAX_CODEWORDS];
              pdsch_res[0].payload = data[0];
              pdsch_res[0].crc     = false;
              if (srsran_ue_dl_decode_pdsch(&ue_dl, &dl_sf, &pdsch_cfg, pdsch_res)) {
                n = -1;
              }
              acks[0] = pdsch_res[0].crc;
              if (acks[0]) {
                comb_done = true;
                if (win != last_crc_win) {
                  last_crc_win = win;
                  sib1_windows_crc_pass++;
                }
              }
            }
          }
        }
      }
      bool dci = n > 0;
      if (dci) {
        dci_found++;
      }
      bool crc = dci && pdsch_cfg.grant.tb[0].enabled && acks[0];
      if (attempt_events_out < ATTEMPT_EVENT_LIMIT) {
        attempt_events_out++;
        printf("{\"event\":\"sib1_attempt\",\"index\":%llu,\"sfn\":%u,\"dci_found\":%s,\"rv\":%s,\"mcs\":%s,\"tbs\":%s,"
               "\"crc_ok\":%s,\"snr_db\":%s}\n",
               (unsigned long long)sib1_attempts,
               sfn,
               dci ? "true" : "false",
               dci ? std::to_string(pdsch_cfg.grant.tb[0].rv).c_str() : "null",
               dci ? std::to_string(pdsch_cfg.grant.tb[0].mcs_idx).c_str() : "null",
               dci ? std::to_string(pdsch_cfg.grant.tb[0].tbs).c_str() : "null",
               dci ? (crc ? "true" : "false") : "null",
               jnum(ue_dl.chest_res.snr_db).c_str());
      }
      if (crc) {
        pdsch_crc_pass++;
        const uint32_t    nbytes = pdsch_cfg.grant.tb[0].tbs / 8;
        const std::string ph     = hex_of(data[0], nbytes);
        bcch_dl_sch_msg_s msg;
        cbit_ref          bref(data[0], nbytes);
        SRSASN_CODE       err = msg.unpack(bref);
        if (err != SRSASN_SUCCESS || msg.msg.type().value != bcch_dl_sch_msg_type_c::types_opts::c1) {
          unpack_fail++;
        } else if (msg.msg.c1().type() != bcch_dl_sch_msg_type_c::c1_c_::types::sib_type1) {
          other_bcch_unpacked++;
        } else {
          sib1_unpacked++;
          // Count every CRC-passing SIB1; emit one `sib1` event per distinct payload, at first sight.
          PayloadStat* ps = nullptr;
          for (PayloadStat& p : payloads) {
            if (p.hex == ph) {
              ps = &p;
              break;
            }
          }
          if (ps) {
            ps->count++;
          } else if (payloads.size() >= PAYLOAD_LIMIT) {
            payloads_dropped++;
          } else {
            payloads.push_back(PayloadStat{ph, 1, sfn});
            const sib_type1_s& s1 = msg.msg.c1().sib_type1();
            std::string        plmns = "[";
            std::string        prev_mcc;
            for (uint32_t k = 0; k < s1.cell_access_related_info.plmn_id_list.size(); k++) {
              const plmn_id_s& p = s1.cell_access_related_info.plmn_id_list[k].plmn_id;
              std::string      mcc, mnc;
              if (p.mcc_present) {
                for (int d = 0; d < 3; d++) {  // TS 36.331 PLMN-Identity: MCC is SIZE (3) digits
                  mcc += char('0' + p.mcc[d]);
                }
                prev_mcc = mcc;
              } else {
                mcc = prev_mcc;  // TS 36.331 PLMN-IdentityList: an omitted MCC is the previous entry's
              }
              for (uint32_t d = 0; d < p.mnc.size(); d++) {
                mnc += char('0' + p.mnc[d]);
              }
              if (k) {
                plmns += ",";
              }
              plmns += "{\"mcc\":" + (mcc.empty() ? std::string("null") : jstr(mcc)) + ",\"mnc\":" + jstr(mnc) +
                       ",\"mcc_present\":" + (p.mcc_present ? "true" : "false") + ",\"reserved_for_operator\":" +
                       jstr(s1.cell_access_related_info.plmn_id_list[k].cell_reserved_for_oper.to_string()) + "}";
            }
            plmns += "]";
            const uint32_t tac = s1.cell_access_related_info.tac.to_number();
            const uint32_t eci = s1.cell_access_related_info.cell_id.to_number();
            std::string    tdd_str = "null";
            if (s1.tdd_cfg_present) {
              tdd_str = "{\"sf_assignment\":" + ju(s1.tdd_cfg.sf_assign.to_number()) + ",\"special_sf_patterns\":" +
                        ju(s1.tdd_cfg.special_sf_patterns.to_number()) + "}";
            }
            printf("{\"event\":\"sib1\",\"occasion_index\":%llu,\"sfn\":%u,\"rv\":%d,\"plmns\":%s,\"tac\":%u,"
                   "\"cell_identity\":%u,\"cell_barred\":%s,\"intra_freq_reselection\":%s,\"freq_band_indicator\":%u,"
                   "\"tdd_cfg\":%s,\"payload_hex\":\"%s\"}\n",
                   (unsigned long long)sib1_attempts,
                   sfn,
                   pdsch_cfg.grant.tb[0].rv,
                   plmns.c_str(),
                   tac,
                   eci,
                   jstr(s1.cell_access_related_info.cell_barred.to_string()).c_str(),
                   jstr(s1.cell_access_related_info.intra_freq_resel.to_string()).c_str(),
                   (unsigned)s1.freq_band_ind,
                   tdd_str.c_str(),
                   ph.c_str());
          }
          // srsue rrc.cc:1461-1464 hands tdd_cfg to PHY after SIB1; do the same for later subframes.
          const sib_type1_s& sb = msg.msg.c1().sib_type1();
          if (sb.tdd_cfg_present && !tdd_cfg_applied) {
            dl_sf.tdd_config.sf_config  = sb.tdd_cfg.sf_assign.to_number();
            dl_sf.tdd_config.ss_config  = sb.tdd_cfg.special_sf_patterns.to_number();
            dl_sf.tdd_config.configured = true;
            tdd_cfg_applied             = true;
          }
        }
      }
    }
    if (sf_idx == SUBFRAMES_PER_FRAME - 1 && max_frames > 0 &&
        aligned_sf >= (uint64_t)max_frames * SUBFRAMES_PER_FRAME) {
      exit_reason = "max_frames";
      break;
    }
  }

  const double  elapsed = now_s() - t0;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);

  std::string pl = "[";
  for (size_t k = 0; k < payloads.size(); k++) {
    pl += (k ? "," : "") + std::string("{\"payload_hex\":\"") + payloads[k].hex + "\",\"count\":" +
          ju(payloads[k].count) + ",\"first_sfn\":" + ju(payloads[k].first_sfn) + "}";
  }
  pl += "]";
  std::string by_code = "{";
  for (int c = 0; c < 5; c++) {
    by_code += (c ? ",\"" : "\"") + std::string(REJECT_CODES[c]) + "\":" + ju(rejected_by_code[c]);
  }
  by_code += "}";

  // Option-dependent summary fields: absent unless the option is on, so the option-off output is unchanged.
  std::string extra_summary;
  if (harq_combine) {
    extra_summary += ",\"sib1_windows_attempted\":" + ju(sib1_windows_attempted) +
                     ",\"sib1_windows_crc_pass\":" + ju(sib1_windows_crc_pass);
  }
  if (min_sss_ratio > 0) {
    extra_summary += ",\"sync_locks_rejected\":" + ju(sync_locks_rejected);
  }

  printf("{\"event\":\"summary\",\"schema\":%d,\"pci\":%ld,\"prb\":%u,\"rate_hz\":%s,\"frame_type\":\"%s\","
         "\"exit_reason\":\"%s\",\"subframes_read\":%llu,\"aligned_subframes\":%llu,\"sync_losses\":%llu,"
         "\"mib_attempts\":%llu,\"mib_crc_pass\":%llu,\"mib_accepted\":%llu,\"mib_rejected\":%llu,"
         "\"mib_rejected_by_code\":%s,\"mib_sfn_agreements\":%llu,\"mib_confirmed\":%s,\"mib\":%s,"
         "\"mib_events_suppressed\":%llu,\"mib_rejected_events_suppressed\":%llu,\"sib1_attempts\":%llu,"
         "\"sib1_attempt_events_suppressed\":%llu,\"dci_found\":%llu,\"pdsch_crc_pass\":%llu,\"sib1_unpacked\":%llu,"
         "\"other_bcch\":%llu,\"unpack_fail\":%llu,\"distinct_sib1_payloads\":%zu,\"sib1_payloads\":%s,"
         "\"sib1_payloads_dropped\":%llu,\"first_sf0_start_sample\":%s,\"elapsed_s\":%.3f,\"peak_rss_kb\":%ld%s}\n",
         SCHEMA_VERSION,
         pci,
         prb,
         jnum(rate, "%.0f").c_str(),
         frame_type_str,
         exit_reason,
         (unsigned long long)subframes,
         (unsigned long long)aligned_sf,
         (unsigned long long)sync_losses,
         (unsigned long long)mib_attempts,
         (unsigned long long)mib_crc_pass,
         (unsigned long long)mib_accepted,
         (unsigned long long)mib_rejected,
         by_code.c_str(),
         (unsigned long long)mib_sfn_agreements,
         mib_sfn_agreements > 0 ? "true" : "false",
         first_mib_json.c_str(),
         (unsigned long long)(mib_accepted - mib_events_out),
         (unsigned long long)(mib_rejected - reject_events_out),
         (unsigned long long)sib1_attempts,
         (unsigned long long)(sib1_attempts - attempt_events_out),
         (unsigned long long)dci_found,
         (unsigned long long)pdsch_crc_pass,
         (unsigned long long)sib1_unpacked,
         (unsigned long long)other_bcch_unpacked,
         (unsigned long long)unpack_fail,
         payloads.size(),
         pl.c_str(),
         (unsigned long long)payloads_dropped,
         first_sf0_start == UINT64_MAX ? "null" : std::to_string(first_sf0_start).c_str(),
         elapsed,
         ru.ru_maxrss,
         extra_summary.c_str());
  fflush(stdout);
  if (ue_dl_ready) {
    srsran_ue_dl_free(&ue_dl);
  }
  srsran_ue_mib_free(&ue_mib);
  srsran_ue_sync_free(&ue_sync);
  fclose(st.f);
  return 0;
}
