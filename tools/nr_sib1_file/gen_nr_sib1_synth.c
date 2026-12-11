// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 The cellscan authors
// Uses srsRAN_4G libraries (AGPL-3.0-or-later, Copyright 2013-2023 Software Radio Systems Limited) at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16; no srsRAN source is copied.
/**
 * gen_nr_sib1_synth -- TEST-ONLY synthetic generator for tools/nr_sib1_file (M14). NOT part of any survey path.
 *
 * SYNTHETIC. Everything written here is made by srsRAN_4G's own transmit functions, so a successful decode by
 * nr_sib1_file shows only that srsRAN's encoder and decoder agree with each other (and with this project's
 * placement/timing/demodulation glue); it says nothing about what a real gNB transmits.
 *
 * What it writes (cf32_le), at sample rate R and capture centre f_cap, F frames of 10 ms after DELAY samples
 * of noise (so frame/slot boundaries are not at sample 0):
 *   - an SSB every frame (hrf 0, candidate ssb_idx) from srsran_ssb_add(), MIB packed by
 *     srsran_pbch_msg_nr_mib_pack() (sfn, k_SSB, coreset0_idx, ...);
 *   - unless --no-pdcch / --noise-only / k_SSB > 23: in even frames, slot SIB1_SLOT, a SI-RNTI DCI 1_0 in
 *     CORESET#0 and a PDSCH carrying payload A (sii 0); in frames with f%4==1, slot OTHER_SLOT, a second DCI
 *     and a PDSCH carrying payload B (sii 1). Payloads are padded with zero bytes up to the TBS the grant gives;
 *   - AWGN; a carrier frequency offset; the whole file optionally preceded by DELAY noise samples.
 *
 * Geometry, deliberately independent of nr_sib1_file's k_SSB formula: this generator fixes a gNB "point A"
 * P = ssb_low - k_SSB*15 kHz - N_CRB*180 kHz (N_CRB from --ncrb, parity chosen by the caller), takes the CORESET#0
 * lowest RB from srsRAN's own pointA-relative arithmetic (srsran_coreset_zero() for tables 13-1..13-3, the same
 * arithmetic with the explicit row for {30,30}), and builds the waveform at gNB carrier centre f0 = CORESET centre
 * + --gnb-offset-hz with the TS 38.211 clause 5.4 per-symbol phase factor exp(-j 2 pi f0 t), then mixes it to the
 * capture centre: x_cap[n] = x_gnb[n] exp(j 2 pi (f0 - f_cap + cfo) n / R).
 *
 * OFDM: for --scs 30 srsRAN has no NR 30 kHz OFDM transmitter, so this file's own IFFT (cyclic prefixes per
 * TS 38.211 clause 5.3.1, the integer layout nr_sib1_file uses) is used. For --native-ofdm (15 kHz only) srsRAN's
 * own srsran_gnb_dl_gen_signal() makes the waveform instead, an independent check of nr_sib1_file's demodulator.
 *
 * usage: see usage().
 */
#define _GNU_SOURCE
#include "srsran/phy/channel/ch_awgn.h"
#include "srsran/phy/common/phy_common_nr.h"
#include "srsran/phy/dft/dft.h"
#include "srsran/phy/gnb/gnb_dl.h"
#include "srsran/phy/phch/ra_nr.h"
#include "srsran/phy/sync/ssb.h"
#include "srsran/phy/utils/debug.h"
#include "srsran/phy/utils/vector.h"
#include <complex.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KSSB_UNIT_HZ 15000.0
#define CP_NORMAL_NUM 9U
#define CP_DEN 128U
#define CP_LONG_PERIOD_PER_MU 7U
#define MAX_PAYLOAD 1024

static uint32_t cp_len_g(uint32_t sz, uint32_t mu, uint32_t g)
{
  uint32_t cp = sz * CP_NORMAL_NUM / CP_DEN;
  if (g % (CP_LONG_PERIOD_PER_MU << mu) == 0) {
    cp += (sz << mu) / CP_DEN;
  }
  return cp;
}

static void usage(const char* p)
{
  fprintf(stderr,
          "Usage: %s -o out.cf32 -r srate -f capture_centre -F ssb_hz [options]\n"
          "  --ssb-scs 15|30 (30) --pdcch-scs 15|30 (30) --pattern A|B|C (C) --pci N (257) --ssb-idx N (1)\n"
          "  --k-ssb N (6) --ncrb N (even/odd N_CRB between point A and the SSB's CRB, 10)\n"
          "  --coreset0-idx N      MIB index; with srsRAN tables (15/15, 15/30, 30/15) it also gives the geometry\n"
          "  --coreset0-nrb N --coreset0-nsymb N --coreset0-offset-rb N   explicit geometry ({30,30} Table 13-4)\n"
          "  --gnb-offset-hz X (2.5e6)  gNB carrier centre minus CORESET centre\n"
          "  --frames N (12) --sfn0 N (1000) --delay N (5321) --cfo-hz X (350) --n0-db X (-62) --seed N\n"
          "  --payload-a HEX --payload-b HEX   (default: SIB1 reference vector / its byte-reversal)\n"
          "  --si-slot N (4) --other-slot N (6) --dci-L N (2: log2 of the CCE aggregation, 4 CCE) --dci-ncce N (0) --mcs N (6) --prbs N (7)\n"
          "  --ctrl-gain-db X (0; srsRAN's SSB RE is ~12.7 dB above its PDCCH/PDSCH RE at the default, +12.7 equalises EPRE)  --typea-pos 2|3 (2; MIB dmrs-TypeA-Position and the PDSCH DMRS)  --clock-ppm X (0)  --no-pdcch  --noise-only  --native-ofdm  --hrf (SSB in the second half frame, half-frame bit 1)\n",
          p);
}

static int hexval(char c) { return c >= '0' && c <= '9' ? c - '0' : (c >= 'a' && c <= 'f' ? c - 'a' + 10 : (c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1)); }

static int parse_hex(const char* s, uint8_t* out, size_t max)
{
  size_t n = strlen(s) / 2;
  if (n > max) return -1;
  for (size_t i = 0; i < n; i++) {
    int a = hexval(s[2 * i]), b = hexval(s[2 * i + 1]);
    if (a < 0 || b < 0) return -1;
    out[i] = (uint8_t)(a * 16 + b);
  }
  return (int)n;
}

enum { O_SSBSCS = 1000, O_PDCCHSCS, O_PATTERN, O_PCI, O_SSBIDX, O_KSSB, O_NCRB, O_C0IDX, O_NRB, O_NSYMB, O_OFFRB, O_GNBOFF, O_FRAMES, O_SFN0,
       O_DELAY, O_CFO, O_N0, O_SEED, O_PA, O_PB, O_SISLOT, O_OTHSLOT, O_DCIL, O_DCINCCE, O_MCS, O_PRBS, O_NOPDCCH, O_NOISEONLY, O_NATIVE, O_HRF, O_PPM, O_GAIN, O_TYPEA };

int main(int argc, char** argv)
{
  const char* out_path = NULL;
  double srate = NAN, f_cap = NAN, ssb_hz = NAN;
  int ssb_khz = 30, pd_khz = 30, pci = 257, ssb_idx = 1, kssb = 6, ncrb = 10, c0idx = -1, nrb = -1, nsymb = -1, offrb = -1;
  double gnb_off = 2.5e6, cfo = 350.0, n0 = -62.0, ppm = 0.0, ctrl_gain_db = 0.0;
  long frames = 12, sfn0 = 1000, delay = 5321, seed = 1;
  int si_slot = 4, oth_slot = 6, dci_L = 2, dci_ncce = 0, mcs = 6, prbs = 7;
  int no_pdcch = 0, noise_only = 0, native = 0, hrf = 0, typea = 2;
  const char* pattern_s = "C";
  uint8_t pa[MAX_PAYLOAD] = {}, pb[MAX_PAYLOAD] = {};
  int pa_n = parse_hex("74810170104004020000c8002468a038050100401a0000066c6d9221f37040200000808000410680a0909c2008551940000033a1c6d9224010001eb89463c00928c41b8a36e15b1c3a013c5b4614000000000000", pa, MAX_PAYLOAD);
  for (int i = 0; i < pa_n; i++) pb[i] = pa[pa_n - 1 - i];
  int pb_n = pa_n;

  static const struct option lo[] = {
      {"ssb-scs", 1, 0, O_SSBSCS}, {"pdcch-scs", 1, 0, O_PDCCHSCS}, {"pattern", 1, 0, O_PATTERN}, {"pci", 1, 0, O_PCI}, {"ssb-idx", 1, 0, O_SSBIDX},
      {"k-ssb", 1, 0, O_KSSB}, {"ncrb", 1, 0, O_NCRB}, {"coreset0-idx", 1, 0, O_C0IDX}, {"coreset0-nrb", 1, 0, O_NRB}, {"coreset0-nsymb", 1, 0, O_NSYMB},
      {"coreset0-offset-rb", 1, 0, O_OFFRB}, {"gnb-offset-hz", 1, 0, O_GNBOFF}, {"frames", 1, 0, O_FRAMES}, {"sfn0", 1, 0, O_SFN0},
      {"delay", 1, 0, O_DELAY}, {"cfo-hz", 1, 0, O_CFO}, {"n0-db", 1, 0, O_N0}, {"seed", 1, 0, O_SEED}, {"payload-a", 1, 0, O_PA},
      {"payload-b", 1, 0, O_PB}, {"si-slot", 1, 0, O_SISLOT}, {"other-slot", 1, 0, O_OTHSLOT}, {"dci-L", 1, 0, O_DCIL}, {"dci-ncce", 1, 0, O_DCINCCE},
      {"mcs", 1, 0, O_MCS}, {"prbs", 1, 0, O_PRBS}, {"no-pdcch", 0, 0, O_NOPDCCH}, {"noise-only", 0, 0, O_NOISEONLY}, {"native-ofdm", 0, 0, O_NATIVE}, {"hrf", 0, 0, O_HRF}, {"clock-ppm", 1, 0, O_PPM}, {"ctrl-gain-db", 1, 0, O_GAIN}, {"typea-pos", 1, 0, O_TYPEA}, {0, 0, 0, 0}};
  int opt;
  while ((opt = getopt_long(argc, argv, "o:r:f:F:", lo, NULL)) != -1) {
    switch (opt) {
      case 'o': out_path = optarg; break;
      case 'r': srate = strtod(optarg, NULL); break;
      case 'f': f_cap = strtod(optarg, NULL); break;
      case 'F': ssb_hz = strtod(optarg, NULL); break;
      case O_SSBSCS: ssb_khz = atoi(optarg); break;
      case O_PDCCHSCS: pd_khz = atoi(optarg); break;
      case O_PATTERN: pattern_s = optarg; break;
      case O_PCI: pci = atoi(optarg); break;
      case O_SSBIDX: ssb_idx = atoi(optarg); break;
      case O_KSSB: kssb = atoi(optarg); break;
      case O_NCRB: ncrb = atoi(optarg); break;
      case O_C0IDX: c0idx = atoi(optarg); break;
      case O_NRB: nrb = atoi(optarg); break;
      case O_NSYMB: nsymb = atoi(optarg); break;
      case O_OFFRB: offrb = atoi(optarg); break;
      case O_GNBOFF: gnb_off = strtod(optarg, NULL); break;
      case O_FRAMES: frames = atol(optarg); break;
      case O_SFN0: sfn0 = atol(optarg); break;
      case O_DELAY: delay = atol(optarg); break;
      case O_CFO: cfo = strtod(optarg, NULL); break;
      case O_N0: n0 = strtod(optarg, NULL); break;
      case O_SEED: seed = atol(optarg); break;
      case O_PA: pa_n = parse_hex(optarg, pa, MAX_PAYLOAD); break;
      case O_PB: pb_n = parse_hex(optarg, pb, MAX_PAYLOAD); break;
      case O_SISLOT: si_slot = atoi(optarg); break;
      case O_OTHSLOT: oth_slot = atoi(optarg); break;
      case O_DCIL: dci_L = atoi(optarg); break;
      case O_DCINCCE: dci_ncce = atoi(optarg); break;
      case O_MCS: mcs = atoi(optarg); break;
      case O_PRBS: prbs = atoi(optarg); break;
      case O_NOPDCCH: no_pdcch = 1; break;
      case O_NOISEONLY: noise_only = 1; break;
      case O_NATIVE: native = 1; break;
      case O_HRF: hrf = 1; break;
      case O_TYPEA: typea = atoi(optarg); break;
      case O_GAIN: ctrl_gain_db = strtod(optarg, NULL); break;
      case O_PPM: ppm = strtod(optarg, NULL); break;
      default: usage(argv[0]); return 2;
    }
  }
  if (!out_path || !isnormal(srate) || !isnormal(f_cap) || !isnormal(ssb_hz) || pa_n <= 0 || pb_n <= 0) { usage(argv[0]); return 2; }
  const uint32_t mu = pd_khz == 15 ? 0 : 1;
  const uint32_t mu_ssb = ssb_khz == 15 ? 0 : 1;
  const uint32_t sz = (uint32_t)llround(srate / (pd_khz * 1000.0));
  const uint32_t frame_len = (uint32_t)llround(srate * 0.010);
  const uint32_t half_len = frame_len / 2;
  srsran_subcarrier_spacing_t sb = ssb_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  srsran_subcarrier_spacing_t pd = pd_khz == 15 ? srsran_subcarrier_spacing_15kHz : srsran_subcarrier_spacing_30kHz;
  (void)mu_ssb;

  /* ---- geometry (pointA-relative, srsRAN arithmetic) ---- */
  double ssb_low = ssb_hz - 120.0 * ssb_khz * 1000.0;
  double pointA = ssb_low - kssb * KSSB_UNIT_HZ - ncrb * 12.0 * 15000.0;
  double rb_hz = 12.0 * pd_khz * 1000.0;
  uint32_t ssb_pointA_off = (uint32_t)llround(ssb_hz - pointA);
  srsran_coreset_t cs;
  memset(&cs, 0, sizeof(cs));
  uint32_t c_nrb, c_nsymb, c_off_rb;
  int have_cs = !noise_only && !no_pdcch && kssb <= 23;
  if (nrb >= 0) {
    /* explicit row: the same arithmetic as srsran_coreset_zero() */
    uint32_t half = (uint32_t)(ssb_khz * 1000U) * (SRSRAN_SSB_BW_SUBC / 2U);
    uint32_t off = ssb_pointA_off > half ? ssb_pointA_off - half : 0;
    uint32_t rb = off / (SRSRAN_NRE * (uint32_t)(pd_khz * 1000U));
    c_off_rb = rb > (uint32_t)offrb ? rb - (uint32_t)offrb : 0;
    c_nrb = (uint32_t)nrb;
    c_nsymb = (uint32_t)nsymb;
  } else {
    if (c0idx < 0 || srsran_coreset_zero((uint32_t)pci, ssb_pointA_off, sb, pd, (uint32_t)c0idx, &cs) != SRSRAN_SUCCESS) {
      fprintf(stderr, "no srsRAN CORESET#0 row; use --coreset0-nrb/nsymb/offset-rb\n");
      return 2;
    }
    c_nrb = srsran_coreset_get_bw(&cs);
    c_nsymb = cs.duration;
    c_off_rb = cs.offset_rb;
  }
  double coreset_lo = pointA + (double)c_off_rb * rb_hz;
  double coreset_centre = coreset_lo + c_nrb * rb_hz / 2.0;
  /* f0 on the subcarrier grid of the CORESET (the generator places subcarriers on integer bins relative to f0) */
  double f0 = coreset_lo + round((coreset_centre + gnb_off - coreset_lo) / (pd_khz * 1000.0)) * (pd_khz * 1000.0);
  fprintf(stderr,
          "generator: pointA=%.1f Hz ssb_low=%.1f coreset: nrb=%u nsymb=%u offset_rb(from pointA)=%u lo=%.1f Hz centre=%.1f Hz f0=%.1f Hz "
          "(coreset lo - capture centre = %.3f MHz)\n",
          pointA, ssb_low, c_nrb, c_nsymb, c_off_rb, coreset_lo, coreset_centre, f0, (coreset_lo - f_cap) / 1e6);
  fprintf(stderr, "generator: ssb_idx=%d k_ssb=%d N_CRB=%d (%s parity for a 30 kHz RB grid)\n", ssb_idx, kssb, ncrb, ncrb % 2 ? "odd" : "even");

  /* --clock-ppm: frame f starts at round(f * frame_len * (1 + ppm*1e-6)) -- a receiver sample clock running slow (ppm > 0) or fast, applied
   * at frame granularity (slots inside a frame stay aligned) */
#define FOFF(f) ((uint64_t)llround((double)(f) * (double)frame_len * (1.0 + ppm * 1e-6)))
  const uint64_t total = (uint64_t)delay + FOFF(frames) + (uint64_t)frame_len + (ppm != 0.0 ? (uint64_t)frame_len : 0);
  cf_t* out = srsran_vec_cf_malloc(total);
  if (!out) return 3;
  srsran_vec_cf_zero(out, total);

  /* ---- SSB ---- */
  srsran_ssb_pattern_t pattern = !strcmp(pattern_s, "A") ? SRSRAN_SSB_PATTERN_A : (!strcmp(pattern_s, "B") ? SRSRAN_SSB_PATTERN_B : SRSRAN_SSB_PATTERN_C);
  srsran_ssb_t ssb = {};
  srsran_ssb_args_t sargs = {};
  sargs.enable_encode = true;
  if (srsran_ssb_init(&ssb, &sargs) < SRSRAN_SUCCESS) return 4;
  srsran_ssb_cfg_t scfg = {};
  scfg.srate_hz = srate;
  scfg.center_freq_hz = f_cap;
  scfg.ssb_freq_hz = ssb_hz;
  scfg.scs = sb;
  scfg.pattern = pattern;
  scfg.duplex_mode = SRSRAN_DUPLEX_MODE_TDD;
  if (srsran_ssb_set_cfg(&ssb, &scfg) < SRSRAN_SUCCESS) { fprintf(stderr, "ssb_set_cfg failed\n"); return 5; }
  if ((uint32_t)ssb_idx >= ssb.Lmax) { fprintf(stderr, "ssb_idx %d >= Lmax %u\n", ssb_idx, ssb.Lmax); return 6; }
  fprintf(stderr, "generator: ssb Lmax=%u\n", ssb.Lmax);
  cf_t* hf = srsran_vec_cf_malloc(frame_len);
  if (!noise_only) {
    for (long f = 0; f < frames; f++) {
      srsran_mib_nr_t mib = {};
      mib.sfn = (uint32_t)((sfn0 + f) % 1024);
      mib.ssb_idx = (uint8_t)ssb_idx;
      mib.hrf = hrf ? true : false;
      mib.scs_common = pd;
      mib.ssb_offset = (uint32_t)kssb;
      mib.dmrs_typeA_pos = typea == 3 ? srsran_dmrs_sch_typeA_pos_3 : srsran_dmrs_sch_typeA_pos_2;
      mib.coreset0_idx = c0idx >= 0 ? (uint32_t)c0idx : 11;
      mib.ss0_idx = 0;
      mib.cell_barred = false;
      mib.intra_freq_reselection = true;
      srsran_pbch_msg_nr_t msg = {};
      srsran_pbch_msg_nr_mib_pack(&mib, &msg);
      msg.crc = true;
      srsran_vec_cf_zero(hf, frame_len);
      if (srsran_ssb_add(&ssb, (uint32_t)pci, &msg, hf, hf) < SRSRAN_SUCCESS) { fprintf(stderr, "ssb_add failed\n"); return 7; }
      /* srsran_ssb_add() writes the candidate relative to the start of a half frame; with --hrf that half frame is the second */
      uint64_t hf_base = (uint64_t)delay + FOFF(f) + (hrf ? half_len : 0);
      for (uint32_t k = 0; k < half_len && hf_base + k < (uint64_t)delay + FOFF(f + 1); k++) out[hf_base + k] += hf[k];
    }
  }
  srsran_ssb_free(&ssb);
  free(hf);

  /* ---- CORESET#0 PDCCH + PDSCH (gNB baseband at LO f0, mixed to f_cap afterwards) ---- */
  cf_t* ctrl = srsran_vec_cf_malloc(total);
  srsran_vec_cf_zero(ctrl, total);
  if (have_cs) {
    /* gNB-side grid: a carrier that is exactly CORESET#0 (offset 0) */
    srsran_use_standard_symbol_size(true);
    srsran_carrier_nr_t carrier = (srsran_carrier_nr_t)SRSRAN_DEFAULT_CARRIER_NR;
    carrier.pci = (uint32_t)pci;
    carrier.scs = pd;
    carrier.nof_prb = c_nrb;
    carrier.dl_center_frequency_hz = coreset_centre; /* grid-local; the physical f0 phase factor is applied below / by native gen */
    srsran_coreset_t coreset;
    memset(&coreset, 0, sizeof(coreset));
    coreset.id = 0;
    coreset.duration = c_nsymb;
    coreset.offset_rb = 0;
    coreset.mapping_type = srsran_coreset_mapping_type_interleaved;
    coreset.reg_bundle_size = srsran_coreset_bundle_size_n6;
    coreset.interleaver_size = srsran_coreset_bundle_size_n2;
    coreset.precoder_granularity = srsran_coreset_precoder_granularity_reg_bundle;
    coreset.shift_index = (uint32_t)pci;
    for (uint32_t i = 0; i < SRSRAN_CORESET_FREQ_DOMAIN_RES_SIZE; i++) coreset.freq_resources[i] = i < c_nrb / 6;

    srsran_pdcch_cfg_nr_t pcfg = {};
    pcfg.coreset[0] = coreset;
    pcfg.coreset_present[0] = true;
    srsran_search_space_t* ss = &pcfg.search_space[0];
    pcfg.search_space_present[0] = true;
    ss->id = 0;
    ss->coreset_id = 0;
    ss->type = srsran_search_space_type_common_0;
    ss->formats[0] = srsran_dci_format_nr_1_0;
    ss->nof_formats = 1;
    for (uint32_t L = 0; L < SRSRAN_SEARCH_SPACE_NOF_AGGREGATION_LEVELS_NR; L++) ss->nof_candidates[L] = srsran_pdcch_nr_max_candidates_coreset(&coreset, L);
    srsran_dci_cfg_nr_t dcfg = {};
    dcfg.bwp_dl_initial_bw = dcfg.bwp_ul_initial_bw = dcfg.bwp_dl_active_bw = dcfg.bwp_ul_active_bw = c_nrb;
    dcfg.coreset0_bw = c_nrb;
    dcfg.monitor_common_0_0 = true;
    dcfg.monitor_0_0_and_1_0 = true;

    cf_t* gnb_out[SRSRAN_MAX_PORTS] = {};
    gnb_out[0] = srsran_vec_cf_malloc(sz * 15 + 64);
    srsran_gnb_dl_args_t gargs = {};
    gargs.nof_tx_antennas = 1;
    gargs.nof_max_prb = c_nrb;
    gargs.srate_hz = native ? SRSRAN_SUBC_SPACING_NR(pd) * srsran_min_symbol_sz_rb(c_nrb) : srate;
    gargs.scs = pd;
    srsran_gnb_dl_t gnb = {};
    if (srsran_gnb_dl_init(&gnb, gnb_out, &gargs) < SRSRAN_SUCCESS) { fprintf(stderr, "gnb_dl_init failed\n"); return 8; }
    if (srsran_gnb_dl_set_carrier(&gnb, &carrier) < SRSRAN_SUCCESS) return 8;
    if (srsran_gnb_dl_set_pdcch_config(&gnb, &pcfg, &dcfg) < SRSRAN_SUCCESS) return 8;
    if (native) {
      if (srsran_min_symbol_sz_rb(c_nrb) * SRSRAN_SUBC_SPACING_NR(pd) != (uint32_t)srate) {
        fprintf(stderr, "--native-ofdm needs srate = scs * srsRAN's symbol size for %u RB (%u)\n", c_nrb, srsran_min_symbol_sz_rb(c_nrb) * SRSRAN_SUBC_SPACING_NR(pd));
        return 2;
      }
      f0 = coreset_centre; /* native generator: carrier centre is the CORESET centre by construction */
    }
    srsran_dft_plan_t ifft;
    srsran_dft_plan_c(&ifft, (int)sz, SRSRAN_DFT_BACKWARD);
    cf_t* fbuf = srsran_vec_cf_malloc(sz);
    cf_t* tbuf = srsran_vec_cf_malloc(sz);

    srsran_softbuffer_tx_t sbtx = {};
    srsran_softbuffer_tx_init_guru(&sbtx, SRSRAN_SCH_NR_MAX_NOF_CB_LDPC, SRSRAN_LDPC_MAX_LEN_ENCODED_CB);
    uint8_t* data = srsran_vec_u8_malloc(SRSRAN_SLOT_MAX_NOF_BITS_NR);
    srsran_sch_hl_cfg_nr_t hl = {};
    hl.typeA_pos = typea == 3 ? srsran_dmrs_sch_typeA_pos_3 : srsran_dmrs_sch_typeA_pos_2;

    const uint32_t nre = c_nrb * SRSRAN_NRE;
    const uint32_t spf = 10U << mu;
    uint32_t slot_len = 0;
    for (uint32_t g = 0; g < 14; g++) slot_len += sz + cp_len_g(sz, mu, g);
    const float amp = 0.05f / sqrtf((float)c_nrb);
    int placed = 0;
    cf_t* nat_ref = NULL;
    for (long f = 0; f < frames; f++) {
      int which = -1; /* 0 = SIB1, 1 = other */
      uint32_t slot_i = 0;
      if (f % 2 == 0) { which = 0; slot_i = (uint32_t)si_slot; }
      else if (f % 4 == 1) { which = 1; slot_i = (uint32_t)oth_slot; }
      if (which < 0 || slot_i >= spf) continue;
      srsran_slot_cfg_t slot = {};
      slot.idx = slot_i;
      srsran_gnb_dl_base_zero(&gnb);
      srsran_dci_dl_nr_t dci = {};
      dci.ctx.rnti = 0xFFFF;
      dci.ctx.rnti_type = srsran_rnti_type_si;
      dci.ctx.format = srsran_dci_format_nr_1_0;
      dci.ctx.ss_type = srsran_search_space_type_common_0;
      dci.ctx.location.L = (uint8_t)dci_L;
      dci.ctx.location.ncce = (uint32_t)dci_ncce;
      dci.ctx.coreset_id = 0;
      dci.ctx.coreset_start_rb = 0;
      dci.freq_domain_assigment = srsran_ra_nr_type1_riv(c_nrb, 0, (uint32_t)prbs);
      dci.time_domain_assigment = 0;
      dci.vrb_to_prb_mapping = 0;
      dci.mcs = (uint32_t)mcs;
      dci.rv = 0;
      dci.sii = (uint32_t)which;
      dci.coreset0_bw = c_nrb;
      if (srsran_gnb_dl_pdcch_put_dl(&gnb, &slot, &dci) < SRSRAN_SUCCESS) { fprintf(stderr, "pdcch_put failed\n"); return 9; }
      srsran_sch_cfg_nr_t pcfg_sch = {};
      if (srsran_ra_dl_dci_to_grant_nr(&carrier, &slot, &hl, &dci, &pcfg_sch, &pcfg_sch.grant) < SRSRAN_SUCCESS) { fprintf(stderr, "dci_to_grant failed\n"); return 9; }
      pcfg_sch.dmrs.typeA_pos = hl.typeA_pos; /* srsran_ra_dl_dci_to_grant_nr() leaves it at pos2 */
      uint32_t tbs = pcfg_sch.grant.tb[0].tbs / 8;
      memset(data, 0, tbs);
      const uint8_t* pl = which == 0 ? pa : pb;
      int pln = which == 0 ? pa_n : pb_n;
      memcpy(data, pl, (uint32_t)pln < tbs ? (uint32_t)pln : tbs);
      if (!placed) fprintf(stderr, "generator: TBS=%u bytes for mcs=%d prbs=%d (payload %d bytes, zero padded); DCI L=%d ncce=%d\n", tbs, mcs, prbs, pln, dci_L, dci_ncce);
      placed++;
      srsran_softbuffer_tx_reset(&sbtx);
      pcfg_sch.grant.tb[0].softbuffer.tx = &sbtx;
      uint8_t* dptr[SRSRAN_MAX_TB] = {data};
      if (srsran_gnb_dl_pdsch_put(&gnb, &slot, &pcfg_sch, dptr) < SRSRAN_SUCCESS) { fprintf(stderr, "pdsch_put failed\n"); return 9; }

      /* slot start in the file */
      uint64_t slot_start = (uint64_t)delay + FOFF(f) + (uint64_t)slot_i * slot_len;
      uint32_t slot_in_sf = slot_i % (1U << mu);
      if (native) {
        /* srsRAN's own OFDM transmitter (15 kHz: one subframe = one slot) */
        srsran_gnb_dl_gen_signal(&gnb);
        for (uint32_t k = 0; k < slot_len; k++) ctrl[slot_start + k] += gnb_out[0][k];
        continue;
      }
      if (getenv("GEN_COMPARE")) {
        /* debug (15 kHz, --gnb-offset-hz 0): srsRAN's native waveform for the same grid, compared below with this file's own
         * OFDM; the validation run recorded err/ref power 3.6e-15 */
        srsran_gnb_dl_gen_signal(&gnb);
        cf_t* nat = srsran_vec_cf_malloc(slot_len);
        memcpy(nat, gnb_out[0], sizeof(cf_t) * slot_len);
        for (uint32_t j2 = 0, p2 = 0; j2 < 14; j2++) {
          uint32_t cpj = cp_len_g(sz, mu, slot_in_sf * 14 + j2);
          fprintf(stderr, "sym %u cp %u: first native %f%+fi\n", j2, cpj, crealf(nat[p2 + cpj]), cimagf(nat[p2 + cpj]));
          p2 += cpj + sz;
        }
        nat_ref = nat;
      }
      const cf_t* grid = gnb.sf_symbols[0];
      uint64_t pos = 0;
      for (uint32_t j = 0; j < 14; j++) {
        uint32_t g = slot_in_sf * 14 + j;
        uint32_t cp = cp_len_g(sz, mu, g);
        /* bins relative to the gNB carrier centre f0 */
        memset(fbuf, 0, sizeof(cf_t) * sz);
        for (uint32_t k = 0; k < nre; k++) {
          double fk = coreset_lo + (double)k * (pd_khz * 1000.0);
          long m = lround((fk - f0) / (pd_khz * 1000.0));
          long bin = m < 0 ? (long)sz + m : m;
          if (bin < 0 || bin >= (long)sz) { fprintf(stderr, "CORESET subcarrier outside the generator's FFT\n"); return 10; }
          fbuf[bin] = grid[(size_t)j * nre + k];
        }
        srsran_dft_run_c(&ifft, fbuf, tbuf);
        /* TS 38.211 clause 5.4: exp(-j 2 pi f0 t_start), t_start of the useful part, from the subframe start */
        uint64_t sub_pos = 0;
        for (uint32_t i = 0; i < g; i++) sub_pos += sz + cp_len_g(sz, mu, i);
        double phc = -2.0 * M_PI * fmod(f0 * (double)(sub_pos + cp) / srate, 1.0);
        cf_t pc = (cf_t)cexp(I * phc) * amp; /* srsRAN tx OFDM is unnormalised, then scaled by 0.05/sqrt(nof_prb) */
        for (uint32_t k = 0; k < cp; k++) ctrl[slot_start + pos + k] += tbuf[sz - cp + k] * pc;
        for (uint32_t k = 0; k < sz; k++) ctrl[slot_start + pos + cp + k] += tbuf[k] * pc;
        pos += cp + sz;
      }
      if (nat_ref) {
        double e = 0, r = 0;
        long first = -1;
        for (uint32_t k = 0; k < slot_len; k++) {
          cf_t d = ctrl[slot_start + k] - nat_ref[k];
          e += crealf(d) * crealf(d) + cimagf(d) * cimagf(d);
          r += crealf(nat_ref[k]) * crealf(nat_ref[k]) + cimagf(nat_ref[k]) * cimagf(nat_ref[k]);
          if (first < 0 && cabsf(d) > 1e-3f * cabsf(nat_ref[k]) + 1e-9f) first = k;
        }
        fprintf(stderr, "compare: err/ref power %.3e, first mismatch at %ld\n", e / r, first);
        free(nat_ref);
        nat_ref = NULL;
      }
    }
    fprintf(stderr, "generator: %d SI slots placed\n", placed);
    free(fbuf); free(tbuf); free(data);
    srsran_dft_plan_free(&ifft);
    srsran_gnb_dl_free(&gnb);
    free(gnb_out[0]);
  }

  /* mix the gNB baseband (LO f0) to the capture LO: exp(j 2 pi (f0 - f_cap) n / R) */
  for (uint64_t n = 0; n < total; n++) {
    if (ctrl[n] == 0) continue;
    double ph = 2.0 * M_PI * fmod((f0 - f_cap) * (double)n / srate, 1.0);
    out[n] += ctrl[n] * (cf_t)cexp(I * ph) * (float)pow(10.0, ctrl_gain_db / 20.0);
  }
  free(ctrl);
  /* receiver LO error + noise */
  for (uint64_t n = 0; n < total; n++) {
    double ph = 2.0 * M_PI * fmod(cfo * (double)n / srate, 1.0);
    out[n] *= (cf_t)cexp(I * ph);
  }
  srsran_channel_awgn_t awgn = {};
  srsran_channel_awgn_init(&awgn, (uint32_t)seed);
  srsran_channel_awgn_set_n0(&awgn, (float)n0);
  srsran_channel_awgn_run_c(&awgn, out, out, (uint32_t)total);
  FILE* fo = fopen(out_path, "wb");
  if (!fo || fwrite(out, sizeof(cf_t), total, fo) != total) { fprintf(stderr, "write failed\n"); return 11; }
  fclose(fo);
  fprintf(stderr, "generator: wrote %" PRIu64 " samples to %s\n", total, out_path);
  free(out);
  return 0;
}
