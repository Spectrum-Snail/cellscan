// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 The cellscan authors
// Uses srsRAN_4G libraries (AGPL-3.0-or-later, Copyright 2013-2023 Software Radio Systems Limited) at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16; no srsRAN source is copied.
// gen_lte_sib1_synth.cc -- TEST-ONLY synthetic generator for tools/lte_sib1_file (public-release test fixtures).
// NOT part of any survey or decode path.
//
// Builds an LTE BCCH-DL-SCH message carrying a SystemInformationBlockType1 with srsRAN_4G's own ASN.1 types
// (asn1::rrc::bcch_dl_sch_msg_s, sib_type1_s) and packs it with the library's own pack() into an asn1::bit_ref.
// It contains no ASN.1 code, no decoder and no channel coding of its own. SYNTHETIC: a payload made here shows
// only that srsRAN's packer and unpacker agree; it says nothing about what a real eNodeB transmits.
//
//   gen_lte_sib1_synth --plmn 001/01 --tac 257 --cell-id 0x0000101 --band 3 [options]   -> prints the packed bytes as hex
//   gen_lte_sib1_synth ... --srsue-dump                                                  -> instead of the bare hex, prints the
//                                                                                          srsue "BCCH-DLSCH - Rx" body: hex rows
//                                                                                          (16 bytes per row) and the library's own
//                                                                                          JSON rendering of the whole message
//   gen_lte_sib1_synth --check HEX                                                      -> unpacks HEX with srsRAN's own
//                                                                                          unpack and prints the fields as JSON
//
// Options (generation):
//   --plmn MCC/MNC[:nomcc][:reserved]   repeatable, in order; ":nomcc" omits the MCC (TS 36.331: previous entry's MCC
//                                       applies), ":reserved" sets cellReservedForOperatorUse = reserved
//   --tac N (0..65535)    --cell-id N (0..0xFFFFFFF, decimal or 0x hex)    --band N (1..64)
//   --barred              cellBarred = barred       --no-intra-freq-resel   intraFreqReselection = notAllowed
//   --tdd SA,SSP          include tdd-Config (subframeAssignment, specialSubframePatterns)
//   --q-rx-lev-min N      --p-max N (omitted unless given)    --si-win-ms N (1,2,5,10,15,20,40)
//   --sched RF:SIB[,SIB...]  repeatable; one schedulingInfoList entry (si-Periodicity RF in 8..512 radio frames; SIB
//                            numbers 3..13 for sib-MappingInfo). At least one is required.
//   --value-tag N (0..31)    systemInfoValueTag
//   --srsue-dump          (see above)
//   --pad-to N            zero-pad the packed bytes to N bytes
// Build with scripts/build_gen_lte_sib1_synth.sh.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "srsran/asn1/rrc.h"

using namespace asn1;
using namespace asn1::rrc;

static void usage()
{
  fprintf(stderr,
          "usage: gen_lte_sib1_synth --plmn MCC/MNC[:nomcc][:reserved] [--plmn ...] --tac N --cell-id N --band N\n"
          "         [--barred] [--no-intra-freq-resel] [--tdd SA,SSP] [--q-rx-lev-min N] [--p-max N] [--si-win-ms N]\n"
          "         --sched RF:SIB[,SIB...] [--sched ...] [--value-tag N] [--pad-to N] [--srsue-dump]\n"
          "       gen_lte_sib1_synth --check HEX\n");
}

static bool parse_u(const char* s, uint64_t& out)
{
  char* end = nullptr;
  out       = strtoull(s, &end, 0);
  return end && *end == '\0' && end != s;
}

static bool set_periodicity(si_periodicity_r12_e& e, uint32_t rf)
{
  switch (rf) {
    case 8: e.value = si_periodicity_r12_opts::rf8; return true;
    case 16: e.value = si_periodicity_r12_opts::rf16; return true;
    case 32: e.value = si_periodicity_r12_opts::rf32; return true;
    case 64: e.value = si_periodicity_r12_opts::rf64; return true;
    case 128: e.value = si_periodicity_r12_opts::rf128; return true;
    case 256: e.value = si_periodicity_r12_opts::rf256; return true;
    case 512: e.value = si_periodicity_r12_opts::rf512; return true;
  }
  return false;
}

static int do_check(const char* hex)
{
  std::vector<uint8_t> buf;
  size_t               n = strlen(hex);
  if (n % 2) {
    fprintf(stderr, "odd hex length\n");
    return 2;
  }
  for (size_t i = 0; i < n; i += 2) {
    unsigned v = 0;
    if (sscanf(hex + i, "%2x", &v) != 1) {
      fprintf(stderr, "bad hex\n");
      return 2;
    }
    buf.push_back((uint8_t)v);
  }
  bcch_dl_sch_msg_s msg;
  cbit_ref          bref(buf.data(), (uint32_t)buf.size());
  if (msg.unpack(bref) != SRSASN_SUCCESS || msg.msg.type().value != bcch_dl_sch_msg_type_c::types_opts::c1 ||
      msg.msg.c1().type() != bcch_dl_sch_msg_type_c::c1_c_::types::sib_type1) {
    fprintf(stderr, "not a SIB1 BCCH-DL-SCH message\n");
    return 3;
  }
  const sib_type1_s& s1 = msg.msg.c1().sib_type1();
  json_writer        j;
  s1.to_json(j);
  printf("%s\n", j.to_string().c_str());
  return 0;
}

int main(int argc, char** argv)
{
  sib_type1_s s1;
  s1.cell_access_related_info.cell_barred.value       = sib_type1_s::cell_access_related_info_s_::cell_barred_opts::not_barred;
  s1.cell_access_related_info.intra_freq_resel.value  = sib_type1_s::cell_access_related_info_s_::intra_freq_resel_opts::allowed;
  s1.cell_sel_info.q_rx_lev_min                       = -70;
  s1.si_win_len.value                                 = sib_type1_s::si_win_len_opts::ms20;
  bool     srsue_dump = false;
  uint64_t tac = 0, cell_id = 0, band = 0, pad_to = 0, value_tag = 0;
  bool     have_tac = false, have_cell = false, have_band = false;
  std::string prev_mcc;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto        val = [&](uint64_t& out) -> bool {
      if (i + 1 >= argc || !parse_u(argv[++i], out)) {
        fprintf(stderr, "bad value for %s\n", a.c_str());
        return false;
      }
      return true;
    };
    if (a == "--check" && i + 1 < argc) {
      return do_check(argv[i + 1]);
    } else if (a == "--plmn" && i + 1 < argc) {
      std::string v = argv[++i];
      bool        nomcc = false, reserved = false;
      size_t      colon;
      while ((colon = v.rfind(':')) != std::string::npos) {
        std::string flag = v.substr(colon + 1);
        if (flag == "nomcc") {
          nomcc = true;
        } else if (flag == "reserved") {
          reserved = true;
        } else {
          usage();
          return 2;
        }
        v.erase(colon);
      }
      size_t slash = v.find('/');
      if (slash != 3) {
        usage();
        return 2;
      }
      std::string mcc = v.substr(0, 3), mnc = v.substr(4);
      if (mnc.size() < 2 || mnc.size() > 3) {
        usage();
        return 2;
      }
      plmn_id_info_s info;
      info.plmn_id.mcc_present = !nomcc;
      if (nomcc && mcc != prev_mcc) {
        fprintf(stderr, ":nomcc requires the MCC to equal the previous entry's MCC\n");
        return 2;
      }
      for (int d = 0; d < 3; d++) {
        info.plmn_id.mcc[d] = (uint8_t)(mcc[d] - '0');
      }
      info.plmn_id.mnc.resize((uint32_t)mnc.size());
      for (size_t d = 0; d < mnc.size(); d++) {
        info.plmn_id.mnc[d] = (uint8_t)(mnc[d] - '0');
      }
      info.cell_reserved_for_oper.value = reserved ? plmn_id_info_s::cell_reserved_for_oper_opts::reserved
                                                   : plmn_id_info_s::cell_reserved_for_oper_opts::not_reserved;
      prev_mcc = mcc;
      s1.cell_access_related_info.plmn_id_list.push_back(info);
    } else if (a == "--tac") {
      if (!val(tac) || tac > 0xFFFF) { return 2; }
      have_tac = true;
    } else if (a == "--cell-id") {
      if (!val(cell_id) || cell_id > 0xFFFFFFF) { return 2; }
      have_cell = true;
    } else if (a == "--band") {
      if (!val(band) || band < 1 || band > 64) { return 2; }
      have_band = true;
    } else if (a == "--srsue-dump") {
      srsue_dump = true;
    } else if (a == "--barred") {
      s1.cell_access_related_info.cell_barred.value = sib_type1_s::cell_access_related_info_s_::cell_barred_opts::barred;
    } else if (a == "--no-intra-freq-resel") {
      s1.cell_access_related_info.intra_freq_resel.value =
          sib_type1_s::cell_access_related_info_s_::intra_freq_resel_opts::not_allowed;
    } else if (a == "--tdd" && i + 1 < argc) {
      unsigned sa = 0, ssp = 0;
      if (sscanf(argv[++i], "%u,%u", &sa, &ssp) != 2 || sa > 6 || ssp > 8) {
        usage();
        return 2;
      }
      s1.tdd_cfg_present                  = true;
      s1.tdd_cfg.sf_assign.value          = (tdd_cfg_s::sf_assign_opts::options)sa;
      s1.tdd_cfg.special_sf_patterns.value = (tdd_cfg_s::special_sf_patterns_opts::options)ssp;
    } else if (a == "--q-rx-lev-min") {
      if (i + 1 >= argc) { return 2; }
      s1.cell_sel_info.q_rx_lev_min = (int8_t)atoi(argv[++i]);
    } else if (a == "--p-max") {
      if (i + 1 >= argc) { return 2; }
      s1.p_max_present = true;
      s1.p_max         = (int8_t)atoi(argv[++i]);
    } else if (a == "--si-win-ms") {
      uint64_t ms = 0;
      if (!val(ms)) { return 2; }
      switch (ms) {
        case 1: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms1; break;
        case 2: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms2; break;
        case 5: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms5; break;
        case 10: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms10; break;
        case 15: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms15; break;
        case 20: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms20; break;
        case 40: s1.si_win_len.value = sib_type1_s::si_win_len_opts::ms40; break;
        default: usage(); return 2;
      }
    } else if (a == "--sched" && i + 1 < argc) {
      std::string v = argv[++i];
      size_t      colon = v.find(':');
      if (colon == std::string::npos) { usage(); return 2; }
      sched_info_s si;
      if (!set_periodicity(si.si_periodicity, (uint32_t)atoi(v.substr(0, colon).c_str()))) { usage(); return 2; }
      std::string rest = v.substr(colon + 1);
      size_t      pos  = 0;
      while (pos < rest.size()) {
        size_t comma = rest.find(',', pos);
        int    n     = atoi(rest.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos).c_str());
        if (n < 3 || n > 13) { usage(); return 2; }  // sib_type_opts::sib_type3 .. sib_type13 (si.h)
        sib_type_e e;
        e.value = (sib_type_opts::options)(n - 3);
        si.sib_map_info.push_back(e);
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
      }
      s1.sched_info_list.push_back(si);
    } else if (a == "--value-tag") {
      if (!val(value_tag) || value_tag > 31) { return 2; }
    } else if (a == "--pad-to") {
      if (!val(pad_to)) { return 2; }
    } else {
      usage();
      return 2;
    }
  }
  if (!have_tac || !have_cell || !have_band || s1.cell_access_related_info.plmn_id_list.size() == 0) {
    usage();
    return 2;
  }
  if (s1.sched_info_list.size() == 0) {
    usage();
    return 2;
  }
  s1.sys_info_value_tag = (uint8_t)value_tag;
  s1.freq_band_ind = (uint8_t)band;
  s1.cell_access_related_info.tac.from_number((uint32_t)tac);
  s1.cell_access_related_info.cell_id.from_number((uint32_t)cell_id);

  bcch_dl_sch_msg_s msg;
  msg.msg.set_c1().set_sib_type1() = s1;
  uint8_t buf[256] = {0};
  bit_ref bref(buf, sizeof(buf));
  if (msg.pack(bref) != SRSASN_SUCCESS) {
    fprintf(stderr, "pack failed\n");
    return 3;
  }
  bref.align_bytes_zero();
  uint32_t nbytes = (uint32_t)bref.distance_bytes();
  if (pad_to > nbytes) {
    nbytes = (uint32_t)pad_to;
  }
  if (srsue_dump) {
    for (uint32_t k = 0; k < nbytes; k++) {
      if (k % 16 == 0) {
        printf("%s    %04x:", k ? "\n" : "", k);
      }
      printf(" %02x", buf[k]);
    }
    printf("\n");
    json_writer j;
    msg.to_json(j);
    printf("%s\n", j.to_string().c_str());
    return 0;
  }
  for (uint32_t k = 0; k < nbytes; k++) {
    printf("%02x", buf[k]);
  }
  printf("\n");
  return 0;
}
