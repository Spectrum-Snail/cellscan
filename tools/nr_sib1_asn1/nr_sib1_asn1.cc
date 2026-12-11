// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 The cellscan authors
// Uses srsRAN_4G libraries (AGPL-3.0-or-later, Copyright 2013-2023 Software Radio Systems Limited) at commit 6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16; no srsRAN source is copied.
/**
 * nr_sib1_asn1 -- decode a BCCH-DL-SCH-Message and print its cell identity as
 * strict JSON, using srsRAN_4G's own TS 38.331 ASN.1 implementation.
 *
 * This is a wrapper: it implements no ASN.1 of its own. The decode is
 * `asn1::rrc_nr::bcch_dl_sch_msg_s::unpack()`, from
 * external/srsRAN_4G/lib/src/asn1/rrc_nr.cc -- the same code path srsue's
 * rrc_nr::decode_pdu_bcch_dlsch() takes. This wrapper reads named members off
 * the struct srsRAN filled in.
 *
 * It exists because srsRAN_4G ships no standalone entry point to that decoder:
 * srsue reaches it after cell selection. Running on supplied bytes also makes
 * the Python parser testable without radio hardware.
 *
 * Why not srsRAN's own to_json()
 * ---------------------------------------------------------------------------
 * `bcch_dl_sch_msg_s::to_json()` does not emit valid JSON. Its ASN.1 CHOICE
 * "setup" wrappers open an object with no property name, so a real SIB1 renders
 *
 *     "pdcch-ConfigCommon": {
 *       {
 *         "commonSearchSpaceList": [ ...
 *
 * which strict parsers reject. Repairing that stream would be guesswork over a
 * serializer bug, so this tool reads the typed members instead and writes its
 * own strict object. `--dump` still prints srsRAN's raw rendering beside it,
 * for the record and for fields this tool does not model.
 *
 * Usage:  nr_sib1_asn1 [--dump] <hex>          # hex of the DL-SCH payload
 *         nr_sib1_asn1 [--dump] --file <path>  # raw bytes from a file
 *
 * The payload is the DL-SCH transport block carrying BCCH, which starts
 * directly with the BCCH-DL-SCH-Message: TS 38.321 section 6.1.2 specifies no
 * MAC subheader for BCCH.
 *
 * Exit codes: 0 decoded, 1 unpack failed, 2 usage error.
 * The JSON object goes to stdout; nothing else does.
 */

#include "srsran/asn1/rrc_nr.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool hex_to_bytes(const std::string& hex, std::vector<uint8_t>& out)
{
  if (hex.empty() || hex.size() % 2 != 0) {
    return false;
  }
  for (size_t i = 0; i < hex.size(); i += 2) {
    char* end = nullptr;
    long  v   = strtol(hex.substr(i, 2).c_str(), &end, 16);
    if (end == nullptr || *end != '\0') {
      return false;
    }
    out.push_back(static_cast<uint8_t>(v));
  }
  return true;
}

bool read_file(const char* path, std::vector<uint8_t>& out)
{
  FILE* f = fopen(path, "rb");
  if (f == nullptr) {
    return false;
  }
  uint8_t chunk[4096];
  size_t  n = 0;
  while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
    out.insert(out.end(), chunk, chunk + n);
  }
  fclose(f);
  return true;
}

/// A fixed_bitstring<N> as the '0'/'1' string TS 38.331 defines it to be. The
/// Python side re-derives the integer from these bits rather than being handed
/// one, so a width mismatch is visible rather than silently zero-extended.
template <uint32_t N>
std::string bitstring_to_str(const asn1::fixed_bitstring<N>& bs)
{
  std::string out;
  out.reserve(N);
  for (uint32_t i = 0; i < N; i++) {
    // asn1::fixed_bitstring::get() indexes from the LSB.
    out.push_back(bs.get(N - 1 - i) ? '1' : '0');
  }
  return out;
}

std::string digits_to_json_array(const uint8_t* d, size_t n)
{
  std::string out = "[";
  for (size_t i = 0; i < n; i++) {
    if (i != 0) {
      out += ", ";
    }
    out += std::to_string((int)d[i]);
  }
  return out + "]";
}

} // namespace

int main(int argc, char** argv)
{
  bool  dump = false;
  int   argi = 1;
  if (argi < argc && strcmp(argv[argi], "--dump") == 0) {
    dump = true;
    argi++;
  }

  std::vector<uint8_t> buf;
  if (argc - argi == 2 && strcmp(argv[argi], "--file") == 0) {
    if (!read_file(argv[argi + 1], buf)) {
      fprintf(stderr, "nr_sib1_asn1: cannot read %s\n", argv[argi + 1]);
      return 2;
    }
  } else if (argc - argi == 1) {
    if (!hex_to_bytes(argv[argi], buf)) {
      fprintf(stderr, "nr_sib1_asn1: argument is not a non-empty even-length hex string\n");
      return 2;
    }
  } else {
    fprintf(stderr, "usage: nr_sib1_asn1 [--dump] <hex> | nr_sib1_asn1 [--dump] --file <path>\n");
    return 2;
  }

  if (buf.empty()) {
    fprintf(stderr, "nr_sib1_asn1: empty payload\n");
    return 2;
  }

  asn1::cbit_ref                  bref(buf.data(), buf.size());
  asn1::rrc_nr::bcch_dl_sch_msg_s msg;
  if (msg.unpack(bref) != asn1::SRSASN_SUCCESS) {
    fprintf(stderr, "nr_sib1_asn1: BCCH-DL-SCH-Message unpack failed\n");
    return 1;
  }

  std::string out = "{\n  \"payload_bytes\": " + std::to_string(buf.size()) + ",\n";

  using namespace asn1::rrc_nr;
  const bcch_dl_sch_msg_type_c& m = msg.msg;

  if (m.type() != bcch_dl_sch_msg_type_c::types_opts::c1) {
    out += "  \"message\": \"messageClassExtension\"\n}\n";
    printf("%s", out.c_str());
    return 0;
  }
  if (m.c1().type() != bcch_dl_sch_msg_type_c::c1_c_::types_opts::sib_type1) {
    out += "  \"message\": \"systemInformation\"\n}\n";
    printf("%s", out.c_str());
    return 0;
  }

  const sib1_s& sib1 = m.c1().sib_type1();
  out += "  \"message\": \"systemInformationBlockType1\",\n";
  out += "  \"plmn-IdentityInfoList\": [\n";

  const cell_access_related_info_s& access = sib1.cell_access_related_info;
  for (uint32_t i = 0; i < access.plmn_id_list.size(); i++) {
    const plmn_id_info_s& info = access.plmn_id_list[i];
    out += "    {\n      \"plmn-IdentityList\": [\n";
    for (uint32_t j = 0; j < info.plmn_id_list.size(); j++) {
      const plmn_id_s& plmn = info.plmn_id_list[j];
      out += "        {";
      if (plmn.mcc_present) {
        out += "\"mcc\": " + digits_to_json_array(&plmn.mcc[0], plmn.mcc.size()) + ", ";
      }
      out += "\"mnc\": " + digits_to_json_array(&plmn.mnc[0], plmn.mnc.size()) + "}";
      out += (j + 1 < info.plmn_id_list.size()) ? ",\n" : "\n";
    }
    out += "      ],\n";
    if (info.tac_present) {
      out += "      \"trackingAreaCode\": \"" + bitstring_to_str<24>(info.tac) + "\",\n";
    }
    if (info.ranac_present) {
      out += "      \"ranac\": " + std::to_string((int)info.ranac) + ",\n";
    }
    out += "      \"cellIdentity\": \"" + bitstring_to_str<36>(info.cell_id) + "\",\n";
    out += std::string("      \"cellReservedForOperatorUse\": \"") + info.cell_reserved_for_oper.to_string() + "\"\n";
    out += (i + 1 < access.plmn_id_list.size()) ? "    },\n" : "    }\n";
  }
  out += "  ]\n}\n";

  printf("%s", out.c_str());

  if (dump) {
    // srsRAN's own rendering, for the record. NOT valid JSON -- see the header.
    asn1::json_writer jw;
    msg.to_json(jw);
    printf("\n=== srsRAN to_json() (not valid JSON; diagnostic only) ===\n%s\n", jw.to_string().c_str());
  }
  return 0;
}
