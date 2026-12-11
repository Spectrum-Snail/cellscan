# NR SIB1 parser fixtures

`coreset_zero_srsran_probe.c` and `coreset_zero_srsran_coverage.txt` check
which SCS pairs the pinned srsRAN CORESET0 helper supports.

`sib1_srsran_refvector_pci500.payload.hex` contains the 84-byte transport
block from the upstream srsRAN synthetic SI reference vector. The encoded
BCCH-DL-SCH message starts at byte zero. The expected test-network fields
are MCC 001, MNC 01, TAC 100 and cell identity `0x001234501`.

## The parser's three JSON fixtures

All three are `tools/nr_sib1_asn1` stdout, verbatim, built by
`scripts/build_nr_sib1_asn1.sh`.

| Fixture | Input | Result |
|---|---|---|
| `sib1_srsran_refvector_pci500.json` | the payload above | MCC 001 MNC 01, TAC 100, NCI `0x001234501` |
| `sib1_misaligned_offset3_decoy.json` | the same payload with **3 bytes dropped** | unpacks cleanly into a SIB1 with NCI `0x003200091`, MNC 80 and **no MCC** — the trap |
| `sib1_not_sib1_message_class_extension.json` | the same payload with **1 byte dropped** | `messageClassExtension`, not a SIB1 at all |

The decoy is the point of the set. UPER has no framing, so a wrong byte offset
does not fail — it *succeeds* and hands back a confident, wrong cell. The one
thing that separates it from the real decode is that its PLMN carries no MCC,
which TS 38.331 permits only for an entry inheriting the MCC of a predecessor
it does not have. `parse_sib1_json()` drops such a PLMN with a warning rather
than reporting an operator it never read. This is the SIB1 counterpart of
§4.7's rule that the `measure` line's argmax PCI is not a detection.

Note also what the decoy would have looked like without that guard: a plausible
9-hex-digit NR cell identity, `notReserved`, on the synthetic reference carrier. Nothing about
its shape says it is wrong.

## `to_json()` is not valid JSON

`tools/nr_sib1_asn1` does not use srsRAN's `bcch_dl_sch_msg_s::to_json()` for
its output, because that method emits ASN.1 CHOICE "setup" wrappers as an
object opened with no property name:

```
"pdcch-ConfigCommon": {
  {
    "commonSearchSpaceList": [ ...
```

Python's `json` rejects the reference vector's rendering at character 1949.
The tool reads the typed members instead and writes its own strict object;
`--dump` still prints srsRAN's rendering beside it for the record.
