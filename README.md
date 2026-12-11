# cellscan

cellscan is a receive-only command-line tool for surveying cellular downlink
spectrum and identifying cells from their broadcast signals. It is designed for
RF engineers, researchers, and software-defined radio (SDR) users who want to
see which cellular signals a receiver can detect and what those signals
broadcast about the cells.

- **Survey live spectrum.** Automatically sweep the supported downlink bands
  or select specific bands to scan. The survey classifies candidate signals as
  GSM, WCDMA, LTE, or 5G NR and attempts to decode matches.
- **Decode a known carrier.** Tune a compatible USRP receiver to a specific
  frequency or analyse a recording in SigMF format.
- **Save and review results.** Store cell identities, frequencies, and
  observations in SQLite. Generate a text report or use JSONL output from
  single-frequency decoding.

cellscan analyses synchronisation signals and broadcast system information.
The decoder documentation explains what each technology can report. Review the
responsible use guidelines before capturing or analysing signals.
[Decoder documentation](docs/DECODERS.md) Â· [Responsible use](RESPONSIBLE_USE.md)

**Validation status.** Live 5G NR testing on 10 December 2026 produced a partial result. Full SIB1 decoding on live signals remains unconfirmed.

## Try the sample report

From the repository root, in a Python 3.12 or newer virtual environment, import the bundled synthetic records
into a fresh database. This example runs without a radio or native decoder
builds.

```bash
python -m pip install .
cellscan import examples/synthetic-cells.jsonl --sqlite-output demo.sqlite3
cellscan report --sqlite-output demo.sqlite3
```

The report shows two synthetic LTE cells on the same carrier with the same
physical cell ID (PCI 5). Their decoded cell identities distinguish them.
One cell has two observations and the other has one. Repeating the import
adds zero observations.

![Text report showing two synthetic LTE cells and three observations](docs/images/cell-report.png)

To save the report to a file, run
`cellscan report --sqlite-output demo.sqlite3 --output report.txt`.

<details>
<summary>Show the first and second imports</summary>

![The first import adds two cells and three observations. The second import adds zero.](docs/images/jsonl-import.png)

</details>

## Installation

Download or clone this repository. Run the commands below from the directory
containing `pyproject.toml`. The project requires Python 3.12 or newer. These
examples use Bash, and the native decoder build scripts target Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The Python package is sufficient for importing existing cell reports and
generating text reports. For signal decoding, install the dependencies for
the technologies you intend to use.

### Decoder dependencies

LTE and NR use native helpers built against srsRAN_4G. The build requires Git,
CMake, Make, a C/C++ compiler, and development libraries. The manual build job
lists the packages for Ubuntu. [Ubuntu build workflow](.github/workflows/tests.yml)

Build srsRAN_4G first. The script checks out a pinned revision and builds it
under `external/srsRAN_4G/build`.

```bash
bash scripts/build_srsran.sh
```

Run the helper builds for the relevant decode path.

| Technology | Decoder setup |
| --- | --- |
| GSM | Install a package that provides `grgsm_decode`. The optional [gr-gsm build script](scripts/build_grgsm.sh) builds gr-gsm. Its fresh-install procedure is untested. |
| WCDMA/HSPA | The Python package installs pycrate for WCDMA broadcast decoding. |
| LTE | Run `bash scripts/build_lte_cellsearch_file.sh` and `bash scripts/build_lte_sib1_file.sh`. |
| 5G NR | Run `bash scripts/build_nr_ssb_windows_file.sh` for SSB/MIB search. For SIB1, also run `bash scripts/build_nr_sib1_file.sh` and `bash scripts/build_nr_sib1_asn1.sh`. |

The decoder documentation lists the built helper paths and the input
requirements for each technology. [Decoder documentation](docs/DECODERS.md)

### Live receiver requirements

Live capture requires a compatible USRP, a working UHD runtime and Python
binding, and access to the device. The optional `uhd` extra declares the
Python binding dependency.

```bash
python -m pip install ".[uhd]"
```

### Install from a wheel

To build and install a wheel instead, run the following commands. The wheel
includes the Python tools and LTE configuration template.
Native helpers are built separately. Set `CELLSCAN_RUNTIME_ROOT` to the
checkout containing the compiled binaries.

```bash
python -m pip install build
python -m build --wheel
python -m pip install dist/cellscan-*.whl
```

To point at individual binaries, use `CELLSCAN_LTE_CELLSEARCH_BIN`,
`CELLSCAN_LTE_SIB1_BIN`, `CELLSCAN_NR_SSB_FILE_TEST_BIN`,
`CELLSCAN_NR_WINDOWS_BIN`, `CELLSCAN_NR_SIB1_BIN`, or
`CELLSCAN_NR_SIB1_ASN1_BIN`.

## Tests

Install the development dependencies and run the test suite from the
repository root.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
```

The default run skips hardware tests. Tests that require missing native
helpers or capture backends may also be skipped. For native LTE tests that
exercise synthetic SIB1 payloads, build the fixture generator with
`bash scripts/build_gen_lte_sib1_synth.sh`. See the [contribution guide](CONTRIBUTING.md).

## Supported downlink bands

These bands are available for live surveys.

| Technology | Bands |
| --- | --- |
| GSM | P-GSM-900, E-GSM-900, DCS-1800 |
| WCDMA/HSPA | 1, 8 |
| LTE | 1, 3, 7, 8, 20, 28, 38, 41 |
| 5G NR (FR1) | n1, n3, n7, n8, n20, n28, n38, n40, n41, n78 |

The `--bands` option takes `technology:band` keys such as `gsm:E-GSM-900`,
`wcdma:8`, `lte:3`, or `nr:n78`.

## Modes of operation

| Command | What it does |
| --- | --- |
| `cellscan survey` | Sweep live downlink spectrum, classify candidates, and attempt to decode classified signals. |
| `cellscan gsm` | Decode one GSM carrier. Supply a centre frequency and band. |
| `cellscan wcdma` | Decode one WCDMA carrier. Supply a centre frequency and band. |
| `cellscan lte` | Decode one LTE carrier. Supply a centre frequency, bandwidth, and band. |
| `cellscan nr` | Decode a known 5G NR synchronisation signal block (SSB) centre frequency. The command attempts SIB1 by default. |
| `cellscan import-sigmf` | Prepare a SigMF recording for single-frequency decoding. |
| `cellscan import` | Import existing `CellReport` records from JSONL into SQLite. |
| `cellscan report` | Generate a text report from SQLite. |
| `cellscan purge` | Remove eligible retained I/Q capture files. |

Run `cellscan --help` to list commands and `cellscan <command> --help` to
see the options for a command.

### Survey with a live receiver

Select the UHD backend explicitly. An empty `CELLSCAN_UHD_ARGS` uses default
device discovery. Set it to your USRP's device arguments when needed.

```bash
export CELLSCAN_CAPTURE_BACKEND=uhd
export CELLSCAN_UHD_ARGS=''
```

Run a survey across all downlink bands in the project's band plan. The
survey requires a live receiver and its coverage depends on the backend's
tuning range.

```bash
cellscan survey --output-dir survey_out/full --sqlite-output cells.sqlite3
```

To sweep only the frequency tiles that overlap a specific band, use
`--bands`. The option also accepts comma-separated values such as
`lte:3,nr:n78`.

```bash
cellscan survey --bands lte:3 --output-dir survey_out/lte-3 --sqlite-output cells.sqlite3
```

Use `--technologies` to restrict which technologies the classifier tests.
For example, `--technologies lte,nr` tests LTE and 5G NR while preserving
unmatched energy as a survey finding. Use `--nr-sib1` to enable NR SIB1
decoding during a survey. Single-frequency commands can also use the
configured USRP. [Capture documentation](docs/CAPTURE.md) Â· [Survey stages](docs/ARCHITECTURE.md#survey-stages)

On Linux, the survey's thermal guard can restrict worker CPU affinity when a readable Intel `coretemp` sensor reaches the configured threshold. Startup checks also recognise AMD `k10temp`, but the running guard currently requires `coretemp` for temperature-triggered throttling. The survey checks an existing Intel RAPL power limit where available.

<details>
<summary>Survey reference frequencies and controls</summary>

Use `--empty-control-hz HZ` to supply an independently verified empty-spectrum
control. For reference-frequency scoring, set `CELLSCAN_AUDIT_CONFIG` to a
local JSON file with optional `known_carriers_hz` and `negative_controls_hz`
maps. Each map uses a frequency in Hz as the key and a label as the value.

The offline LTE candidate pipeline accepts a local JSON file with
`--truth-config`. It supports optional `positives_hz`, `uncounted_hz`, and
`negative_controls_hz` maps and an optional numeric `uncertain_positive_hz`.
Keep reference configurations and live outputs outside version control.

</details>

### Decode a recording

Use `import-sigmf` to prepare a recording, then pass the imported metadata
file with `--input` to `gsm`, `wcdma`, `lte`, or `nr`. This example
uses an LTE recording at 15.36 MS/s. Replace the sample rate, centre
frequency, and capture time with the values for your recording.

```bash
cellscan import-sigmf recording.sigmf-meta \
  --assert-sample-rate 15.36e6 \
  --assert-centre-freq 940e6 \
  --assert-datetime 2026-01-01T00:00:00Z \
  --output-dir imported
cellscan lte --input imported/recording.imported.sigmf-meta \
  --centre-freq 940e6 --bandwidth 10e6 --band 8 \
  --output cells.jsonl --sqlite-output cells.sqlite3
```

The recording must already match the decoder's required sample rate.
cellscan rejects assertions that conflict with existing metadata and
records the supplied rate as an operator assertion.
[Supported file formats and metadata](docs/CAPTURE.md#file-backend)

## Output and sample report

Single-frequency commands append one `CellReport` per reported cell to
JSONL and SQLite. The default files are `cellscan_output.jsonl` and
`cellscan_output.sqlite3`. A record includes the technology, timestamp,
frequency, and available broadcast identities and signal measurements.
Records carry `decoded`, `partial`, or `unverified` confidence labels.
SQLite also stores individual observations and survey findings, including
unclassified energy and decode failures.
[Record schema](docs/PLUGIN_CONTRACT.md) Â· [Database structure](docs/ARCHITECTURE.md#store-sinks-and-report)

### Decode a synthetic 5G NR signal

To exercise signal decoding without a radio, build srsRAN_4G and the NR
SIB1 helpers described under [decoder dependencies](#decoder-dependencies).
Then run the script with a fresh output directory.

```bash
bash scripts/quickstart_synthetic.sh quickstart_out
```

The script generates a synthetic recording, imports it as SigMF, and decodes
its broadcast information. Expect test-network PLMN **001-01**, TAC **100**,
NR cell identity **0x001234501**, and PCI **257**. It writes
`quickstart_out/cells.jsonl` and `quickstart_out/cells.sqlite3`. The script
replaces those two files if they already exist. The decoder may warn that
the recording is shorter than its default dwell and that live acquisition
counters are unavailable.

## Coverage and validation

Survey results depend on receiver capabilities, signal quality, and capture
duration. A survey can miss cells, and repeated runs can yield different
results. NR SIB1 decoding has been validated with synthetic signals and an
srsRAN reference vector. Live NR SIB1 validation is outstanding.

Live captures must pass checks for sample rate, signal quality, dropped
samples, stream stability, receiver mode, and timing before decoding.
Recordings may have unknown acquisition counters. cellscan preserves those
uncertainties in the output. [Capture acceptance rules](docs/CAPTURE.md#acceptance-gate)

## Contributing and licence

See the [contribution guide](CONTRIBUTING.md), [security policy](SECURITY.md),
and [changelog](CHANGELOG.md).

cellscan is licensed under **AGPL-3.0-or-later**. See the [licence](LICENSE)
and [third-party notices](NOTICE).

For WCDMA broadcast decoding, cellscan depends on [pycrate](https://github.com/pycrate-org/pycrate)
(LGPL-2.1-or-later), which is installed separately and is neither modified
nor bundled with cellscan. The LTE and NR native helpers use srsRAN_4G, which
is obtained and built separately.

cellscan does not bundle 3GPP or ETSI specification documents or standalone
ASN.1 specification modules in its source tree or Python package.
